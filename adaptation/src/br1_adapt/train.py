"""Small single-GPU dense joint fine-tuner with FP32 CPU optimizer offload."""
from pathlib import Path
import json
import os
import platform
import numpy as np
import torch

from . import joint, runtime
from .data import fit_stats, load_episode, validate_dataset, window
from .io import BASE_MANIFEST, UPSTREAM_COMMIT, read_json, sha256, source_identity, task_contract, write_json
from .sampling import pools, schedule


def validation_windows(report, limit):
    rows = [r for r in report["episodes"] if r["split"] == "validation"]
    if limit < len(rows):
        raise ValueError("validation_windows must cover each validation episode")
    return ([(r, r["frames"] // 2) for r in rows] + [(r, 0) for r in rows])[:limit]


@torch.no_grad()
def score(model, cfg, stats, selected, text):
    error, count = 0.0, 0
    for index, (row, tick) in enumerate(selected):
        sample = window(load_episode(Path(cfg["dataset"]) / row["path"]), tick, stats)
        cached = runtime.condition(model, sample, text, 1000004 + index)
        predicted = runtime.sample_actions(model, cached, seed=1 + index, dimensions=stats["active_dimensions"])
        error += float(np.square(predicted - sample["action"])[sample["valid"]].sum())
        count += int(sample["valid"].sum())
        del cached
    return error / count


def save_weights(model, parameters, root, meta):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "task_weights.pt"
    # CPU optimizer already needs substantial RAM; this adds a BF16 checkpoint copy.
    torch.save({name: p.detach().cpu() for name, p in parameters.items()}, path)
    write_json(root / "model.json", {**meta, "weights_sha256": sha256(path)})


def train(cfg, output, smoke=False):
    dataset = validate_dataset(cfg)
    if dataset["synthetic"]:
        raise ValueError("Synthetic data is for CPU checks only; train on real demonstrations")
    selected = validation_windows(dataset, cfg["training"]["validation_windows"])
    stats = fit_stats(cfg, dataset)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    seed = cfg["training"]["seed"]
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = runtime.load_model(cfg)
    parameters = joint.configure(model)
    required_cpu = joint.cpu_adam_bytes(parameters) + sum(p.numel() * p.element_size() for p in parameters.values())
    # Linux CUDA path: refuse obviously insufficient host memory before allocating optimizer masters.
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        available = int(next(line.split()[1] for line in meminfo.read_text().splitlines()
                             if line.startswith("MemAvailable:"))) * 1024
        if available < required_cpu + (32 << 30):
            raise RuntimeError(f"Need >{(required_cpu + (32 << 30)) / 2**30:.1f} GiB available host RAM for CPU AdamW and checkpoint staging")
    optimizer = joint.CPUAdamW(parameters, cfg["training"]["video_lr"], cfg["training"]["action_lr"])
    text = model.encode_prompt(runtime.PROMPT.format(task=cfg["task"]))
    identity = source_identity()
    report = {"status": "running", "scope": "dense video + dense action + proprio; encoders frozen",
              "source_identity": identity, "dataset_sha256": dataset["manifest_sha256"],
              "trainable_parameters": sum(p.numel() for p in parameters.values()),
              "optimizer_host_bytes_estimate": required_cpu, "smoke": smoke, "updates": 0,
              "python": platform.python_version(), "torch": str(torch.__version__),
              "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
              "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "physical_success_measured": False}
    write_json(output / "report.json", report)
    rows = {r["id"]: r for r in dataset["episodes"] if r["split"] == "train"}
    counts = {"broad": 0, "critical": 0}
    seen = {"broad": set(), "critical": set()}
    report["sampling"] = {"broad_fraction": 0.5, "critical_fraction": 0.5,
                          "pool_sizes": {k: len(v) for k, v in pools(dataset).items()}}
    try:
        baseline = score(model, cfg, stats, selected, text)
        report["baseline_validation_mse"] = baseline
        best = float("inf")
        for step, choice in enumerate(schedule(dataset, 2 if smoke else cfg["training"]["steps"], seed), 1):
            row, tick = rows[choice["episode"]], choice["tick"]
            sample = window(load_episode(Path(cfg["dataset"]) / row["path"]), tick, stats)
            model.train()
            for name in ("vae", "text_encoder", "clip_encoder"):
                module = getattr(model, name, None)
                if module is not None:
                    module.eval()
            # BF16 scheduler times can land exactly at a zero-weight endpoint.
            # Resample noise for this SAME scheduled window, without spending an update.
            for draw in range(8):
                loss, metrics = model.training_loss(joint.batch(sample, text))
                if metrics["loss_video"] != 0 and metrics["loss_action"] != 0:
                    break
                del loss
            else:
                raise ValueError("Repeated zero-weight joint objectives; inspect scheduler/data")
            if not torch.isfinite(loss):
                raise ValueError("Non-finite joint loss")
            loss.backward()
            for prefix in ("video_expert.", "action_expert."):
                grads = [p.grad for name, p in parameters.items() if name.startswith(prefix) and p.grad is not None]
                if not grads or not any(torch.count_nonzero(g) for g in grads):
                    raise ValueError(f"Missing nonzero gradients in {prefix}")
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters.values(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            counts[choice["pool"]] += 1
            seen[choice["pool"]].add((choice["episode"], tick))
            report["updates"] = step
            report["sampling"].update(updates=dict(counts), unique_windows={k: len(v) for k, v in seen.items()})
            record = {"step": step, **choice, "noise_draws": draw + 1,
                      "loss": float(loss.detach()), "grad_norm": float(grad_norm), **metrics}
            if (smoke and step == 2) or step % cfg["training"]["validate_every"] == 0 or step == cfg["training"]["steps"]:
                metric = score(model, cfg, stats, selected, text)
                record["validation_generated_action_mse"] = metric
                if metric < best:
                    best = metric
                    report.update(best_step=step, best_validation_mse=metric)
                    if not smoke:
                        save_weights(model, parameters, output / "best", {
                            "schema": "br1-joint-task-v1", "upstream_commit": UPSTREAM_COMMIT,
                            "base_identity": read_json(BASE_MANIFEST)["checkpoint_identity"],
                            "contract": task_contract(cfg), "inference": cfg["inference"], "stats": stats, "step": step,
                            "sampling": report["sampling"], "training": cfg["training"],
                            "validation_generated_action_mse": metric, "baseline_validation_mse": baseline,
                            "physical_success_measured": False,
                            "dataset_sha256": dataset["manifest_sha256"], "source_identity": identity})
            with (output / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")
            write_json(output / "report.json", report)
        if source_identity() != identity or validate_dataset(cfg) != dataset:
            raise ValueError("Source or data changed during training")
        report.update(status="complete", improved_over_baseline=best < baseline,
                      peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
        if counts["broad"] != counts["critical"]:
            raise ValueError("Completed run does not have the required 50/50 update mixture")
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        write_json(output / "report.json", report)
        raise
    write_json(output / "report.json", report)
    return report
