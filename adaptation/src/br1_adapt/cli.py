"""Prepare demonstrations, jointly fine-tune BR-1, and replay held-out episodes."""
import argparse
import json
from pathlib import Path
import numpy as np

from .data import fit_stats, index_data, load_episode, make_example, prepare, validate_dataset, window
from .io import config, verify_upstream, write_json


def replay(cfg, checkpoint, output):
    from . import runtime
    dataset = validate_dataset(cfg)
    model = runtime.load_model(cfg)
    stats = runtime.restore_task(model, checkpoint, cfg) if checkpoint else fit_stats(cfg, dataset)
    if stats["dataset_sha256"] != dataset["manifest_sha256"]:
        raise ValueError("Use the original held-out split for this checkpoint comparison")
    text = model.encode_prompt(runtime.PROMPT.format(task=cfg["task"]))
    result = {"checkpoint": "adapted" if checkpoint else "base_with_client_normalization",
              "dataset_sha256": dataset["manifest_sha256"], "synthetic": dataset["synthetic"],
              "physical_success_measured": False, "windows": []}
    for row in dataset["episodes"]:
        if row["split"] != "test":
            continue
        episode = load_episode(Path(cfg["dataset"]) / row["path"])
        for tick in sorted({0, row["frames"] // 2, row["frames"] - 1}):
            sample = window(episode, tick, stats)
            cached = runtime.condition(model, sample, text, 1000004 + tick)
            prediction = runtime.sample_actions(model, cached, seed=1 + tick,
                                                dimensions=stats["active_dimensions"])
            valid = sample["valid"]
            result["windows"].append({"episode": row["id"], "tick": tick,
                "normalized_action_mse": float(np.square(prediction - sample["action"])[valid].mean())})
            del cached
    write_json(output, result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("download", "index-data", "prepare", "validate", "plan-windows", "make-example", "train", "replay"):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True, type=Path)
        if name in {"prepare", "index-data"}:
            p.add_argument("--source", required=True, type=Path)
        if name == "index-data":
            p.add_argument("--episodes", required=True, type=Path, help="CSV: id,group,split,path")
            p.add_argument("--critical", required=True, type=Path, help="CSV: episode_id,tick,reason")
            p.add_argument("--raw", action="store_true", help="Input episodes contain separate camera arrays")
            p.add_argument("--synthetic", action="store_true", help="Mark generated fixtures; trainer rejects them")
        if name in {"train", "replay", "plan-windows"}:
            p.add_argument("--output", required=True, type=Path)
        if name == "train":
            p.add_argument("--smoke", action="store_true", help="Two real-data joint updates; no checkpoint export")
        if name == "replay":
            p.add_argument("--checkpoint", type=Path, help="Omit for the unadapted base comparison")
    args = parser.parse_args(argv)
    try:
        cfg = config(args.config)
        if args.command == "download":
            from .backend import download_br1_assets
            result = download_br1_assets(cfg)
        elif args.command == "prepare":
            verify_upstream()
            result = prepare(cfg, args.source)
        elif args.command == "index-data":
            result = index_data(cfg, args.source, args.episodes, args.critical, args.raw, args.synthetic)
        elif args.command == "plan-windows":
            from .sampling import preview
            result = preview(validate_dataset(cfg), cfg["training"]["steps"], cfg["training"]["seed"])
            write_json(args.output, result)
        elif args.command == "validate":
            result = validate_dataset(cfg)
            result["stats"] = fit_stats(cfg, result)
        elif args.command == "make-example":
            result = make_example(cfg)
        elif args.command == "train":
            from .train import train
            result = train(cfg, args.output, args.smoke)
        else:
            result = replay(cfg, args.checkpoint, args.output)
        print(json.dumps(result, indent=2, default=str, allow_nan=False))
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        parser.exit(2, f"br1-adapt: {exc}\n")
