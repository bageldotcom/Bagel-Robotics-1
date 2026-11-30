"""Pinned BR-1 loading and causal prediction. No hardware driver or server."""
from pathlib import Path
import numpy as np
import torch

from .data import denormalize, normalize
from .backend import create_br1_policy, resolve_base_manifest
from .io import BASE_MANIFEST, UPSTREAM_COMMIT, read_json, sha256, task_contract, verify_upstream

PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"


def verify_assets(cfg):
    from bagel_robotics.inference.assets import verify_bundle, verify_wan
    manifest = resolve_base_manifest()
    return {"base": verify_bundle(cfg["base_bundle"], manifest=manifest),
            "encoders": verify_wan(cfg["wan_root"], manifest=manifest)}


def load_model(cfg):
    verify_upstream()
    verify_assets(cfg)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BR-1 model operations require a qualified BF16 CUDA GPU")
    root = Path(cfg["base_bundle"])
    policy = create_br1_policy(checkpoint_path=root / "action.pt", video_checkpoint_path=root / "video.pt",
        dataset_stats_path=root / "dataset_stats.json", wan_model_dir=cfg["wan_root"], device="cuda", mixed_precision="bf16")
    model = policy.model.eval().requires_grad_(False)
    if (model.action_visible_video_frames != 5 or model.action_chunk_size != 1
            or model.action_expert.action_dim != 16 or model.proprio_dim != 16
            or model.action_clean_first_frame_start_layer is not None
            or model.action_clean_first_frame_timestep_cutoff is not None
            or model.action_video_timestep_cutoff is not None
            or model.mot.use_video_tokens or model.mot.use_fixed_video_layers is not None
            or model.video_expert.fuse_vae_embedding_in_latents):
        raise ValueError("Unsupported upstream topology")
    return model


def image_tensor(images, model):
    return torch.from_numpy(np.array(images, copy=True)).permute(3, 0, 1, 2)[None].to(
        device=model.device, dtype=model.torch_dtype).div(255).mul(2).sub(1)


@torch.no_grad()
def condition(model, sample, text, video_seed):
    # Rebuild after every update. No frozen K/V training cache is valid for joint adaptation.
    model.eval()
    history = image_tensor(sample["images"], model)
    proprio = torch.as_tensor(sample["proprio"], device=model.device, dtype=model.torch_dtype)[None]
    context, mask = model._append_proprio_to_context(text[0], text[1], proprio)
    latents = model._encode_separate_condition_latents(history, condition_observation_video=None, tiled=False)
    clip = model._encode_clip_fea_from_video(history[:, :, :1])
    video = model._sample_action_video_latents(first_frame_latents=latents, num_video_frames=17,
        generator=torch.Generator(device="cpu").manual_seed(video_seed), rand_device="cpu")
    timestep = torch.full((1,), float(model.train_video_scheduler.num_train_timesteps),
                          device=model.device, dtype=model.torch_dtype)
    kv, attention, seq = model._build_frozen_video_cache(latents=video, timestep_video=timestep,
        context=context, context_mask=mask, condition_latents=latents, clip_fea=clip,
        action_seq_len=32, fuse_vae_embedding_in_latents=False)
    return dict(context=context, context_mask=mask, video_kv_cache=kv, attention_mask=attention, video_seq_len=seq)


def project_absent(scheduler, action, original_noise, timestep, dimensions):
    if dimensions == 16:
        return action
    if dimensions != 8:
        raise ValueError("Only EE8 or EE16 is supported")
    result = action.clone()
    absent = scheduler.add_noise(torch.zeros_like(action), original_noise.to(action), timestep)
    result[..., 8:] = absent[..., 8:]
    return result


@torch.no_grad()
def sample_actions(model, cached, *, seed, dimensions, steps=10):
    noise = torch.randn((1, 32, 16), generator=torch.Generator(device="cpu").manual_seed(seed)).to(
        device=model.device, dtype=model.torch_dtype)
    action = noise.clone()
    scheduler = model.infer_action_scheduler
    times, deltas = scheduler.build_inference_schedule(steps, model.device, action.dtype, shift_override=1.0)
    for t, delta in zip(times, deltas):
        time = t[None].to(action)
        action = project_absent(scheduler, action, noise, time, dimensions)
        flow = model._predict_action_noise_with_cache(latents_action=action, timestep_action=time, **cached)
        action = scheduler.step(flow, delta, action)
    action[..., dimensions:] = 0
    if not torch.isfinite(action).all():
        raise ValueError("Non-finite prediction")
    return action[0].float().cpu().numpy()


def verify_task(path, cfg=None):
    root = Path(path)
    meta = read_json(root / "model.json")
    if (meta.get("schema") != "br1-joint-task-v1"
            or meta.get("upstream_commit") != UPSTREAM_COMMIT
            or meta.get("base_identity") != read_json(BASE_MANIFEST)["checkpoint_identity"]
            or sha256(root / "task_weights.pt") != meta["weights_sha256"]):
        raise ValueError("Task checkpoint identity/hash mismatch")
    if cfg and (meta["contract"] != task_contract(cfg) or meta.get("inference") != cfg["inference"]):
        raise ValueError("Task checkpoint and input contract differ")
    return meta


def restore_task(model, root, cfg):
    meta = verify_task(root, cfg)
    weights = torch.load(Path(root) / "task_weights.pt", map_location="cpu", mmap=True, weights_only=True)
    parameters = {name: p for name, p in model.named_parameters()
                  if name.startswith(("video_expert.", "action_expert.", "proprio_encoder."))}
    if set(weights) != set(parameters):
        raise ValueError("Dense video/action checkpoint tensor inventory mismatch")
    with torch.no_grad():
        for name, p in parameters.items():
            v = weights[name]
            if p.shape != v.shape or not torch.isfinite(v).all():
                raise ValueError(f"Invalid checkpoint tensor: {name}")
            p.copy_(v.to(p))
    return meta["stats"]


class TaskPolicy:
    """Single-consumer synchronous API; supply history explicitly, one episode at a time."""
    def __init__(self, cfg, checkpoint):
        self.cfg, self.model = cfg, load_model(cfg)
        self.stats = restore_task(self.model, checkpoint, cfg)
        self.text = self.model.encode_prompt(PROMPT.format(task=cfg["task"]))

    def predict(self, images, state, *, seed):
        """images: uint8 [9,240,416,3], anchor then t-175,...,t; state: measured EE8/16.

        Returns raw [32,D] absolute pose predictions. Caller owns timestamps,
        quaternion projection, workspace validation, latency and actuation.
        """
        state = np.asarray(state, np.float32)
        if (images.shape != (9, 240, 416, 3) or images.dtype != np.uint8
                or state.shape != (self.stats["active_dimensions"],) or not np.isfinite(state).all()
                or type(seed) is not int or seed < 0):
            raise ValueError("Invalid history, state or seed")
        for arm in range(self.cfg["active_arms"]):
            if (not np.isclose(np.linalg.norm(state[arm * 8 + 3:arm * 8 + 7]), 1, atol=0.001)
                    or not 0 <= state[arm * 8 + 7] <= 1):
                raise ValueError("Invalid measured quaternion or gripper opening")
        sample = {"images": images, "proprio": normalize(state, self.stats, "state")}
        cached = condition(self.model, sample, self.text, seed + 1000003)
        return denormalize(sample_actions(self.model, cached, seed=seed,
                                          dimensions=self.stats["active_dimensions"]), self.stats)
