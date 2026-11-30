"""Dense joint training: preserve upstream video loss, mask absent action features.

Future RGB is a training target only. The mask correction is instance-local;
the installed upstream source and model architecture are never edited.
"""
import ast
import inspect
import textwrap
import types
import torch


def masked_flow(pred, target, temporal_pad, dimensions_pad):
    dimensions_pad = dimensions_pad.to(device=pred.device, dtype=torch.bool)
    temporal_pad = temporal_pad.to(device=pred.device, dtype=torch.bool)
    valid = ~temporal_pad[:, :, None] & ~dimensions_pad[:, None, :]
    if valid.shape != pred.shape or not valid.any():
        raise ValueError("Empty or invalid joint action loss mask")
    error = torch.where(valid, pred.float() - target.float(), 0.0)
    if not torch.isfinite(error).all():
        raise ValueError("Non-finite supervised action error")
    return error.square().sum((1, 2)) / valid.sum((1, 2)).clamp(min=1)


def install_masked_loss(model):
    original = type(model).training_loss
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
    body = tree.body[0].body
    expected = ast.parse('''
action_loss_token = F.mse_loss(pred_action.float(), target_action.float(), reduction="none").mean(dim=2)
if action_is_pad is not None:
    valid = (~action_is_pad).to(device=action_loss_token.device, dtype=action_loss_token.dtype)
    valid_sum = valid.sum(dim=1).clamp(min=1.0)
    action_loss_per_sample = (action_loss_token * valid).sum(dim=1) / valid_sum
else:
    action_loss_per_sample = action_loss_token.mean(dim=1)
''').body
    matches = [i for i in range(len(body) - 1) if all(
        ast.dump(body[i + j]) == ast.dump(expected[j]) for j in range(2))]
    if len(matches) != 1:
        raise ValueError("Upstream joint loss changed; requalify its action mask reduction")
    i = matches[0]
    body[i:i + 2] = ast.parse(
        'action_loss_per_sample = _br1_masked_flow(pred_action, target_action, action_is_pad, sample["action_dim_is_pad"])').body
    namespace = dict(original.__globals__, _br1_masked_flow=masked_flow)
    ast.fix_missing_locations(tree)
    exec(compile(tree, "<br1-joint-action-mask>", "exec"), namespace)
    model.training_loss = types.MethodType(namespace[original.__name__], model)


def configure(model):
    """Train all video/action tensors and proprio projection; freeze the encoders."""
    model.requires_grad_(False)
    for name in ("video_expert", "action_expert", "proprio_encoder"):
        getattr(model, name).requires_grad_(True)
    model.video_expert.use_gradient_checkpointing = True
    model.action_expert.use_gradient_checkpointing = True
    model.mot.mot_checkpoint_mixed_attn = True
    install_masked_loss(model)
    return {name: p for name, p in model.named_parameters() if p.requires_grad}


def batch(sample, text):
    def video(array):
        return torch.from_numpy(array.copy()).permute(3, 0, 1, 2)[None].float().div(255).mul(2).sub(1)
    return {"video": video(sample["video_target"]), "video_num_frames": 17,
            "condition_video": video(sample["images"]),
            "image_is_pad": torch.from_numpy(sample["video_is_pad"])[None],
            "proprio": torch.from_numpy(sample["proprio"])[None, None],
            "action": torch.from_numpy(sample["action"])[None],
            "action_is_pad": torch.from_numpy(~sample["valid"].any(axis=1))[None],
            "action_dim_is_pad": torch.from_numpy(~sample["valid"].any(axis=0))[None],
            "context": text[0], "context_mask": text[1]}


class CPUAdamW:
    """FP32 master weights and Adam states on CPU; BF16 model/gradients on GPU.

    This deliberately trades throughput and host RAM for a small dependency
    surface. It is not a distributed optimizer or an exact-resume facility.
    """
    def __init__(self, parameters, video_lr, action_lr):
        self.pairs = []
        groups = {"video": [], "action": []}
        for name, parameter in parameters.items():
            master = torch.nn.Parameter(parameter.detach().to(device="cpu", dtype=torch.float32).clone())
            self.pairs.append((parameter, master))
            groups["video" if name.startswith("video_expert.") else "action"].append(master)
        self.optimizer = torch.optim.AdamW([
            {"params": groups["video"], "lr": video_lr},
            {"params": groups["action"], "lr": action_lr}], weight_decay=0.01, foreach=False)

    def step(self):
        with torch.no_grad():
            for parameter, master in self.pairs:
                master.grad = None if parameter.grad is None else parameter.grad.detach().to(device="cpu", dtype=torch.float32)
            self.optimizer.step()
            for parameter, master in self.pairs:
                parameter.copy_(master.to(device=parameter.device, dtype=parameter.dtype))
                parameter.grad = None
                master.grad = None


def cpu_adam_bytes(parameters):
    # Master + two moments + staged FP32 gradients; excludes process/data overhead.
    return sum(p.numel() for p in parameters.values()) * 16
