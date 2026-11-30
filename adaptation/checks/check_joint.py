import numpy as np
import pytest
import torch
from torch import nn

from br1_adapt.joint import CPUAdamW, masked_flow
from br1_adapt.runtime import project_absent, sample_actions


def test_masked_joint_loss_ignores_absent_and_padded_targets():
    prediction = torch.zeros(1, 32, 16, requires_grad=True)
    target = torch.ones_like(prediction)
    temporal = torch.tensor([[False] * 3 + [True] * 29])
    dimensions = torch.tensor([[False] * 8 + [True] * 8])
    loss = masked_flow(prediction, target, temporal, dimensions).mean()
    loss.backward()
    assert loss == 1
    assert prediction.grad[:, :3, :8].count_nonzero() == 24
    assert prediction.grad[:, 3:].count_nonzero() == 0
    assert prediction.grad[:, :, 8:].count_nonzero() == 0


def test_cpu_optimizer_matches_fp32_adamw():
    parameters = {"video_expert.w": nn.Parameter(torch.tensor([1.0, 2.0])),
                  "action_expert.w": nn.Parameter(torch.tensor([3.0, 4.0]))}
    reference = {k: nn.Parameter(v.detach().clone()) for k, v in parameters.items()}
    actual = CPUAdamW(parameters, 1e-4, 1e-3)
    expected = torch.optim.AdamW([{"params": [reference["video_expert.w"]], "lr": 1e-4},
                                 {"params": [reference["action_expert.w"]], "lr": 1e-3}],
                                weight_decay=0.01, foreach=False)
    for _ in range(3):
        for name, parameter in parameters.items():
            parameter.grad = torch.tensor([.2, -.3])
            reference[name].grad = parameter.grad.clone()
        actual.step()
        expected.step()
        for name, parameter in parameters.items():
            torch.testing.assert_close(parameter, reference[name], rtol=0, atol=0)
            assert parameter.grad is None


class Scheduler:
    def add_noise(self, clean, noise, time):
        return (1 - time[:, None, None] / 1000) * clean + time[:, None, None] / 1000 * noise

    def build_inference_schedule(self, steps, device, dtype, shift_override):
        return torch.tensor([1000, 500], dtype=dtype), torch.tensor([-.5, -.5], dtype=dtype)

    def step(self, flow, delta, sample):
        return sample + delta * flow


def test_single_arm_projection_uses_original_noise_at_each_step():
    class Model:
        device = torch.device("cpu")
        torch_dtype = torch.float32
        infer_action_scheduler = Scheduler()

        def __init__(self):
            self.calls = []

        def _predict_action_noise_with_cache(self, latents_action, timestep_action, **kwargs):
            self.calls.append(latents_action.clone())
            return torch.full_like(latents_action, 9)

    model = Model()
    output = sample_actions(model, {}, seed=8, dimensions=8, steps=2)
    torch.testing.assert_close(model.calls[1][..., 8:], model.calls[0][..., 8:] / 2)
    assert not output[:, 8:].any()
    np.testing.assert_array_equal(output, sample_actions(Model(), {}, seed=8, dimensions=8, steps=2))


def test_native_tiny_joint_loss_parity_and_both_expert_gradients():
    """Actual upstream joint attention and losses; tiny random weights, no checkpoint/CUDA."""
    pytest.importorskip("bagel_robotics")
    pytest.importorskip("omegaconf")
    pytest.importorskip("torchvision")
    pytest.importorskip("transformers")
    from bagel_robotics.models.backbone.wan21_14b.action_dit import ActionDiT
    from bagel_robotics.models.backbone.wan21_14b.wan_video_dit import WanVideoDiT
    from bagel_robotics.models.backbone.wan21_14b.mot import MoT
    from br1_adapt.backend import br1_model_class
    from br1_adapt.joint import configure
    import types

    torch.manual_seed(4)
    action = ActionDiT(hidden_dim=32, action_dim=16, ffn_dim=64, text_dim=16,
                      freq_dim=16, eps=1e-6, num_heads=2, attn_head_dim=16, num_layers=2)
    video = WanVideoDiT(hidden_dim=32, ffn_dim=64, text_dim=16, freq_dim=16,
                       num_heads=2, attn_head_dim=16, num_layers=2)
    mot = MoT({"video": video, "action": action}, mot_checkpoint_mixed_attn=False)

    class VAE(nn.Module):
        temporal_downsample_factor = 4

    BR1Model = br1_model_class()
    model = BR1Model(video_expert=video, action_expert=action, mot=mot, vae=VAE(),
                 text_dim=16, proprio_dim=16, action_visible_video_frames=5)
    prepared = {"input_latents": torch.randn(1, 16, 5, 4, 4),
                "condition_latents": torch.randn(1, 16, 3, 4, 4),
                "clip_fea": torch.randn(1, 257, 1280), "context": torch.randn(1, 4, 16),
                "context_mask": torch.ones(1, 4, dtype=torch.bool), "action": torch.randn(1, 32, 16),
                "action_is_pad": torch.zeros(1, 32, dtype=torch.bool),
                "image_is_pad": torch.zeros(1, 17, dtype=torch.bool),
                "first_frame_latents": None, "fuse_vae_embedding_in_latents": False,
                "action_only_first_frame_fast_path": False}
    model.build_inputs = types.MethodType(lambda self, *a, **kw: prepared, model)
    sample = {"action_dim_is_pad": torch.zeros(1, 16, dtype=torch.bool)}
    model.train()
    torch.manual_seed(9)
    native_loss, native_metrics = model.training_loss(sample)
    parameters = configure(model)
    torch.manual_seed(9)
    modified_loss, metrics = model.training_loss(sample)
    torch.testing.assert_close(native_loss, modified_loss, atol=1e-6, rtol=1e-6)
    assert metrics["loss_video"] == native_metrics["loss_video"]
    modified_loss.backward()
    for prefix in ("video_expert.", "action_expert."):
        assert any(p.grad is not None and p.grad.count_nonzero() for n, p in parameters.items() if n.startswith(prefix))
