from pathlib import Path
import pytest
import torch
from torch import nn

from br1_adapt.io import BASE_MANIFEST, UPSTREAM_COMMIT, config, read_json, sha256, task_contract, write_json
from br1_adapt.runtime import restore_task, verify_task


def test_dense_task_checkpoint_reload_and_tamper_detection(tmp_path):
    cfg = config(Path(__file__).parents[1] / "configs/new_task.json")
    model = nn.Module()
    for name in ("video_expert", "action_expert", "proprio_encoder"):
        setattr(model, name, nn.Linear(2, 2))
    expected = {n: torch.full_like(p, .25) for n, p in model.named_parameters()}
    torch.save(expected, tmp_path / "task_weights.pt")
    write_json(tmp_path / "model.json", {"schema": "br1-joint-task-v1",
        "upstream_commit": UPSTREAM_COMMIT, "base_identity": read_json(BASE_MANIFEST)["checkpoint_identity"],
        "contract": task_contract(cfg), "inference": cfg["inference"], "stats": {"example": True},
        "weights_sha256": sha256(tmp_path / "task_weights.pt")})
    assert restore_task(model, tmp_path, cfg) == {"example": True}
    for name, p in model.named_parameters():
        torch.testing.assert_close(p, expected[name], rtol=0, atol=0)
    (tmp_path / "task_weights.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_task(tmp_path, cfg)
