import inspect
from pathlib import Path
import re

import pytest

from br1_adapt import backend
from br1_adapt.io import BASE_MANIFEST, read_json, sha256, upstream_binding, verify_upstream


@pytest.fixture
def native_runtime():
    pytest.importorskip("bagel_robotics")
    pytest.importorskip("hydra")
    pytest.importorskip("torchvision")
    pytest.importorskip("transformers")


def test_br1_policy_factory_preserves_constructor_arguments(native_runtime, monkeypatch):
    from bagel_robotics.inference import policy
    captured, marker = {}, object()

    def get_model(args):
        captured.update(args)
        return marker

    monkeypatch.setattr(policy, "get_model", get_model)
    kwargs = dict(checkpoint_path="BR1/action.pt", video_checkpoint_path="BR1/video.pt",
                  wan_model_dir="encoders", dataset_stats_path="BR1/dataset_stats.json",
                  device="cuda", mixed_precision="bf16")
    assert backend.create_br1_policy(**kwargs) is marker
    assert captured == kwargs


def test_br1_joint_model_binding_uses_exact_pinned_source(native_runtime):
    import bagel_robotics
    from torch import nn
    model = backend.br1_model_class()
    relative = upstream_binding("joint_model")
    path = Path(bagel_robotics.__file__).parent / relative
    assert Path(inspect.getfile(model)).resolve() == path.resolve()
    assert sha256(path) == "3ee2a99337a6a6d85eb6a8640aabc2e7663595e57f19b66fc872df641cd7cd54"
    assert issubclass(model, nn.Module)
    assert {"video_expert", "action_expert", "mot"} <= set(inspect.signature(model).parameters)
    assert verify_upstream()["verified_files"] == 54


def test_encoder_resolution_preserves_native_assets_and_policy_identity(native_runtime):
    from bagel_robotics.inference.assets import load_manifest
    original = read_json(BASE_MANIFEST)
    resolved = backend.resolve_base_manifest()
    assert resolved["wan"] == load_manifest()["wan"]
    assert resolved["files"] == original["files"]
    assert resolved["repo_id"] == "bageldotcom/Bagel-Robotics-1"
    assert resolved["checkpoint_identity"] == original["checkpoint_identity"]
    assert "repo" not in original["wan"]
    assert read_json(BASE_MANIFEST) == original


def test_download_resolves_transient_manifest_without_changing_assets(native_runtime, monkeypatch, tmp_path, capsys):
    from bagel_robotics.inference import download
    expected = backend.resolve_base_manifest()
    captured = {}

    def fake_download(args):
        captured["path"] = Path(args[args.index("--manifest") + 1])
        captured["manifest"] = read_json(captured["path"])
        captured["args"] = args
        print("Native asset verification summary")

    monkeypatch.setattr(download, "main", fake_download)
    cfg = {"base_bundle": str(tmp_path / "BR1"), "wan_root": str(tmp_path / "encoders")}
    assert backend.download_br1_assets(cfg) == {"model_download_and_full_hash_verification": True}
    assert captured["manifest"] == expected
    assert cfg["base_bundle"] in captured["args"] and cfg["wan_root"] in captured["args"]
    assert not captured["path"].exists()
    assert capsys.readouterr().out == ""


def test_source_pin_verification_still_rejects_changed_content(native_runtime, monkeypatch):
    from br1_adapt import io
    original = io.read_json
    path = Path(io.__file__).parent / "resources/upstream.json"
    changed = original(path)
    changed["files"][next(iter(changed["files"]))] = "0" * 64
    monkeypatch.setattr(io, "read_json", lambda p: changed if Path(p) == path else original(p))
    with pytest.raises(ValueError, match="reviewed source pin"):
        io.verify_upstream()


def test_package_references_are_confined_to_license_notices():
    root = Path(__file__).parents[1]
    notice = (root / "NOTICE").read_text()
    project = re.search(r"components from ([A-Za-z0-9]+):", notice).group(1)
    repository = re.search(r"^Source: https://github.com/[^/]+/([^\s]+)", notice, re.M).group(1)
    pattern = re.compile(re.escape(project) + "|" + re.escape(repository), re.I)
    paths = [root / name for name in ("README.md", "LICENSE", "pyproject.toml", "requirements-gpu.txt", ".gitignore")]
    for folder in ("checks", "configs", "docs", "examples", "src", "scripts"):
        paths.extend(p for p in (root / folder).rglob("*") if p.is_file()
                     and p.suffix in {".py", ".json", ".md", ".txt", ".csv"}
                     and not any(part.endswith(".egg-info") for part in p.parts)
                     and not p.name.endswith(".local.json"))
    hits = [str(p.relative_to(root)) for p in paths if pattern.search(p.read_text())
            or pattern.search(str(p.relative_to(root)))]
    assert hits == []
