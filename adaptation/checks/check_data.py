import copy
import json
from pathlib import Path
import numpy as np
import pytest

from br1_adapt.data import (check_episode, denormalize, fit_stats, history_indices, load_episode,
                            make_example, normalize, validate_dataset, window)
from br1_adapt.io import config, read_json, sha256, write_json


@pytest.fixture
def dataset(tmp_path):
    cfg = config(Path(__file__).parents[1] / "configs/single_arm.json")
    cfg["dataset"] = str(tmp_path / "dataset")
    report = make_example(cfg)
    return cfg, report


def test_history_is_causal_and_keeps_anchor():
    assert history_indices(0) == [0] * 9
    assert history_indices(30) == [0, 0, 0, 0, 0, 0, 0, 5, 30]
    assert history_indices(250) == [0, 75, 100, 125, 150, 175, 200, 225, 250]


def test_normalization_uses_training_only(dataset):
    cfg, report = dataset
    before = fit_stats(cfg, report)
    row = report["episodes"][1]
    path = Path(cfg["dataset"]) / row["path"]
    ep = load_episode(path)
    ep["state"][:, :3] = 999
    ep["action"][:, :3] = 999
    np.savez_compressed(path, **ep)
    manifest = read_json(Path(cfg["dataset"]) / "dataset.json")
    manifest["episodes"][1]["sha256"] = sha256(path)
    write_json(Path(cfg["dataset"]) / "dataset.json", manifest)
    after = fit_stats(cfg, validate_dataset(cfg))
    assert before["state"] == after["state"]
    assert before["action"] == after["action"]


def test_terminal_padding_and_absent_features(dataset):
    cfg, report = dataset
    stats = fit_stats(cfg, report)
    episode = load_episode(Path(cfg["dataset"]) / report["episodes"][0]["path"])
    sample = window(episode, len(episode["state"]) - 1, stats)
    assert sample["valid"].sum() == 8
    assert not sample["action"][:, 8:].any()
    assert not sample["proprio"][8:].any()
    restored = denormalize(normalize(episode["action"], stats, "action"), stats)
    np.testing.assert_allclose(restored, episode["action"], atol=1e-6)


def test_group_leakage_and_modified_artifact_are_rejected(dataset):
    cfg, report = dataset
    path = Path(cfg["dataset"]) / "dataset.json"
    manifest = read_json(path)
    manifest["episodes"][1]["group"] = manifest["episodes"][0]["group"]
    write_json(path, manifest)
    with pytest.raises(ValueError, match="leaks"):
        validate_dataset(cfg)
    manifest["episodes"][1]["group"] = "other"
    manifest["episodes"][0]["sha256"] = "0" * 64
    write_json(path, manifest)
    with pytest.raises(ValueError, match="Changed"):
        validate_dataset(cfg)


def test_frame_timing_and_quaternion_contract(dataset):
    cfg, report = dataset
    ep = load_episode(Path(cfg["dataset"]) / report["episodes"][0]["path"])
    ep["timestamp"][3] += .02
    with pytest.raises(ValueError, match="25-Hz"):
        check_episode(ep, cfg)
    ep["timestamp"][3] -= .02
    ep["state"][1, 3] = -1
    with pytest.raises(ValueError, match="sign discontinuity"):
        check_episode(ep, cfg)


def test_future_labels_do_not_enter_observation(dataset):
    cfg, report = dataset
    stats = fit_stats(cfg, report)
    ep = load_episode(Path(cfg["dataset"]) / report["episodes"][0]["path"])
    before = window(ep, 20, stats)
    ep["action"][:] = 123
    ep["images"][21:] = 255
    ep["state"][21:] = 123
    after = window(ep, 20, stats)
    np.testing.assert_array_equal(before["images"], after["images"])
    np.testing.assert_array_equal(before["proprio"], after["proprio"])
    assert not np.array_equal(before["video_target"], after["video_target"])


def test_new_task_config_has_dual_arm_contract(tmp_path):
    cfg = config(Path(__file__).parents[1] / "configs/new_task.json")
    cfg["dataset"] = str(tmp_path / "dual")
    report = make_example(cfg)
    stats = fit_stats(cfg, report)
    assert stats["active_dimensions"] == 16
    ep = load_episode(Path(cfg["dataset"]) / report["episodes"][0]["path"])
    assert window(ep, 0, stats)["valid"].sum() == 32 * 16
