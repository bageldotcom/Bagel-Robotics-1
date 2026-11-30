import csv
from pathlib import Path
import numpy as np
import pytest

from br1_adapt.cli import main
from br1_adapt.data import index_data, load_episode, prepare, validate_dataset
from br1_adapt.io import config, read_json, write_json


def client_inputs(tmp_path, arms, raw):
    cfg = config(Path(__file__).parents[1] / ("configs/single_arm.json" if arms == 1 else "configs/new_task.json"))
    source = tmp_path / "input"
    (source / "episodes").mkdir(parents=True)
    for i in range(3):
        state = np.zeros((33, arms * 8), np.float32)
        for arm in range(arms):
            state[:, arm * 8:arm * 8 + 3] = .2 + i * .1
            state[:, arm * 8 + 3] = 1
            state[:, arm * 8 + 7] = .5
        arrays = {"state": state, "action": state.copy(), "timestamp": np.arange(33) / 25}
        if raw:
            arrays.update({name: np.full((33, 8, 8, 3), i * 40, np.uint8)
                           for name in ("head", "left_wrist", "right_wrist")[:arms + 1]})
        else:
            arrays["images"] = np.full((33, 240, 416, 3), i * 40, np.uint8)
        np.savez_compressed(source / f"episodes/{i}.npz", **arrays)
    episodes, critical = tmp_path / "episodes.csv", tmp_path / "critical.csv"
    with episodes.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "group", "split", "path"])
        for i, split in enumerate(("train", "validation", "test")):
            writer.writerow([f"episode-{i}", f"session-{i}", split, f"episodes/{i}.npz"])
    critical.write_text("episode_id,tick,reason\nepisode-0,0,Client-defined critical transition\n")
    cfg["dataset"] = str(tmp_path / "prepared" if raw else source)
    return cfg, source, episodes, critical


@pytest.mark.parametrize("arms", [1, 2])
@pytest.mark.parametrize("raw", [False, True])
def test_client_csv_index_and_camera_preparation(tmp_path, arms, raw):
    cfg, source, episodes, critical = client_inputs(tmp_path, arms, raw)
    report = index_data(cfg, source, episodes, critical, raw=raw, synthetic=True)
    assert len(report["episodes"]) == 3
    assert report["critical_windows"][0]["tick"] == 0
    if raw:
        pytest.importorskip("bagel_robotics")
        prepare(cfg, source)
    validated = validate_dataset(cfg)
    assert validated["synthetic"] is True
    assert validated["critical_windows"] == report["critical_windows"]
    ep = load_episode(Path(cfg["dataset"]) / validated["episodes"][0]["path"])
    assert ep["images"].shape == (33, 240, 416, 3)
    with pytest.raises(FileExistsError):
        index_data(cfg, source, episodes, critical, raw=raw)


def test_index_rejects_held_out_critical_windows_without_writing_manifest(tmp_path):
    cfg, source, episodes, critical = client_inputs(tmp_path, 1, False)
    critical.write_text("episode_id,tick,reason\nepisode-2,0,Held-out event\n")
    with pytest.raises(ValueError, match="held-out"):
        index_data(cfg, source, episodes, critical)
    assert not (source / "dataset.json").exists()


def test_client_cli_indexes_and_previews_5050_without_model_loading(tmp_path, capsys):
    cfg, source, episodes, critical = client_inputs(tmp_path, 2, False)
    cfg["training"]["steps"] = 8
    cfg_path, plan = tmp_path / "client.json", tmp_path / "windows.json"
    write_json(cfg_path, cfg)
    main(["index-data", "--config", str(cfg_path), "--source", str(source),
          "--episodes", str(episodes), "--critical", str(critical), "--synthetic"])
    main(["plan-windows", "--config", str(cfg_path), "--output", str(plan)])
    result = read_json(plan)
    assert result["model_loaded"] is False
    assert result["updates"] == {"broad": 4, "critical": 4}
    assert len(result["windows"]) == 8
