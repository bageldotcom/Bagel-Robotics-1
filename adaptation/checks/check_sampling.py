import copy
from pathlib import Path
import pytest
from br1_adapt.data import make_example, validate_dataset
from br1_adapt.io import config, read_json, write_json
from br1_adapt.sampling import pools, schedule


def test_exact_5050_mix_and_complete_coverage_cycles(tmp_path):
    cfg = config(Path(__file__).parents[1] / "configs/new_task.json")
    cfg["dataset"] = str(tmp_path / "dataset")
    report = make_example(cfg)
    candidates = pools(report)
    actual = list(schedule(report, 20, 7))
    assert [r["pool"] for r in actual] == ["broad", "critical"] * 10
    assert actual == list(schedule(report, 20, 7))
    broad = [(r["episode"], r["tick"]) for r in actual if r["pool"] == "broad"]
    assert set(broad[:len(candidates["broad"])]) == set(candidates["broad"])
    with pytest.raises(ValueError, match="Even"):
        list(schedule(report, 3, 7))


def test_critical_windows_cannot_come_from_held_out_data(tmp_path):
    cfg = config(Path(__file__).parents[1] / "configs/new_task.json")
    cfg["dataset"] = str(tmp_path / "dataset")
    make_example(cfg)
    path = Path(cfg["dataset"]) / "dataset.json"
    manifest = read_json(path)
    manifest["critical_windows"][0]["episode_id"] = "synthetic-2"
    write_json(path, manifest)
    with pytest.raises(ValueError, match="held-out"):
        validate_dataset(cfg)
