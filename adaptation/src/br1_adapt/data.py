"""Canonical episode NPZ, train-only normalization, causal history and masked labels."""
from pathlib import Path
import csv
import numpy as np

from .io import inside, read_json, sha256, task_contract, write_json


def history_indices(tick):
    if type(tick) is not int or tick < 0:
        raise ValueError("Nonnegative native tick required")
    return [0] + [max(0, tick + offset) for offset in range(-175, 1, 25)]


def check_trajectory(arrays, cfg):
    n, d = len(arrays["timestamp"]), cfg["active_arms"] * 8
    if n < 33:
        raise ValueError("Need >=33 aligned frames per episode")
    timestamps = arrays["timestamp"]
    if timestamps.shape != (n,) or not np.isfinite(timestamps).all():
        raise ValueError("Invalid timestamps")
    if not np.allclose(np.diff(timestamps), 1 / 25, atol=0.001, rtol=0):
        raise ValueError("Expected aligned 25-Hz timestamps, no dropped ticks or time compression")
    for key in ("state", "action"):
        x = arrays[key]
        if x.shape != (n, d) or not np.issubdtype(x.dtype, np.floating) or not np.isfinite(x).all():
            raise ValueError(f"Invalid {key}; expected finite floating [N,{d}]")
        for arm in range(cfg["active_arms"]):
            q = x[:, arm * 8 + 3:arm * 8 + 7]
            if not np.allclose(np.linalg.norm(q, axis=1), 1, atol=0.001):
                raise ValueError("Expected unit quaternions in qw,qx,qy,qz order")
            if (np.sum(q[1:] * q[:-1], axis=1) < 0).any():
                raise ValueError("Quaternion sign discontinuity; canonicalize each episode before import")
            grip = x[:, arm * 8 + 7]
            if (grip < 0).any() or (grip > 1).any():
                raise ValueError("Expected gripper opening in [0,1], 0 closed / 1 calibrated maximum")
    return n


def check_episode(arrays, cfg):
    expected = {"images", "state", "action", "timestamp"}
    if set(arrays) != expected:
        raise ValueError(f"Episode keys must be {sorted(expected)}")
    n = check_trajectory(arrays, cfg)
    if arrays["images"].shape != (n, 240, 416, 3) or arrays["images"].dtype != np.uint8:
        raise ValueError("Expected uint8 composite RGB [N,240,416,3]")
    return n


def check_raw_episode(arrays, cfg):
    cameras = {"head", "left_wrist"} | ({"right_wrist"} if cfg["active_arms"] == 2 else set())
    if set(arrays) != cameras | {"state", "action", "timestamp"}:
        raise ValueError("Raw episode keys must match the configured cameras, state, action and timestamp")
    n = check_trajectory(arrays, cfg)
    for key in cameras:
        image = arrays[key]
        if (image.ndim != 4 or image.shape[0] != n or image.shape[-1] != 3
                or min(image.shape[1:3]) < 1 or image.dtype != np.uint8):
            raise ValueError(f"Raw camera {key} must be uint8 RGB [N,H,W,3] on the same timeline")
    return n


def load_episode(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def validate_dataset(cfg):
    root = Path(cfg["dataset"])
    manifest = read_json(root / "dataset.json")
    return inspect_dataset(root, manifest, cfg) | {"manifest_sha256": sha256(root / "dataset.json")}


def inspect_dataset(root, manifest, cfg, raw=False):
    expected_schema = "br1-raw-episodes-v1" if raw else "br1-episodes-v1"
    if (manifest.get("schema") != expected_schema or manifest.get("contract") != task_contract(cfg)
            or type(manifest.get("synthetic")) is not bool):
        raise ValueError("Dataset schema/task contract mismatch or missing synthetic flag")
    seen_ids, file_hashes, group_splits, inventory = set(), set(), {}, []
    for row in manifest["episodes"]:
        if set(row) != {"id", "group", "split", "path", "sha256"}:
            raise ValueError("Unexpected episode manifest fields")
        if row["id"] in seen_ids or not row["id"] or not row["group"]:
            raise ValueError("Episode IDs must be unique and recording groups explicit")
        if row["split"] not in {"train", "validation", "test"}:
            raise ValueError("Unknown split")
        if group_splits.setdefault(row["group"], row["split"]) != row["split"]:
            raise ValueError("Recording/session group leaks across splits")
        path = inside(root, row["path"])
        digest = sha256(path)
        if digest != row["sha256"] or digest in file_hashes:
            raise ValueError("Changed or duplicate episode bytes")
        n = (check_raw_episode if raw else check_episode)(load_episode(path), cfg)
        seen_ids.add(row["id"])
        file_hashes.add(digest)
        inventory.append({**row, "frames": n})
    if {r["split"] for r in inventory} != {"train", "validation", "test"}:
        raise ValueError("Need at least one independent episode group in train, validation and test")
    critical = manifest.get("critical_windows", [])
    by_id = {row["id"]: row for row in inventory}
    seen_critical = set()
    for item in critical:
        if set(item) != {"episode_id", "tick", "reason"}:
            raise ValueError("Critical windows need episode_id, tick and reason")
        row = by_id.get(item["episode_id"])
        if (row is None or row["split"] != "train" or type(item["tick"]) is not int
                or not 0 <= item["tick"] <= row["frames"] - 33
                or not isinstance(item["reason"], str) or not item["reason"].strip()
                or (item["episode_id"], item["tick"]) in seen_critical):
            raise ValueError("Invalid, duplicate or held-out critical window")
        seen_critical.add((item["episode_id"], item["tick"]))
    if not critical:
        raise ValueError("Annotate training-only critical windows for the 50/50 sampling recipe")
    return {"schema": "br1-data-validation-v1", "episodes": inventory,
            "critical_windows": critical,
            "synthetic": manifest["synthetic"],
            "contract": manifest["contract"]}


def read_csv(path, fields):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if set(reader.fieldnames or []) != set(fields):
            raise ValueError(f"CSV columns must be: {','.join(fields)}")
        rows = list(reader)
    if not rows or any(set(row) != set(fields) or any(value is None for value in row.values()) for row in rows):
        raise ValueError("CSV must contain complete rows")
    return rows


def index_data(cfg, source, episodes_csv, critical_csv, raw=False, synthetic=False):
    """Build a validated manifest from client files and two simple CSV inventories."""
    root = Path(source).resolve()
    destination = root / "dataset.json"
    if destination.exists():
        raise FileExistsError(f"Dataset manifest already exists: {destination}")
    rows = read_csv(episodes_csv, ("id", "group", "split", "path"))
    for row in rows:
        row["sha256"] = sha256(inside(root, row["path"]))
    critical = read_csv(critical_csv, ("episode_id", "tick", "reason"))
    for row in critical:
        try:
            row["tick"] = int(row["tick"])
        except ValueError as exc:
            raise ValueError("Critical-window ticks must be integers") from exc
    manifest = {"schema": "br1-raw-episodes-v1" if raw else "br1-episodes-v1",
                "synthetic": synthetic, "contract": task_contract(cfg),
                "episodes": rows, "critical_windows": critical}
    report = inspect_dataset(root, manifest, cfg, raw=raw)
    write_json(destination, manifest)
    return report | {"manifest_sha256": sha256(destination), "manifest": str(destination)}


def fit_stats(cfg, report):
    result = {"schema": "br1-minmax-v1", "dataset_sha256": report["manifest_sha256"],
              "active_dimensions": 8 * cfg["active_arms"], "train_episodes": []}
    train = [r for r in report["episodes"] if r["split"] == "train"]
    result["train_episodes"] = [r["id"] for r in train]
    # Stream episodes; no validation/test values enter extrema.
    for key in ("state", "action"):
        low, high = None, None
        for row in train:
            values = load_episode(inside(cfg["dataset"], row["path"]))[key]
            lo, hi = values.min(axis=0), values.max(axis=0)
            low = lo if low is None else np.minimum(low, lo)
            high = hi if high is None else np.maximum(high, hi)
        result[key] = {"min": low.tolist(), "max": high.tolist()}
    return result


def coefficients(stats, key):
    low = np.asarray(stats[key]["min"], dtype=np.float32)
    high = np.asarray(stats[key]["max"], dtype=np.float32)
    width = high - low
    constant = width < 1e-4
    scale = 2 / np.where(constant, 2, width)
    offset = -1 - scale * low
    offset[constant] = -low[constant]
    return scale, offset


def normalize(values, stats, key):
    scale, offset = coefficients(stats, key)
    x = np.asarray(values, dtype=np.float32) * scale + offset
    # Unlike upstream's general loader, don't silently clip out-of-range client data.
    padded = np.zeros((*x.shape[:-1], 16), dtype=np.float32)
    padded[..., :x.shape[-1]] = x
    return padded


def denormalize(values, stats):
    scale, offset = coefficients(stats, "action")
    return (np.asarray(values)[..., :len(scale)] - offset) / scale


def window(episode, tick, stats):
    n = len(episode["state"])
    if not 0 <= tick < n:
        raise ValueError("Tick outside episode")
    targets = tick + np.arange(32)
    valid = targets < n
    actions = normalize(episode["action"][np.minimum(targets, n - 1)], stats, "action")
    active = np.arange(16) < stats["active_dimensions"]
    history = history_indices(int(tick))
    future = tick + np.arange(4, 33, 4)
    return {"images": episode["images"][history],
            "video_target": episode["images"][history + np.minimum(future, n - 1).tolist()],
            "video_is_pad": np.array([False] * 9 + (future >= n).tolist()),
            "proprio": normalize(episode["state"][tick], stats, "state"),
            "action": actions, "valid": valid[:, None] & active[None, :]}


def prepare(cfg, source):
    """Convert explicit raw-camera episodes; source manifest has the same task contract."""
    from bagel_robotics.inference.policy import compose_training_condition
    source = Path(source).resolve()
    manifest = read_json(source / "dataset.json")
    inspect_dataset(source, manifest, cfg, raw=True)
    root = Path(cfg["dataset"])
    root.mkdir(parents=True, exist_ok=False)
    output = {"schema": "br1-episodes-v1", "contract": task_contract(cfg),
              "synthetic": manifest["synthetic"], "episodes": [],
              "critical_windows": manifest["critical_windows"],
              "source_manifest_sha256": sha256(source / "dataset.json")}
    for index, row in enumerate(manifest["episodes"]):
        raw_path = inside(source, row["path"])
        if sha256(raw_path) != row["sha256"]:
            raise ValueError("Raw episode changed")
        raw = load_episode(raw_path)
        frames = []
        for t in range(len(raw["timestamp"])):
            head, left = raw["head"][t], raw["left_wrist"][t]
            right = np.zeros_like(left) if cfg["active_arms"] == 1 else raw["right_wrist"][t]
            for image in (head, left, right):
                if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
                    raise ValueError("Raw cameras must be uint8 HWC RGB")
            image = compose_training_condition(head, left, right)[0]
            frames.append(image.add(1).mul(127.5).round().clamp(0, 255).byte().permute(1, 2, 0).numpy())
        episode = {k: raw[k] for k in ("state", "action", "timestamp")}
        episode["images"] = np.stack(frames)
        check_episode(episode, cfg)
        relative = f"episodes/{index:06d}.npz"
        (root / "episodes").mkdir(exist_ok=True)
        np.savez_compressed(root / relative, **episode)
        output["episodes"].append({**row, "path": relative, "sha256": sha256(root / relative)})
    write_json(root / "dataset.json", output)
    return validate_dataset(cfg)


def make_example(cfg):
    root = Path(cfg["dataset"])
    root.mkdir(parents=True, exist_ok=False)
    rng, rows = np.random.default_rng(7), []
    for index, split in enumerate(("train", "validation", "test")):
        n, d = 40, cfg["active_arms"] * 8
        x = np.zeros((n, d), dtype=np.float32)
        for arm in range(cfg["active_arms"]):
            x[:, arm * 8:arm * 8 + 3] = rng.uniform(0.1, 0.4, (n, 3))
            x[:, arm * 8 + 3] = 1
            x[:, arm * 8 + 7] = rng.uniform(0, 1, n)
        relative = f"episode-{index}.npz"
        np.savez_compressed(root / relative, state=x, action=x.copy(),
                            timestamp=np.arange(n, dtype=np.float64) / 25,
                            images=np.full((n, 240, 416, 3), index * 40, np.uint8))
        rows.append({"id": f"synthetic-{index}", "group": f"synthetic-session-{index}",
                     "split": split, "path": relative, "sha256": sha256(root / relative)})
    write_json(root / "dataset.json", {"schema": "br1-episodes-v1", "contract": task_contract(cfg),
        "synthetic": True, "episodes": rows,
        "critical_windows": [{"episode_id": "synthetic-0", "tick": 4, "reason": "synthetic schema example"}]})
    return validate_dataset(cfg)
