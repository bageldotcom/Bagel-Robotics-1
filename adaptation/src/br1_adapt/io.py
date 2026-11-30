"""Small explicit provenance records, with paths relative to their manifest."""
import hashlib
import json
from pathlib import Path

UPSTREAM_COMMIT = "5ee336773d06019ff3d260ac4a9124f69d7dd7f7"
BASE_MANIFEST = Path(__file__).parent / "resources/base_model.json"


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def inside(root, relative):
    path = (Path(root) / relative).resolve()
    if not path.is_relative_to(Path(root).resolve()) or not path.is_file():
        raise ValueError(f"Missing or external dataset file: {relative}")
    return path


def config(path):
    path = Path(path).resolve()
    value = read_json(path)
    required = {"schema", "task", "fps", "active_arms", "coordinate_frame", "gripper",
                "camera_mapping", "dataset", "base_bundle", "wan_root", "training", "inference"}
    if set(value) != required or value["schema"] != "br1-task-v1":
        raise ValueError("Expected the exact br1-task-v1 configuration fields")
    if value["fps"] != 25 or value["active_arms"] not in (1, 2):
        raise ValueError("This release supports 25 Hz, single-left-slot EE8 or dual-arm EE16 only")
    if not all(isinstance(value[k], str) and value[k].strip()
               for k in ("task", "coordinate_frame", "gripper")):
        raise ValueError("Specify task, measured robot base frame, and gripper convention")
    if value["camera_mapping"] != {"head": "head", "left_wrist": "left_wrist",
                                  "right_wrist": "black" if value["active_arms"] == 1 else "right_wrist"}:
        raise ValueError("Use explicit head/left_wrist/right_wrist mapping; single arm uses a black right view")
    t, i = value["training"], value["inference"]
    if set(t) != {"steps", "video_lr", "action_lr", "seed", "validate_every", "validation_windows"}:
        raise ValueError("Unexpected training settings")
    for k in ("steps", "seed", "validate_every", "validation_windows"):
        if type(t[k]) is not int or t[k] < (0 if k == "seed" else 1):
            raise ValueError(f"Invalid training {k}")
    if t["steps"] % 2:
        raise ValueError("Use an even update count for exactly 50% broad / 50% critical windows")
    if t["validate_every"] % 2:
        raise ValueError("Validate at even update counts so selected checkpoints preserve the 50/50 mixture")
    if not all(isinstance(t[k], (float, int)) and 0 < t[k] <= 0.001 for k in ("video_lr", "action_lr")):
        raise ValueError("Video and action learning rates must be in (0,0.001]")
    if i != {"steps": 10, "sigma_shift": 1.0, "horizon": 32, "replan_steps": 16}:
        raise ValueError("Keep the reference 10-step / shift-1 / horizon-32 / replan-16 settings")
    for key in ("dataset", "base_bundle", "wan_root"):
        p = Path(value[key]).expanduser()
        value[key] = str((path.parent / p).resolve()) if not p.is_absolute() else str(p.resolve())
    return value


def task_contract(cfg):
    return {k: cfg[k] for k in ("task", "fps", "active_arms", "coordinate_frame", "gripper", "camera_mapping")}


def _verified_upstream():
    import importlib.util
    spec = importlib.util.find_spec("bagel_robotics")
    if spec is None or not spec.origin:
        raise ValueError("Install requirements-gpu.txt to get the pinned BR-1 runtime")
    root = Path(spec.origin).parent
    pin = read_json(Path(__file__).parent / "resources/upstream.json")
    if pin.get("path_encoding") != "sha256":
        raise ValueError("Expected BR-1 source path identities")
    paths = {hashlib.sha256(p.relative_to(root).as_posix().encode()).hexdigest(): p
             for p in root.rglob("*") if p.is_file() and p.suffix in {".py", ".json", ".yaml"}}
    verified = {}
    for identity, digest in pin["files"].items():
        path = paths.get(identity)
        if path is None or not path.resolve().is_relative_to(root.resolve()) or sha256(path) != digest:
            raise ValueError(f"BR-1 runtime differs from the reviewed source pin: {identity}")
        verified[identity] = path
    return root, pin, verified


def verify_upstream():
    _, pin, _ = _verified_upstream()
    return {"commit": pin["commit"], "verified_files": len(pin["files"])}


def upstream_binding(role):
    """Resolve a semantic BR-1 binding from verified package-relative path IDs."""
    root, pin, paths = _verified_upstream()
    identity = pin.get("bindings", {}).get(role)
    if identity not in paths:
        raise ValueError(f"Missing verified BR-1 source binding: {role}")
    return paths[identity].relative_to(root)


def source_identity():
    root = Path(__file__).parent
    files = {str(p.relative_to(root)): sha256(p) for p in sorted(root.rglob("*"))
             if p.is_file() and p.suffix in {".py", ".json"}}
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
