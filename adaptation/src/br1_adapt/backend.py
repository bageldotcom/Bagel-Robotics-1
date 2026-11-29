"""BR-1 compatibility aliases backed by the unchanged, hash-verified runtime."""
from contextlib import redirect_stdout
from importlib import import_module
from io import StringIO
import inspect
from pathlib import Path
from tempfile import TemporaryDirectory

from .io import BASE_MANIFEST, read_json, upstream_binding, verify_upstream, write_json


def create_br1_policy(**kwargs):
    """Use the runtime's public policy factory, preserving its constructor inputs."""
    from bagel_robotics.inference.policy import get_model
    return get_model(kwargs)


def br1_model_class():
    """Expose the native joint model through a verified semantic source binding."""
    from torch import nn
    relative = upstream_binding("joint_model")
    module = import_module("bagel_robotics." + ".".join(relative.with_suffix("").parts))
    classes = [value for value in vars(module).values()
               if inspect.isclass(value) and value.__module__ == module.__name__
               and issubclass(value, nn.Module)]
    if len(classes) != 1:
        raise ValueError("The pinned BR-1 joint model binding is ambiguous")
    return classes[0]


def resolve_base_manifest():
    """Keep encoder coordinates in the pinned runtime and retain all asset hashes."""
    verify_upstream()
    from bagel_robotics.inference.assets import load_manifest
    manifest = read_json(BASE_MANIFEST)
    source = manifest["wan"].pop("repository_source", None)
    native = load_manifest()
    if (source != "pinned_br1_runtime"
            or manifest["wan"]["revision"] != native["wan"]["revision"]
            or manifest["wan"]["files"] != native["wan"]["files"]):
        raise ValueError("BR-1 encoder assets differ from the pinned runtime")
    manifest["wan"]["repo"] = native["wan"]["repo"]
    return manifest


def download_br1_assets(cfg):
    """Resolve native asset metadata only for the duration of the download."""
    from bagel_robotics.inference.download import main as download
    manifest = resolve_base_manifest()
    with TemporaryDirectory(prefix="br1-assets-") as directory:
        path = Path(directory) / "resolved-model.json"
        write_json(path, manifest)
        with redirect_stdout(StringIO()):
            download(["--manifest", str(path), "--bundle", cfg["base_bundle"], "--wan-root", cfg["wan_root"]])
    return {"model_download_and_full_hash_verification": True}
