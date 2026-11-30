"""Exact 50/50 update mix, with shuffled coverage cycles in both pools."""
import numpy as np


def pools(report):
    rows = {r["id"]: r for r in report["episodes"] if r["split"] == "train"}
    broad = []
    for row in rows.values():
        last = row["frames"] - 33  # all 32 actions and the +32 video target exist
        ticks = sorted(set(range(0, last + 1, 32)) | {last})
        broad.extend((row["id"], tick) for tick in ticks)
    critical = [(r["episode_id"], r["tick"]) for r in report["critical_windows"]]
    if not broad or not critical:
        raise ValueError("Both broad and critical training pools must be nonempty")
    return {"broad": broad, "critical": critical}


def schedule(report, steps, seed):
    if type(steps) is not int or steps < 2 or steps % 2:
        raise ValueError("Even update count required for the exact 50/50 mixture")
    candidates = pools(report)
    rng = np.random.default_rng(seed)
    queues = {"broad": [], "critical": []}
    for index in range(steps):
        pool = "broad" if index % 2 == 0 else "critical"
        if not queues[pool]:
            queues[pool] = rng.permutation(len(candidates[pool])).tolist()
        episode, tick = candidates[pool][queues[pool].pop()]
        yield {"pool": pool, "episode": episode, "tick": tick}


def preview(report, steps, seed):
    windows = list(schedule(report, steps, seed))
    candidates = pools(report)
    return {"dataset_sha256": report["manifest_sha256"], "seed": seed,
            "optimizer_updates": steps, "model_loaded": False,
            "pool_sizes": {name: len(values) for name, values in candidates.items()},
            "updates": {name: sum(w["pool"] == name for w in windows) for name in candidates},
            "unique_windows": {name: len({(w["episode"], w["tick"]) for w in windows if w["pool"] == name})
                               for name in candidates}, "windows": windows}
