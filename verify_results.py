"""Verify the provenance and counts of the archived simulation reports."""
import hashlib
import json
from pathlib import Path

from five_demos import TASKS, seed_list

ROOT = Path(__file__).parent


def check():
    seen = set(range(100_000))
    for folder, script, master in (("results", "five_demos.py", 641927),
                                   ("history", "history/first.py", 20261229)):
        raw = (ROOT / script).read_bytes()
        policy = raw.split(b"# --- BEGIN POLICY ---\n")[1].split(b"# --- END POLICY ---")[0]
        for split, n, name in (("test", 500, "pose_test"), ("stress", 100, "stress"),
                               ("vision", 50, "vision")):
            report = json.loads((ROOT / folder / (name + ".json")).read_text())
            info = report["info"]
            assert info["script_sha256"] == hashlib.sha256(raw).hexdigest()
            assert info["policy_sha256"] == hashlib.sha256(policy).hexdigest()
            assert info["policy_bytes"] == len(policy)
            assert (info["split"], info["seed"], info["per_task"]) == (split, master, n)
            batch = set(seed_list(split, master, n))
            assert len(batch) == n and not batch.intersection(seen)
            seen.update(batch)
            episodes = report["episodes"]
            assert len(episodes) == len(TASKS) * n
            for task in TASKS:
                rows = [e for e in episodes if e["task"] == task]
                assert {e["seed"] for e in rows} == batch
                assert all(e["ok"] == (not e["fail"]) for e in rows)
                assert sum(e["ok"] for e in rows) == report["passed"][task]
            print(folder, split, report["passed"])
    paired = json.loads((ROOT / "results/ablation.json").read_text())
    assert len(paired["episodes"]) == paired["n"] == 24
    for name in ("feedback", "clean", "replay"):
        assert sum(e[name]["ok"] for e in paired["episodes"]) == paired["passed"][name]


if __name__ == "__main__":
    check()
