"""Negative controls for the five-task tabletop simulation.

python checks.py              run basic regression tests
python checks.py --ablation  also compare feedback with replay on 24 layouts
"""

import json
import sys
from copy import deepcopy
from pathlib import Path
import numpy as np
from five_demos import Table, judge, mj, TASKS, fingerprints, seed_list


def paired(seed):
    # Make the exact same initial world three times. In trial A use feedback
    # under disturbance. In B record the controls needed *without* disturbance.
    # In C play B's controls while the two pushes from A fire by clock time.
    a = Table("disturb", seed).play()
    assert len(a.events) == 2
    b = Table("disturb", seed)
    c = Table("disturb", seed)
    for k in a.items:
        assert np.array_equal(a.starts[k][0], b.starts[k][0])
        assert np.array_equal(a.starts[k][0], c.starts[k][0])
        assert a.starts[k][1] == b.starts[k][1] == c.starts[k][1]
    b.task = "jepa"  # same model, disable only the two pushes
    tape = []
    move, see = b.move, b.see

    def record_move(*args):
        tape.append(deepcopy(args))
        return move(*args)

    def record_sample(k):
        tape.append(None)
        return see(k)

    b.move, b.see = record_move, record_sample
    b.play()
    c.shoves = [
        (name, t, sign, strength)
        for (name, _, sign, strength), (t, _, _) in zip(c.shoves, a.events)
    ]
    c.error = ""
    for args in tape:
        if args is None:
            c.step(2)  # preserve sampling latency, DO NOT read the measurement
        else:
            c.move(*args)
    for _ in range(40):
        c.step(6)
    mj.mj_forward(c.m, c.d)
    assert len(c.events) == 2
    assert all(
        abs(x[0] - y[0]) <= 0.0041 and x[1] == y[1] for x, y in zip(a.events, c.events)
    )
    return {
        "seed": seed,
        "pushes": [[round(t, 3), k] for t, k, _ in a.events],
        "feedback": judge(a),
        "clean": judge(b),
        "replay": judge(c),
    }


def self_test():
    policy = Path(__file__).with_name("policy.py").read_bytes()
    main = Path(__file__).with_name("five_demos.py").read_bytes()
    assert (
        policy
        == main.split(b"# --- BEGIN POLICY ---\n")[1].split(b"# --- END POLICY ---")[0]
    )
    assert len(policy) <= 5000
    sets = [set(range(100000))]
    for master in (20261229, 641927):
        for split, n in [("test", 500), ("vision", 50), ("stress", 100)]:
            batch = set(seed_list(split, master, n))
            assert len(batch) == n and all(batch.isdisjoint(s) for s in sets)
            sets.append(batch)
    # Suppress all control actions. Merely entering a scene cannot count as a win.
    for t in TASKS:
        env = Table(t, 4)
        env.error = ""
        assert not judge(env)["ok"]
        env.play()
        assert judge(env)["ok"], (t, judge(env))
    # Regression for the first controller's palm/lid interference.
    assert judge(Table("pods", 376298603).play())["ok"]
    print("PASS: size / splits / no-action controls / five demos / lid regression")


if __name__ == "__main__":
    self_test()
    if "--ablation" in sys.argv:
        episodes = [paired(seed) for seed in range(600, 624)]
        summary = {
            k: sum(ep[k]["ok"] for ep in episodes)
            for k in ["feedback", "clean", "replay"]
        }
        print(summary)
        output = dict(
            info=fingerprints(), n=len(episodes), passed=summary, episodes=episodes
        )
        Path("ablation.json").write_text(json.dumps(output, indent=2), encoding="utf8")
