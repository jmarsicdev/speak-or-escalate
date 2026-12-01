"""Our stored EGO decisions seen through the other report's metrics (coverage and out-of-span ratio). CPU only, no model calls.

The other report (Lam and Chi, "Edge VLM with Selective Cloud Querying") describes response behaviour with
  Coverage        share of ground-truth reply turns that contain at least one response   (= our "interval recall")
  Out-of-span     share of responses that fall outside every reply interval              (= 1 - our "precision")
and also a near-duplicate ratio, which needs the response TEXT and so cannot be computed from times. As a timing-only stand-in we report
  Repeat share    responses that land in a reply interval that already has an earlier response, as a share of all responses
(it is the part of our "repeats are not punished" convention that a redundancy metric would flag; it is NOT their near-duplicate ratio).

For each stored run, the threshold is set so p(Yes) >= tau on 5, 15 or 30% of that model's own moments (as in D24), and the response rule is
crossing ("edge") or crossing-then-every-6-s ("every6"). A per-question timer with the same number of responses is shown beside it.

    python scripts/their_metrics.py --samples data/processed/pvqa_ego_n100_s1.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from egogate.eval.bootstrap import _groups  # noqa: E402
from egogate.eval.datasets import load_jsonl  # noqa: E402
from d26_checks import RUNS, load, respond  # noqa: E402

SHARES = (0.05, 0.15, 0.30)
# From the other report's Table 1 (minimal architecture, their development split of 65 videos, decisions every 1 s, about 3.8 min per video),
# responses per minute = responses/video divided by 3.79. Different videos, cadence and trigger model: for scale only, not a comparison.
THEIRS = [("their tau=0.5", 19.2, 0.70, 0.21), ("their tau=0.7", 11.6, 0.51, 0.15), ("their tau=0.8", 7.8, 0.33, 0.12),
          ("their tau=0.9", 3.8, 0.17, 0.12), ("their cloud-only", 60.0, 1.00, 0.53)]


def counts(R, iv):
    caught = sum(any(a <= r <= b for r in R) for a, b in iv)
    inside = [any(a <= r <= b for a, b in iv) for r in R]
    per = [sum(a <= r <= b for r in R) for a, b in iv]
    repeats = sum(max(0, c - 1) for c in per)
    return np.array([caught, len(iv), len(R) - sum(inside), len(R), repeats], dtype=float)


def timer_times(t, n):
    if n <= 0:
        return []
    k = min(range(1, len(t) + 1), key=lambda k: abs(-(-len(t) // k) - n))
    return [float(x) for x in t[::k]]


def summarize(arr, mins):
    c, e, fa, n, rep = arr.sum(axis=0)
    return {"per_min": n / mins, "coverage": c / e if e else 0.0, "oos": fa / n if n else 0.0, "repeat": rep / n if n else 0.0}


def boot(arrs, mins, groups, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])
        out.append(summarize(arrs[idx], mins[idx].sum()))
    return {k: np.percentile([o[k] for o in out], [2.5, 97.5]) for k in out[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--runs", nargs="*", default=["8B decider", "Change gate", "Before/after", "2B decider"])
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    samples = [s for s in load_jsonl(a.samples) if s.meta.get("intervals")]
    video_of = {s.id: str(s.video) for s in samples}
    data = load(samples, a.runs)
    print(f"{Path(a.samples).stem}: {len(samples)} questions; runs with stored scores: {list(data)}")
    out = {}
    for name, d in data.items():
        qs = [s for s in samples if s.id in d]
        groups = _groups([s.id for s in qs], video_of)
        mins = np.array([(d[s.id][0][-1] - d[s.id][0][0]) / 60 for s in qs])
        allp = np.concatenate([d[s.id][1] for s in qs])
        print(f"\n== {name}: {len(qs)} questions, {mins.sum():.0f} minutes of video ({mins.mean():.1f} min per video)")
        print(f"{'rule':7s} {'share':>5s} | {'resp/min':>8s} {'coverage':>9s} {'out-of-span':>12s} {'repeat share':>13s} | timer, same count: {'coverage':>9s} {'out-of-span':>12s}")
        for rule in ("edge", "every6"):
            for share in SHARES:
                tau = float(np.quantile(allp, 1 - share))
                arr, tarr = [], []
                for s in qs:
                    t, p, _ = d[s.id]
                    R = respond(t, p, tau, rule, False)
                    iv = s.meta["intervals"]
                    arr.append(counts(R, iv))
                    tarr.append(counts(timer_times(t, len(R)), iv))
                arr, tarr = np.array(arr), np.array(tarr)
                m, tm = summarize(arr, mins.sum()), summarize(tarr, mins.sum())
                ci = boot(arr, mins, groups, a.boot)
                fmt = lambda k: f"{m[k]*100:4.0f}% [{ci[k][0]*100:3.0f},{ci[k][1]*100:3.0f}]"  # noqa: E731
                print(f"{rule:7s} {share*100:4.0f}% | {m['per_min']:8.1f} {fmt('coverage'):>9s} {fmt('oos'):>12s} {fmt('repeat'):>13s} |"
                      f"{'':20s}{tm['coverage']*100:8.0f}% {tm['oos']*100:11.0f}%")
                out[f"{name}|{rule}|{share}"] = {"ours": m, "timer": tm, "ci95": {k: [float(x) for x in v] for k, v in ci.items()}}
    print("\nFor scale only (their Table 1, minimal architecture, their dev split; different videos, cadence and trigger model):")
    print(f"{'':16s} {'resp/min':>8s} {'coverage':>9s} {'out-of-span':>12s}")
    for lab, r, c, o in THEIRS:
        print(f"{lab:16s} {r:8.1f} {c*100:8.0f}% {o*100:11.0f}%")
    Path("results/cache/rescore").mkdir(parents=True, exist_ok=True)
    json.dump(out, open(f"results/cache/rescore/their_metrics_{Path(a.samples).stem}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
