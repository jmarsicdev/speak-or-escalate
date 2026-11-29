"""D28: the D25 A routing test for any edge and cloud pair, so routing results from different models are on one footing.

    python scripts/d28_route_grid.py --samples data/processed/ovo_far_val.jsonl \
        --edge results/cache/decider/<edge dir> --cloud results/cache/decider/<cloud dir> [--require <dir> ...]

Same rule and scoring as scripts/d25_route_cusum.py part A (its helpers are imported, not copied): each model's p(Yes) becomes its percentile
among its own moments; a budget of moments takes the cloud's percentile, the rest keep the edge's; responses on upward crossings at the 15% share;
counting and tutorial questions; F1 gap over the per-question timer with repeats not punished; router minus random with a video-level interval.

Routers, all given the same number of cloud calls:
  uncertain   the edge moments nearest its 15% threshold, on either side (D25 A)
  below       the edge moments just below its 15% threshold (the "unsure band" of scripts/replay_routing.py, expressed in this scheme)
  random      20 draws

Moments are those both caches have, from 5 s on (as in d24_combine.load_signals). `--require` restricts to questions that further caches also
have, so two cloud models can be compared on the same questions. Unlike D25 A this does not need the change gate or the matcher similarities,
so its moment set can differ slightly from d25_route_cusum.py's.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bootstrap_rescore import perceptual_gap  # noqa: E402
from d24_combine import T_MIN, labels  # noqa: E402
from d25_route_cusum import boot, global_pct, p_of, timer_rows  # noqa: E402
from egogate.eval.datasets import load_jsonl  # noqa: E402
from egogate.matcher_replay import auc  # noqa: E402
from rescore_thresholds import detect  # noqa: E402

BUDGETS, SHARE = (0.05, 0.10, 0.20, 0.30, 0.50), 0.15


def read(d: Path, qid: str):
    f = d / f"{qid}.jsonl"
    return {round(r["t"], 3): p_of(r) for r in (json.loads(x) for x in open(f) if x.strip())} if f.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--edge", required=True)
    ap.add_argument("--cloud", required=True)
    ap.add_argument("--require", nargs="*", default=[], help="further cache dirs a question must be in")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    samples = load_jsonl(a.samples)
    video_of = {s.id: str(s.video) for s in samples}

    sig, edge, cloud = {}, {}, {}
    for s in samples:
        e, c = read(Path(a.edge), s.id), read(Path(a.cloud), s.id)
        if s.task == "CRR" or e is None or c is None or any(not (Path(r) / f"{s.id}.jsonl").exists() for r in a.require):
            continue
        ts = [t for t in sorted(set(e) & set(c)) if t >= T_MIN]
        if len(ts) < 5:
            continue
        sig[s.id] = (np.array(ts), {})
        edge[s.id], cloud[s.id] = np.array([e[t] for t in ts]), np.array([c[t] for t in ts])
    ss = [s for s in samples if s.id in sig]
    all_e, all_c = np.concatenate([edge[s.id] for s in ss]), np.concatenate([cloud[s.id] for s in ss])
    e_pct = {s.id: global_pct(edge[s.id], all_e) for s in ss}
    c_pct = {s.id: global_pct(cloud[s.id], all_c) for s in ss}
    keys = [(s.id, i) for s in ss for i in range(len(sig[s.id][0]))]
    thr = 1 - SHARE
    pri = {"uncertain": np.array([-abs(e_pct[q][i] - thr) for q, i in keys]),
           "below": np.array([e_pct[q][i] if e_pct[q][i] < thr else -1.0 for q, i in keys])}
    boots = boot(ss, video_of)
    print(f"{len(ss)} counting + tutorial questions, {len(keys)} moments; edge {Path(a.edge).name}; cloud {Path(a.cloud).name}")
    print(f"distinct values: edge {len(np.unique(all_e))}, cloud {len(np.unique(all_c))} (few distinct values mean many tied percentiles)")

    def evaluate(mask):
        score, k = {}, 0
        for s in ss:
            n = len(sig[s.id][0])
            score[s.id] = np.where(mask[k:k + n], c_pct[s.id], e_pct[s.id])
            k += n
        aucs = {s.id: auc(score[s.id][lab], score[s.id][~lab]) for s in ss if (lab := labels(s, sig[s.id][0])).any() and (~lab).any()}
        tau = float(np.quantile(np.concatenate([score[s.id] for s in ss]), 1 - SHARE))
        dets = {s.id: detect(sig[s.id][0], score[s.id], tau, s.task, "edge") for s in ss}
        return aucs, timer_rows(ss, sig, dets), sum(len(v) for v in dets.values())

    def summary(aucs, rows):
        return float(np.mean(list(aucs.values()))), perceptual_gap(list(rows.values()))

    res = {"edge": a.edge, "cloud": a.cloud, "n_questions": len(ss), "n_moments": len(keys), "budgets": {}}
    for name, mask in (("edge everywhere", np.zeros(len(keys), bool)), ("cloud everywhere", np.ones(len(keys), bool))):
        aa, rw, n = evaluate(mask)
        res[name] = {"auc": summary(aa, rw)[0], "gap": summary(aa, rw)[1], "responses": n}
        print(f"  {name:<17} AUC {res[name]['auc']:.3f}   F1 gap over timer {res[name]['gap']:+5.1f}   {n} responses")
    for B in BUDGETS:
        n = int(round(B * len(keys)))
        rand = []
        for seed in range(20):
            m = np.zeros(len(keys), bool)
            m[np.random.default_rng(seed).choice(len(keys), n, replace=False)] = True
            rand.append(evaluate(m))
        rr = {q: tuple([rand[0][1][q][0]] + [float(np.mean([r[1][q][j] for r in rand])) for j in range(1, 5)]) for q in rand[0][1]}
        g_rand = perceptual_gap(list(rr.values()))
        out = {"calls": n, "random": g_rand}
        line = f"  budget {int(B * 100):>2d}% ({n:>4d} calls): random {g_rand:+5.1f}"
        for name, p in pri.items():
            m = np.zeros(len(keys), bool)
            m[np.argsort(-p, kind="stable")[:n]] = True
            aa, rw, _ = evaluate(m)
            g = perceptual_gap(list(rw.values()))
            bs = [perceptual_gap([rw[q] for q in b]) - perceptual_gap([rr[q] for q in b]) for b in boots]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            out[name] = {"gap": g, "minus_random": g - g_rand, "ci": [float(lo), float(hi)]}
            line += f" | {name} {g:+5.1f} ({g - g_rand:+5.1f} [{lo:+5.1f},{hi:+5.1f}]{'*' if lo > 0 or hi < 0 else ''})"
        res["budgets"][str(B)] = out
        print(line)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1, default=float)
        print(f"-> {a.out}")


if __name__ == "__main__":
    main()
