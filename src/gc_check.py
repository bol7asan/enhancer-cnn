"""How much of the signal is GC content alone?

Reports AUROC of GC fraction used directly as a score, and the AUROC of the
k-mer baseline restricted to a GC-matched subset of the test chromosomes.
"""

import argparse
import json

import numpy as np
from sklearn.metrics import roc_auc_score

import data


def gc(seqs):
    return np.array([(s.count("G") + s.count("C")) / max(len(s), 1) for s in seqs], np.float32)


def gc_matched(g, y, bins=20, rng=None):
    """Down-sample the majority class within GC bins so both classes share a GC profile."""
    rng = rng or np.random.default_rng(0)
    edges = np.quantile(g, np.linspace(0, 1, bins + 1))
    # half-open bins so a region near an edge is not counted twice
    assign = np.clip(np.searchsorted(edges, g, side="right") - 1, 0, bins - 1)
    keep = []
    for k in range(bins):
        b = np.where(assign == k)[0]
        pos, neg = b[y[b] == 1], b[y[b] == 0]
        n = min(len(pos), len(neg))
        if n:
            keep += list(rng.choice(pos, n, replace=False))
            keep += list(rng.choice(neg, n, replace=False))
    return np.array(sorted(keep))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor", default="d54")
    ap.add_argument("--out", default="results/gc_check.json")
    a = ap.parse_args()

    cfg = data.load_config()
    d = data.load_donor(a.donor, cfg)
    g = gc(d["seq"])
    y = d["y"]

    out = {}
    for tag in ["train", "val", "test"]:
        m = data.split_mask(d["chrom"], cfg, tag)
        out[tag] = {
            "gc_mean_pos": float(g[m][y[m] == 1].mean()),
            "gc_mean_neg": float(g[m][y[m] == 0].mean()),
            "auroc_gc_only": float(roc_auc_score(y[m], g[m])),
        }
    te = np.where(data.split_mask(d["chrom"], cfg, "test"))[0]
    sub = te[gc_matched(g[te], y[te])]
    out["test_gc_matched"] = {"n": int(len(sub)), "pos_rate": float(y[sub].mean()),
                              "auroc_gc_only": float(roc_auc_score(y[sub], g[sub]))}
    np.save("results/gc_matched_test_idx.npy", sub)
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
