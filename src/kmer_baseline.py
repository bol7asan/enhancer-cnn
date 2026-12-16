"""6-mer logistic regression baseline. Sets the floor the CNN has to beat."""

import argparse
import itertools
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

import data


def kmer_index(k):
    """Map each k-mer to the index of its reverse-complement-collapsed class."""
    comp = {"A": "T", "C": "G", "G": "C", "T": "A"}
    idx, classes = {}, 0
    for t in itertools.product("ACGT", repeat=k):
        s = "".join(t)
        rc = "".join(comp[c] for c in reversed(s))
        if rc in idx:
            idx[s] = idx[rc]
        else:
            idx[s] = classes
            classes += 1
    return idx, classes


def count_kmers(seqs, k):
    idx, n = kmer_index(k)
    x = np.zeros((len(seqs), n), np.float32)
    for i, s in enumerate(seqs):
        for j in range(len(s) - k + 1):
            c = idx.get(s[j : j + k])
            if c is not None:
                x[i, c] += 1
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--donor", default="d54")
    ap.add_argument("--out", default="results/kmer_baseline.json")
    ap.add_argument("--test-donor", default=None)
    ap.add_argument("--gc-idx", default="results/gc_matched_test_idx.npy")
    a = ap.parse_args()

    cfg = data.load_config()
    d = data.load_donor(a.donor, cfg)
    x = count_kmers(d["seq"], a.k)

    tr = data.split_mask(d["chrom"], cfg, "train")
    va = data.split_mask(d["chrom"], cfg, "val")
    te = data.split_mask(d["chrom"], cfg, "test")

    sc = StandardScaler().fit(x[tr])
    m = LogisticRegression(max_iter=2000, alpha=100.0)
    m.fit(sc.transform(x[tr]), d["y"][tr])

    out = {"k": a.k, "donor": a.donor, "n_features": int(x.shape[1])}
    for tag, mask in [("train", tr), ("val", va), ("test", te)]:
        p = m.predict_proba(sc.transform(x[mask]))[:, 1]
        out[tag] = {
            "n": int(mask.sum()),
            "pos_rate": float(d["y"][mask].mean()),
            "auroc": float(roc_auc_score(d["y"][mask], p)),
            "ap": float(average_precision_score(d["y"][mask], p)),
        }
    import os

    if os.path.exists(a.gc_idx):
        sub = np.load(a.gc_idx)
        p = m.predict_proba(sc.transform(x[sub]))[:, 1]
        out["test_gc_matched"] = {
            "n": int(len(sub)),
            "pos_rate": float(d["y"][sub].mean()),
            "auroc": float(roc_auc_score(d["y"][sub], p)),
            "ap": float(average_precision_score(d["y"][sub], p)),
        }
    if a.test_donor:
        d2 = data.load_donor(a.test_donor, cfg)
        x2 = count_kmers(d2["seq"], a.k)
        p = m.predict_proba(sc.transform(x2))[:, 1]
        out["other_donor"] = {a.test_donor: {
            "n": int(len(p)),
            "pos_rate": float(d2["y"].mean()),
            "auroc": float(roc_auc_score(d2["y"], p)),
            "ap": float(average_precision_score(d2["y"], p)),
        }}
    np.save("results/kmer_coef.npy", m.coef_[0])
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
