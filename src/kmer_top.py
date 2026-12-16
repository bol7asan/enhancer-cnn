"""Strongest 6-mers in the logistic baseline, written out for eyeballing against motifs."""

import argparse

import numpy as np

from kmer_baseline import kmer_index

COMP = {"A": "T", "C": "G", "G": "C", "T": "A"}


def rc(s):
    return "".join(COMP[c] for c in reversed(s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coef", default="results/kmer_coef.npy")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--out", default="results/kmer_top.tsv")
    a = ap.parse_args()

    coef = np.load(a.coef)
    idx, _ = kmer_index(a.k)
    rep = {}
    for s, c in idx.items():
        rep.setdefault(c, s)

    order = np.argsort(coef)
    with open(a.out, "w") as fh:
        fh.write("direction\tkmer\trevcomp\tcoef\n")
        for c in order[::-1][: a.n]:
            fh.write(f"marked\t{rep[c]}\t{rc(rep[c])}\t{coef[c]:+.4f}\n")
        for c in order[: a.n]:
            fh.write(f"unmarked\t{rep[c]}\t{rc(rep[c])}\t{coef[c]:+.4f}\n")
    print(open(a.out).read())


if __name__ == "__main__":
    main()
