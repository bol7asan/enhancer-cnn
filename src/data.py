"""Load regions.bed + regions.fa into one-hot arrays, split by chromosome."""

import numpy as np
import yaml

BASES = {"A": 0, "C": 1, "G": 2, "T": 3}


def load_config(path="config.yaml"):
    with open(path) as fh:
        return yaml.safe_load(fh)


def read_regions(bed, fa):
    chroms, labels, signal, names = [], [], [], []
    for line in open(bed):
        f = line.split()
        chroms.append(f[0])
        names.append(f[3])
        signal.append(float(f[4]))
        labels.append(int(f[5]))

    seqs, cur = [], None
    for line in open(fa):
        if line[0] == ">":
            if cur is not None:
                seqs.append(cur)
            cur = []
        else:
            cur.append(line.strip())
    seqs.append(cur)
    seqs = ["".join(s).upper() for s in seqs]

    assert len(seqs) == len(chroms), (len(seqs), len(chroms))
    return names, np.array(chroms), seqs, np.array(labels, np.int8), np.array(signal, np.float32)


def one_hot(seqs, width):
    """(n, 4, width) uint8. N and any other character become all-zero columns."""
    x = np.zeros((len(seqs), 4, width), np.uint8)
    for i, s in enumerate(seqs):
        for j, c in enumerate(s[:width]):
            k = BASES.get(c)
            if k is not None:
                x[i, k, j] = 1
    return x


def n_fraction(seqs, width):
    return np.array([sum(c not in BASES for c in s[:width]) / width for s in seqs], np.float32)


def split_mask(chroms, cfg, which):
    return np.isin(chroms, cfg["splits"][which])


def load_donor(donor, cfg, max_n_fraction=0.1):
    bed = f"data/{donor}/regions.bed"
    fa = f"data/{donor}/regions.fa"
    names, chroms, seqs, y, sig = read_regions(bed, fa)
    w = cfg["window"]
    keep = n_fraction(seqs, w) <= max_n_fraction
    seqs = [s for s, k in zip(seqs, keep) if k]
    x = one_hot(seqs, w)
    return dict(
        name=np.array(names)[keep], chrom=chroms[keep], x=x, y=y[keep], signal=sig[keep],
        seq=seqs,
    )
