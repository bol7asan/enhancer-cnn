"""First-layer filters -> PWMs -> MEME file, for TOMTOM against JASPAR.

A filter's PWM is built from the subsequences that activate it most strongly,
following Alipanahi et al. 2015: take every window whose activation clears half
the filter's maximum activation over the data, stack them, count bases.

Also writes a null set: the same filters with their position columns shuffled,
so TOMTOM hit counts can be compared against chance.
"""

import argparse
import json

import numpy as np
import torch

import data
from model import EnhancerCNN

JASPAR_HEADER = """MEME version 4

ALPHABET= ACGT

strands: + -

Background letter frequencies
A 0.25 C 0.25 G 0.25 T 0.25

"""


def write_meme(path, pwms, names, nsites):
    with open(path, "w") as fh:
        fh.write(JASPAR_HEADER)
        for pwm, name, n in zip(pwms, names, nsites):
            pwm = np.asarray(pwm, float)
            fh.write(f"MOTIF {name}\n")
            fh.write(f"letter-probability matrix: alength= 4 w= {pwm.shape[0]} nsites= {n} E= 0\n")
            for row in pwm:
                fh.write(" " + " ".join(f"{v:.6f}" for v in row) + "\n")
            fh.write("\n")


@torch.no_grad()
def filter_pwms(net, x, batch=256, top_sites=1000, pseudocount=0.25):
    """Return (pwms, nsites) for every first-layer filter.

    Takes the top_sites most strongly activating windows per filter, rather than
    every window over a fixed fraction of the maximum: thresholding on a fraction
    of the max lets one outlier activation admit tens of thousands of background
    windows, and the resulting PWM carries almost no information.
    """
    conv = net.conv[0]
    w = int(conv.weight.shape[2])
    nf = int(conv.weight.shape[0])
    pad = w // 2

    acts = []
    for i in range(0, len(x), batch):
        xb = torch.from_numpy(x[i : i + batch]).float()
        acts.append(torch.relu(conv(xb)).numpy())
    a = np.concatenate(acts)  # (n, nf, L)

    counts = np.full((nf, w, 4), pseudocount)
    nsites = np.zeros(nf, int)
    for f in range(nf):
        flat = a[:, f, :].ravel()
        n_take = min(top_sites, int((flat > 0).sum()))
        if n_take == 0:
            continue
        order = np.argpartition(-flat, n_take - 1)[:n_take]
        rows, pos = np.unravel_index(order, a[:, f, :].shape)
        for r, p in zip(rows, pos):
            s = p - pad
            if s < 0 or s + w > x.shape[2]:
                continue
            counts[f] += x[r, :, s : s + w].T
            nsites[f] += 1

    pwms = counts / counts.sum(axis=2, keepdims=True)
    return pwms, nsites, top_sites


def shuffled(pwms, rng):
    out = np.empty_like(pwms)
    for i, p in enumerate(pwms):
        out[i] = p[rng.permutation(p.shape[0])]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="results/cnn_seq.pt")
    ap.add_argument("--donor", default="d54")
    ap.add_argument("--split", default="train")
    ap.add_argument("--max-regions", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    cfg = data.load_config()
    d = data.load_donor(a.donor, cfg)
    mask = data.split_mask(d["chrom"], cfg, a.split)
    x = d["x"][mask][: a.max_regions]

    net = EnhancerCNN()
    net.load_state_dict(torch.load(a.checkpoint, map_location="cpu"))
    net.eval()

    pwms, nsites, top_sites = filter_pwms(net, x)
    keep = nsites >= 100
    names = [f"filter{i}" for i in range(len(pwms))]

    write_meme("results/filters.meme", pwms[keep], [n for n, k in zip(names, keep) if k],
               nsites[keep])
    rng = np.random.default_rng(a.seed)
    write_meme("results/filters_shuffled.meme", shuffled(pwms[keep], rng),
               [f"{n}_shuf" for n, k in zip(names, keep) if k], nsites[keep])

    np.save("results/filter_pwms.npy", pwms)
    with open("results/filter_sites.json", "w") as fh:
        json.dump({"nsites": nsites.tolist(), "kept": int(keep.sum()),
                   "total": int(len(pwms)), "top_sites": top_sites,
                   "regions_used": int(len(x))}, fh, indent=2)
    print(f"{keep.sum()}/{len(pwms)} filters kept")


if __name__ == "__main__":
    main()
