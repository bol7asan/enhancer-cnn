"""Figures: training curves, and filter logos beside their TOMTOM-matched JASPAR motifs."""

import argparse
import json

import logomaker
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from motifs import JASPAR_HEADER  # noqa: F401,E402


def read_meme(path):
    motifs, name, rows = {}, None, None
    for line in open(path):
        if line.startswith("MOTIF "):
            if name:
                motifs[name] = np.array(rows)
            name, rows = line[6:].strip(), []
        elif line.startswith("letter-probability"):
            continue
        elif name is not None and line.strip() and line[0] in " 01.":
            parts = line.split()
            if len(parts) == 4:
                rows.append([float(v) for v in parts])
    if name:
        motifs[name] = np.array(rows)
    return motifs


def info_content(pwm):
    """Bits per base, for a logo."""
    p = np.clip(pwm, 1e-9, 1)
    ic = 2 + (p * np.log2(p)).sum(axis=1)
    return pwm * ic[:, None]


def draw_logo(ax, pwm, title, rc=False):
    if rc:
        pwm = pwm[::-1, ::-1]
    df = pd.DataFrame(info_content(pwm), columns=list("ACGT"))
    logomaker.Logo(df, ax=ax, color_scheme="classic")
    ax.set_title(title, fontsize=8, loc="left")
    ax.set_ylim(0, 2)
    ax.set_xticks([])
    ax.set_yticks([0, 1, 2])
    ax.set_ylabel("bits", fontsize=7)
    ax.tick_params(labelsize=6)
    for s in ax.spines.values():
        s.set_visible(False)


def curves(runs, out):
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    for tag, path in runs:
        r = json.load(open(path))
        ep = [c["epoch"] for c in r["curve"]]
        ax[0].plot(ep, [c["train_loss"] for c in r["curve"]], label=tag)
        ax[1].plot(ep, [c["ap"] for c in r["curve"]], label=tag)
    ax[0].set_xlabel("epoch")
    ax[0].set_ylabel("train loss")
    ax[1].set_xlabel("epoch")
    ax[1].set_ylabel("validation AP")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def motif_panel(filters_meme, jaspar_meme, tomtom_tsv, out, top=6, q_max=0.05,
                null_tsv="results/tomtom_null/tomtom.tsv", n_filters=64):
    f = read_meme(filters_meme)
    j = read_meme(jaspar_meme)
    t = pd.read_csv(tomtom_tsv, sep="\t", comment="#")
    t = t[t["q-value"] <= q_max].sort_values("q-value")
    t = t.drop_duplicates("Query_ID").head(top)
    if t.empty:
        raise SystemExit("no TOMTOM matches below q-value cutoff")

    null = pd.read_csv(null_tsv, sep="\t", comment="#")
    n_null = null[null["q-value"] <= q_max]["Query_ID"].nunique()
    n_hit = pd.read_csv(tomtom_tsv, sep="\t", comment="#")
    n_hit = n_hit[n_hit["q-value"] <= q_max]["Query_ID"].nunique()

    fig, axes = plt.subplots(len(t), 2, figsize=(7, 1.25 * len(t) + 0.6))
    axes = np.atleast_2d(axes)
    for row, (_, m) in enumerate(t.iterrows()):
        q = m["Query_ID"]
        draw_logo(axes[row, 0], f[q], f"{q}  ({int(m['Optimal_offset'])} offset)")
        target = next(k for k in j if k.split()[0] == m["Target_ID"])
        draw_logo(axes[row, 1], j[target],
                  f"{target}   q = {m['q-value']:.1e}", rc=(m["Orientation"] == "-"))
    fig.suptitle(
        f"{n_hit}/{n_filters} filters match a JASPAR motif at q <= {q_max}; "
        f"{n_null}/{n_filters} column-shuffled filters do",
        fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=200)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["curves", "motifs"], required=True)
    a = ap.parse_args()
    if a.what == "curves":
        curves([("sequence only", "results/cnn_seq.json"),
                ("+ accessibility", "results/cnn_seq_signal.json")],
               "figures/training_curves.png")
    else:
        t = motif_panel("results/filters.meme", "results/jaspar.meme",
                        "results/tomtom/tomtom.tsv", "figures/filter_motifs.png")
        print(t[["Query_ID", "Target_ID", "q-value", "Orientation"]].to_string(index=False))


if __name__ == "__main__":
    main()
