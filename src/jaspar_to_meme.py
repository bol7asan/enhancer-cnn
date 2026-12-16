"""Write JASPAR CORE vertebrates to a MEME file for TOMTOM."""

import argparse

from pyjaspar import jaspardb

from motifs import write_meme


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", default="JASPAR2024")
    ap.add_argument("--out", default="results/jaspar.meme")
    a = ap.parse_args()

    ms = jaspardb(release=a.release).fetch_motifs(collection="CORE", tax_group=["vertebrates"])
    pwms, names, nsites = [], [], []
    for m in ms:
        counts = [[m.counts[b][i] for b in "ACGT"] for i in range(m.length)]
        tot = [sum(r) for r in counts]
        pwms.append([[c / t for c in r] for r, t in zip(counts, tot)])
        names.append(f"{m.matrix_id} {m.name}")
        nsites.append(int(tot[0]))
    write_meme(a.out, pwms, names, nsites)
    print(f"{len(ms)} motifs -> {a.out}")


if __name__ == "__main__":
    main()
