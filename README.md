# enhancer-cnn

Can DNA sequence alone tell a H3K27ac-marked distal accessible region from an
unmarked one, in human prostate tissue? And do the first-layer filters of a CNN
trained on that task recover the motifs of the prostate lineage factors?

Short answers: yes at AUROC 0.78 on held-out chromosomes, but almost all of
that is 6-mer composition — a logistic regression on 6-mer counts gets 0.77 —
and the CNN filters do not recover motifs above chance.

## Data

ENCODE human prostate gland tissue, GRCh38. Two male donors, used separately:

| | ATAC / DNase | H3K27ac | H3K4me1 | H3K4me3 |
|---|---|---|---|---|
| 54 yr (`d54`, trained on) | ENCSR999NKW | ENCSR763IDK | ENCSR642CSX | ENCSR748RBT |
| 37 yr (`d37`, held out)   | ENCSR564FZH | ENCSR841AJO | ENCSR155XVP | ENCSR153NDQ |

File accessions are in `config.yaml`, download URLs in `resources/peak_urls.tsv`.

Candidates are ATAC (or DNase) summits widened to 600 bp, with H3K4me3 peaks
and anything within 2 kb of a GENCODE v27 TSS removed. A region is positive if
it overlaps an H3K27ac peak.

`d54`: 31,902 regions, 25.1% positive. `d37`: 42,744 regions, 39.2% positive.

Two things to be clear about. H3K27ac is a proxy for enhancer activity, not a
functional assay, so "active" here means "H3K27ac-marked" and nothing more.
And the plan was to call the negatives *poised* by requiring H3K4me1, but the
H3K4me1 peak set for this donor covers only about 10% of distal accessible
regions — too sparse to filter on without throwing away 90% of the data. So
the negatives are unmarked distal accessible regions, which is a weaker and
noisier class than poised enhancers.

## Splits

By chromosome, never at random: train chr1–chr16, validate chr17–chr18, test
chr19–chr22. Enhancers cluster and paralogous sequence repeats, so a random
split puts near-duplicate regions on both sides of the boundary. The test
chromosomes were scored once, from the checkpoint with the best validation AP.

Donor 37 is a second test set: a different person, same tissue, never trained on.

## Results

All numbers are on chromosomes the model never saw. Positive rate is given
because average precision cannot be read without it.

| | test AUROC | test AP | GC-matched test AUROC | donor 37 AUROC |
|---|---|---|---|---|
| GC fraction alone | 0.566 | — | 0.501 | — |
| 6-mer logistic regression | 0.771 | 0.579 | 0.763 | 0.672 |
| CNN, sequence only | 0.778 | 0.589 | 0.769 | 0.660 |
| CNN + accessibility | 0.781 | 0.591 | 0.776 | 0.667 |

Positive rate: 0.294 on the test chromosomes, 0.500 on the GC-matched subset,
0.392 on donor 37. n = 2,249 test regions, so a difference of 0.01 AUROC is
inside the noise.

Three things follow:

- The CNN does not beat the 6-mer baseline by anything meaningful. 160k
  parameters buy 0.007 AUROC over counting 6-mers.
- The signal is not GC content. GC alone scores 0.566, and on a GC-matched
  subset where GC alone scores 0.501, the models hold their accuracy.
- Nothing transfers well between donors. Both models drop 0.10 to 0.12 AUROC on
  a second donor's prostate tissue, and the CNN drops slightly further than the
  baseline it was supposed to improve on.

`figures/training_curves.png` shows validation AP peaking around epoch 7–10 and
falling after, while training loss keeps dropping — the model overfits 28k
regions quickly.

## Motifs

First-layer filters (64 filters, width 11) were converted to PWMs from the
1,000 windows that activate each one most strongly, then matched against JASPAR
2024 CORE vertebrates with TOMTOM. The null is the same filters with their
position columns shuffled.

**3 of 64 filters match a JASPAR motif at q ≤ 0.05. So do 3 of 64 shuffled
filters.** The match rate is at chance, so this is not motif recovery.

`figures/filter_motifs.png` shows the three. The one worth looking at is
filter32, consensus `CAGTAAACAGT`, which matches a forkhead motif (FOXD1,
q = 0.03); reverse-complemented it reads `ACTGTTTACTG`, and `TGTTTAC` is the
FOXA1 core. That one is real, and the baseline agrees with it: `GTAAAC` is the
second strongest 6-mer in the logistic model (`results/kmer_top.tsv`), and
`GAGTCA` / `GACTCA` — the AP-1 site — are third and fourth. The other two
filter matches are weak and I would not defend them.

So the lineage-factor signal is in the data and the simple model finds it. The
CNN just does not concentrate it into interpretable filters at this scale.

## What I did not get to

- Per-region attributions (gradient × input, DeepLIFT) and example loci.
- The AR motif specifically. It is not in the top 6-mers and no filter matches
  it; whether that is biology (tissue AR binding is largely in a smaller set of
  regions) or a limit of this setup, I do not know.
- Any model large enough to need a GPU. Everything here runs on 4 CPU cores:
  data prep in under a minute, the baseline in minutes, each CNN in about an
  hour.

## Running it

```
conda env create -f environment.yml
conda activate enhancer-cnn

# hg38 and the GENCODE v27 refFlat go in resources/
snakemake -s workflow/Snakefile -c4

export PYTHONPATH=src
python src/kmer_baseline.py --test-donor d37
python src/gc_check.py
python src/train.py --epochs 30 --tag seq --test-donor d37
python src/train.py --epochs 30 --tag seq_signal --signal --test-donor d37
python src/evaluate.py --checkpoint results/cnn_seq.pt
python src/jaspar_to_meme.py
python src/motifs.py --checkpoint results/cnn_seq.pt
tomtom -no-ssc -oc results/tomtom -dist pearson -thresh 0.05 \
    results/filters.meme results/jaspar.meme
tomtom -no-ssc -oc results/tomtom_null -dist pearson -thresh 0.05 \
    results/filters_shuffled.meme results/jaspar.meme
python src/figures.py --what curves
python src/figures.py --what motifs
```
