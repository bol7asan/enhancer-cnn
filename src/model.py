import torch
import torch.nn as nn


class EnhancerCNN(nn.Module):
    """600 bp one-hot in, one logit out.

    First-layer filters are width 11 so a single filter can hold a full motif;
    those filters are what motifs.py converts to PWMs.
    """

    def __init__(self, filters=(64, 128, 128), widths=(11, 7, 5), pools=(4, 4, 4),
                 dense=64, dropout=0.3, extra_features=0):
        super().__init__()
        blocks, in_ch = [], 4
        for f, w, p in zip(filters, widths, pools):
            blocks += [
                nn.Conv1d(in_ch, f, w, padding=w // 2),
                nn.BatchNorm1d(f),
                nn.ReLU(),
                nn.MaxPool1d(p),
            ]
            in_ch = f
        self.conv = nn.Sequential(*blocks)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(2 * in_ch + extra_features, dense),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dense, 1),
        )
        self.extra_features = extra_features

    def forward(self, x, extra=None):
        h = self.conv(x)
        h = torch.cat([h.max(dim=2).values, h.mean(dim=2)], dim=1)
        if self.extra_features:
            h = torch.cat([h, extra], dim=1)
        return self.head(self.drop(h)).squeeze(1)

    def first_layer_weights(self):
        return self.conv[0].weight.detach().cpu().numpy()


def revcomp(x):
    """Reverse-complement a one-hot batch: flip the base axis and the position axis."""
    return torch.flip(x, dims=[1, 2])
