"""Score a saved checkpoint on the GC-matched test subset built by gc_check.py."""

import argparse
import json

import numpy as np
import torch
from torch.utils.data import DataLoader

import data
from model import EnhancerCNN
from train import predict, scores, tensors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="results/cnn_seq.pt")
    ap.add_argument("--donor", default="d54")
    ap.add_argument("--signal", action="store_true")
    ap.add_argument("--idx", default="results/gc_matched_test_idx.npy")
    ap.add_argument("--out", default="results/eval_gc_matched.json")
    a = ap.parse_args()

    torch.set_num_threads(4)
    cfg = data.load_config()
    d = data.load_donor(a.donor, cfg)
    net = EnhancerCNN(extra_features=1 if a.signal else 0)
    net.load_state_dict(torch.load(a.checkpoint, map_location="cpu"))

    mask = np.zeros(len(d["y"]), bool)
    mask[np.load(a.idx)] = True
    dl = DataLoader(tensors(d, mask, a.signal), batch_size=512)
    s = scores(*reversed(predict(net, dl, "cpu")))
    out = {"checkpoint": a.checkpoint, "test_gc_matched": s}
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
