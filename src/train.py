"""Train the CNN on chromosome-held-out splits. Test chromosomes are scored once,
from the checkpoint picked on validation AP."""

import argparse
import json

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

import data
from model import EnhancerCNN, revcomp


def tensors(d, mask, use_signal):
    x = torch.from_numpy(d["x"][mask]).float()
    y = torch.from_numpy(d["y"][mask]).float()
    if use_signal:
        s = np.log1p(d["signal"][mask])[:, None]
        e = torch.from_numpy(s).float()
    else:
        e = torch.zeros(len(y), 0)
    return TensorDataset(x, e, y)


@torch.no_grad()
def predict(net, loader, dev):
    net.eval()
    ps, ys = [], []
    for x, e, y in loader:
        x, e = x.to(dev), e.to(dev)
        # average the logit over both strands
        logit = 0.5 * (net(x, e) + net(revcomp(x), e))
        ps.append(torch.sigmoid(logit).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ps), np.concatenate(ys)


def scores(y, p):
    return {
        "n": int(len(y)),
        "pos_rate": float(y.mean()),
        "auroc": float(roc_auc_score(y, p)),
        "ap": float(average_precision_score(y, p)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor", default="d54")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--signal", action="store_true", help="append log ATAC signalValue")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="seq")
    ap.add_argument("--test-donor", default=None, help="second donor to score once")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)

    cfg = data.load_config()
    d = data.load_donor(a.donor, cfg)
    tr = data.split_mask(d["chrom"], cfg, "train")
    va = data.split_mask(d["chrom"], cfg, "val")
    te = data.split_mask(d["chrom"], cfg, "test")

    dl_tr = DataLoader(tensors(d, tr, a.signal), batch_size=a.batch, shuffle=True)
    dl_va = DataLoader(tensors(d, va, a.signal), batch_size=512)
    dl_te = DataLoader(tensors(d, te, a.signal), batch_size=512)

    net = EnhancerCNN(extra_features=1 if a.signal else 0).to(dev)
    pos_weight = torch.tensor([(1 - d["y"][tr].mean()) / d["y"][tr].mean()], device=dev)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)

    best, best_state, curve = -1.0, None, []
    for ep in range(1, a.epochs + 1):
        net.train()
        tot = 0.0
        for x, e, y in dl_tr:
            x, e, y = x.to(dev), e.to(dev), y.to(dev)
            if torch.rand(1).item() < 0.5:
                x = revcomp(x)
            opt.zero_grad()
            loss = loss_fn(net(x, e), y)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
        pv, yv = predict(net, dl_va, dev)
        s = scores(yv, pv)
        curve.append({"epoch": ep, "train_loss": tot / tr.sum(), **s})
        print(f"epoch {ep:2d} loss {tot/tr.sum():.4f} val auroc {s['auroc']:.4f} ap {s['ap']:.4f}")
        if s["ap"] > best:
            best = s["ap"]
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}

    net.load_state_dict(best_state)
    out = {"tag": a.tag, "donor": a.donor, "signal": a.signal, "epochs": a.epochs,
           "params": sum(p.numel() for p in net.parameters()), "curve": curve}
    out["val"] = scores(*reversed(predict(net, dl_va, dev)))
    out["test"] = scores(*reversed(predict(net, dl_te, dev)))

    if a.test_donor:
        d2 = data.load_donor(a.test_donor, cfg)
        dl2 = DataLoader(tensors(d2, np.ones(len(d2["y"]), bool), a.signal), batch_size=512)
        out["other_donor"] = {a.test_donor: scores(*reversed(predict(net, dl2, dev)))}

    torch.save(net.state_dict(), f"results/cnn_{a.tag}.pt")
    with open(f"results/cnn_{a.tag}.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps({k: out[k] for k in out if k != "curve"}, indent=2))


if __name__ == "__main__":
    main()
