"""Phase 6 — fine-tune a pretrained model on Vilnius districts.

    python src/p6_train.py --arch resnet18   # the CNN
    python src/p6_train.py --arch swin_t     # the transformer (Swin-Tiny)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from PIL import Image  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

BATCH = 32
STAGE1_EPOCHS = 2
STAGE2_EPOCHS = 13
PATIENCE = 4
EPOCH_BUDGET_S = 8 * 60
# Stage-2 learning rate / weight decay. Transformers like a smaller lr and more decay.
LR_FULL = {"resnet18": 1e-4, "swin_t": 5e-5}
WEIGHT_DECAY = {"resnet18": 1e-4, "swin_t": 0.05}


class ManifestDS(Dataset):
    def __init__(self, man, split, classes, tf):
        self.rows = man[man.split == split].reset_index(drop=True)
        self.classes = classes
        self.tf = tf

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows.iloc[i]
        img = Image.open(C.ROOT / r["path"]).convert("RGB")
        return self.tf(img), self.classes.index(r["district"])


def loaders(man, classes, img_size):
    tr = ManifestDS(man, "train", classes, C.train_transforms(img_size))
    va = ManifestDS(man, "val", classes, C.eval_transforms(img_size))
    # Each worker is a separate Python process with its own copy of PyTorch: keep the
    # count low or a 16 GB laptop runs out of memory.
    return (DataLoader(tr, BATCH, shuffle=True, num_workers=4, persistent_workers=True, pin_memory=True),
            DataLoader(va, BATCH, shuffle=False, num_workers=2, persistent_workers=True, pin_memory=True))


def class_weights(man, classes, device):
    counts = man[man.split == "train"]["district"].value_counts()
    w = np.array([1.0 / max(counts.get(c, 1), 1) for c in classes])
    w = w / w.mean()
    if w.max() / w.min() <= 1.5:  # only use weights if imbalance > 1.5x
        return None
    return torch.tensor(w, dtype=torch.float32, device=device)


def autocast(device):
    """bfloat16 mixed precision on an NVIDIA GPU: ~2x faster, same accuracy."""
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda")


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = top3 = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with autocast(device):
            out = model(x)
        total += y.size(0)
        correct += (out.argmax(1) == y).sum().item()
        k = min(3, out.size(1))
        t3 = out.topk(k, 1).indices
        top3 += (t3 == y.unsqueeze(1)).any(1).sum().item()
    return correct / total, top3 / total


def run_epoch(model, loader, device, opt, crit):
    model.train()
    tot = loss_sum = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        with autocast(device):
            loss = crit(model(x), y)
        loss.backward()
        opt.step()
        loss_sum += loss.item() * y.size(0); tot += y.size(0)
    return loss_sum / tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="resnet18", choices=C.ARCHS)
    arch = ap.parse_args().arch
    C.set_seed()
    device = C.get_device()
    classes = C.get_classes()
    K = len(classes)
    man = pd.read_csv(C.MANIFEST_PATH, dtype={"id": str})
    img_size = C.IMG_SIZE

    tr_loader, va_loader = loaders(man, classes, img_size)
    model = C.build_model(K, arch, pretrained=True).to(device)
    n_params = C.count_params(model)
    print(f"[p6] {arch}, K={K}, params={n_params:,}, train={len(tr_loader.dataset)}")

    cw = class_weights(man, classes, device)
    crit = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.1)
    history = {"val_top1": [], "val_top3": [], "train_loss": []}

    # Stage 1: freeze backbone, train head only
    for p in model.parameters():
        p.requires_grad = False
    head = C.head_of(model)
    for p in head.parameters():
        p.requires_grad = True
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3)
    for ep in range(STAGE1_EPOCHS):
        t = time.time()
        loss = run_epoch(model, tr_loader, device, opt, crit)
        v1, v3 = evaluate(model, va_loader, device)
        history["train_loss"].append(loss); history["val_top1"].append(v1); history["val_top3"].append(v3)
        print(f"[p6] stage1 ep{ep+1}/{STAGE1_EPOCHS} loss={loss:.3f} val_top1={v1:.3f} "
              f"val_top3={v3:.3f} ({time.time()-t:.0f}s)")

    # If a frozen epoch already blows the budget, shrink to 192 px and reload.
    if (time.time() - t) > EPOCH_BUDGET_S and img_size == 224:
        img_size = 192
        print(f"[p6] epoch over budget -> switching to {img_size}px")
        tr_loader, va_loader = loaders(man, classes, img_size)

    # Stage 2: unfreeze all, cosine decay, early stopping on val top1
    for p in model.parameters():
        p.requires_grad = True
    opt = torch.optim.AdamW(model.parameters(), lr=LR_FULL[arch], weight_decay=WEIGHT_DECAY[arch])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STAGE2_EPOCHS)
    out = C.model_path(arch)
    best_v1, bad = -1, 0
    for ep in range(STAGE2_EPOCHS):
        t = time.time()
        loss = run_epoch(model, tr_loader, device, opt, crit)
        sched.step()
        v1, v3 = evaluate(model, va_loader, device)
        history["train_loss"].append(loss); history["val_top1"].append(v1); history["val_top3"].append(v3)
        dt = time.time() - t
        print(f"[p6] stage2 ep{ep+1}/{STAGE2_EPOCHS} loss={loss:.3f} val_top1={v1:.3f} "
              f"val_top3={v3:.3f} ({dt:.0f}s)")
        if v1 > best_v1:  # save the best model right away, so a crash never loses it
            best_v1, bad = v1, 0
            torch.save({
                "state_dict": {k: v.half() for k, v in model.state_dict().items()},  # fp16: half the size
                "classes": classes,
                "mean": C.IMAGENET_MEAN, "std": C.IMAGENET_STD,
                "img_size": img_size, "arch": arch,
            }, out)
            print(f"[p6] saved best so far -> {out.name} ({out.stat().st_size/1e6:.0f} MB)")
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f"[p6] early stopping at stage2 ep{ep+1} (best val_top1={best_v1:.3f})")
                break

    m = json.loads(C.METRICS_PATH.read_text(encoding="utf-8")) if C.METRICS_PATH.exists() else {}
    m.setdefault(C.METRIC_KEY[arch], {})["train"] = {
        "arch": f"{arch}_pretrained", "n_train": len(tr_loader.dataset), "n_params": n_params, "img_size": img_size,
        "batch": BATCH, "stage1_epochs": STAGE1_EPOCHS, "stage2_epochs_max": STAGE2_EPOCHS,
        "lr_head": 1e-3, "lr_full": LR_FULL[arch], "weight_decay": WEIGHT_DECAY[arch],
        "label_smoothing": 0.1, "scheduler": "cosine", "patience": PATIENCE,
        "best_val_top1": best_v1, "class_weights_used": cw is not None,
    }
    C.METRICS_PATH.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")

    plot_curves(history, arch)


def plot_curves(history, arch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ep = range(1, len(history["train_loss"]) + 1)
    ax1.plot(ep, history["train_loss"], "k-", label="train loss")
    ax1.set_xlabel("epoch"); ax1.set_ylabel("train loss")
    ax2 = ax1.twinx()
    ax2.plot(ep, history["val_top1"], "b-o", ms=3, label="val top-1")
    ax2.plot(ep, history["val_top3"], "g-o", ms=3, label="val top-3")
    ax2.set_ylabel("val accuracy")
    ax1.axvline(STAGE1_EPOCHS + 0.5, color="gray", ls="--", lw=0.8)
    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [l.get_label() for l in lines], loc="center right")
    ax1.set_title(f"{C.ARCH_NAME[arch]} training curves (dashed = unfreeze)")
    fig.tight_layout()
    out = C.RESULTS / f"training_curves_{C.METRIC_KEY[arch]}.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"[p6] wrote {out}")


if __name__ == "__main__":
    main()
