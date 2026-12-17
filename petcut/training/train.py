"""Train the MobileSAM multi-mask decoder, with one positive point per instance."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from petcut.model import PetModel
from petcut.data_paths import load_roots
from petcut.paths import ROOT, project_input


def loss_per_instance(logits, labels):
    valid = (labels != 255).float()
    truth = (labels == 1).float()
    bce = F.binary_cross_entropy_with_logits(logits, truth, reduction="none")
    dims = (-2, -1)
    bce = (valid * bce).sum(dims) / valid.sum(dims).clamp_min(1)
    p = logits.sigmoid() * valid
    dice = 1 - (2 * (p * truth).sum(dims) + 1) / (p.sum(dims) + truth.sum(dims) + 1)
    return bce + dice


def candidate_loss(logits, scores, labels):
    """Return one joint loss and one selected IoU per independent prompt."""
    targets = labels[:, None].expand_as(logits)
    seg = loss_per_instance(logits, targets).min(dim=1).values
    with torch.no_grad():
        pred = (logits > 0) & (targets != 255)
        truth = targets == 1
        inter = (pred & truth).sum((-2, -1))
        union = (pred | truth).sum((-2, -1))
        iou = inter.float() / union.clamp_min(1)
        selected = iou.gather(1, scores.argmax(1, keepdim=True)).squeeze(1)
    quality = F.mse_loss(scores, iou, reduction="none").mean(dim=1)
    return seg + quality, selected


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def samples(row, folder, roots, rng):
    # Training annotations refer to stored pixels, not EXIF-rotated views.
    with Image.open(Path(roots[row["source"]]) / row["image"]) as im:
        rgb = np.asarray(im.convert("RGB"))
    pts = []
    targets = []
    for p in row["masks"]:
        with Image.open(folder / p) as m:
            t = np.array(m)
        indices = np.flatnonzero(t == 1)
        y, x = divmod(int(rng.choice(indices)), t.shape[1])
        pts.append([x, y])
        targets.append(t)
    return rgb, pts, targets


def run_epoch(model, rows, folder, roots, rng, opt=None):
    training = opt is not None
    model.net.mask_decoder.train(training)
    if training:
        opt.zero_grad(set_to_none=True)
    total = total_iou = 0.0
    count = 0
    pending = 0
    for i, row in enumerate(rows, 1):
        rgb, points, targets = samples(row, folder, roots, rng)
        features = model.encode(rgb)
        # Update after at least eight instances or at the end of the epoch.
        for j in range(0, len(points), 4):
            y = torch.as_tensor(np.stack(targets[j : j + 4]), device=model.device)
            with torch.set_grad_enabled(training):
                z, scores = model.decode_candidates(features, points[j : j + 4])
                losses, selected = candidate_loss(z, scores, y)
                loss = losses.sum()
                total_iou += selected.sum().item()
                del z, scores, losses
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite loss: " + row["image"])
                if training:
                    loss.backward()
                    pending += len(y)
            count += len(y)
            total += loss.item()
        if training and (pending >= 8 or i == len(rows)):
            for p in model.net.mask_decoder.parameters():
                if p.grad is not None:
                    p.grad.div_(pending)
            opt.step()
            opt.zero_grad(set_to_none=True)
            pending = 0
        if i % 100 == 0 or i == len(rows):
            print(
                "train" if training else "val",
                i,
                "/",
                len(rows),
                count,
                "instances",
                "loss",
                round(total / count, 5),
                flush=True,
            )
    return total / count, total_iou / count


def main(args):
    if args.epochs < 1 or args.lr <= 0:
        raise ValueError("Use positive epochs and learning rate")
    device = args.device
    folder = args.data
    torch.manual_seed(42)
    rng = random.Random(42)
    roots = load_roots(folder)
    train, val = [load(folder / (s + ".json")) for s in ("train", "val")]
    if args.smoke:
        train, val = (
            [next(r for r in rows if r["source"] == src) for src in ("ox", "coco")]
            for rows in (train, val)
        )
    out = args.out or ROOT / "runs" / ("multi_smoke" if args.smoke else "multi")
    out.mkdir(exist_ok=True, parents=True)
    model = PetModel(device)
    opt = torch.optim.AdamW(model.trainable(), lr=args.lr, weight_decay=0.01)
    start = 0
    best = -1.0
    if args.resume:
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
        if not ck.get("multimask"):
            raise ValueError("Cannot resume a single-mask run")
        model.net.mask_decoder.load_state_dict(ck["decoder"])
        opt.load_state_dict(ck["optimizer"])
        rng.setstate(ck["rng"])
        best = ck["best"]
        start = ck["epoch"]
    elif any((out / name).exists() for name in ("best.pt", "last.pt")) and (not args.smoke or args.out):
        raise FileExistsError("Use --resume or a different --out directory.")
    print("Device", model.device, "output", out, flush=True)
    for epoch in range(start, 1 if args.smoke else args.epochs):
        order = train.copy()
        rng.shuffle(order)
        print("Epoch", epoch + 1, flush=True)
        tr, _ = run_epoch(model, order, folder, roots, rng, opt)
        va, miou = run_epoch(model, val, folder, roots, random.Random(701))
        record = dict(epoch=epoch + 1, train_loss=tr, val_loss=va, val_miou=miou)
        print(record, flush=True)
        state = dict(multimask=True, decoder=model.net.mask_decoder.state_dict(), **record)
        if miou > best:
            best = miou
            save(state, out / "best.pt")
        save(
            dict(**state, best=best, optimizer=opt.state_dict(), rng=rng.getstate()),
            out / "last.pt",
        )
        with (out / "log.jsonl").open("a", encoding="utf8") as f:
            print(json.dumps(record), file=f)


def save(obj, p):
    tmp = p.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=project_input, default=ROOT / "prepared")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    main(ap.parse_args())
