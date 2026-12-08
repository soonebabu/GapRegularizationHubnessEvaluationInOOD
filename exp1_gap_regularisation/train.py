"""Experiment 1 training: LoRA CLIP ViT-B/32 on the 40K COCO train split with
L = InfoNCE + lambda_a * d*SW2^2 + lambda_g * KL-geometry.

    ../.venv/bin/python train.py --name swd1_geo1 --seed 0 --align swd --lambda_align 1 --lambda_geo 1

Checkpoint selection (same rule for every run): best epoch by validation t2i R@10, where the queries are the
5,000 captions of the 1K val images and the gallery is those 1K images + the other 4K Karpathy-val images
(5K gallery, never the test set). Epoch 0 (zero-shot) is logged as the reference.
Outputs: runs/<name>_s<seed>/{config.json, train_log.json, lora_best.pt}
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from common import ImageDataset, encode_captions, encode_image_paths, get_device, load_jsonl, seed_all, tokenize, topk_ip
from losses import random_directions, sw2_sq, total_loss
from model import CLIPLoRA

DATA = os.environ.get("COCO_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "coco_splits"))  # built by ../prepare_data.py


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--align", choices=["none", "swd", "centroid"], default="none")
    ap.add_argument("--lambda_align", type=float, default=0.0)
    ap.add_argument("--lambda_geo", type=float, default=0.0)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--n_dirs", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight_decay", type=float, default=0.05)
    ap.add_argument("--warmup_frac", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--data_dir", default=DATA)
    ap.add_argument("--runs_dir", default="runs")
    return ap.parse_args()


def cosine_with_warmup(total, warm):
    def f(step):
        if step < warm:
            return (step + 1) / warm
        p = (step - warm) / max(1, total - warm)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))
    return f


def val_gallery(data_dir):
    val = load_jsonl(os.path.join(data_dir, "val.jsonl"))
    extra = [r for r in load_jsonl(os.path.join(data_dir, "val_extra.jsonl")) if r["source"] == "karpathy_val"]
    assert len(val) == 1000 and len(extra) == 4000
    return val, [r["image_path"] for r in val] + [r["image_path"] for r in extra]


@torch.no_grad()
def validate(model, val, gallery_paths, device, workers):
    img = encode_image_paths(model, gallery_paths, device, workers=workers)
    txt = encode_captions(model, [c for r in val for c in r["captions"]], device)
    gt = np.repeat(np.arange(len(val)), 5)
    top = topk_ip(txt, img, 10, device)
    hit = top == gt[:, None]
    I, T = torch.from_numpy(img[:1000]), torch.from_numpy(txt[::5])
    dirs = random_directions(512, 2000, "cpu", generator=torch.Generator().manual_seed(0))
    return {"val_r1": 100.0 * float(hit[:, :1].any(1).mean()), "val_r10": 100.0 * float(hit.any(1).mean()),
            "val_gap": float(np.linalg.norm(img[:1000].mean(0) - txt.mean(0))),
            "val_dsw": float(512 * sw2_sq(I, T, dirs=dirs))}


def main():
    a = parse_args()
    seed_all(a.seed)
    device = get_device()
    out = os.path.join(a.runs_dir, f"{a.name}_s{a.seed}")
    os.makedirs(out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(out, "config.json"), "w"), indent=2)

    train = load_jsonl(os.path.join(a.data_dir, "train.jsonl"))
    val, gallery = val_gallery(a.data_dir)
    model = CLIPLoRA().to(device)
    s = model.logit_scale
    assert abs(s - 100.0) < 1e-2, s
    tok = model.processor.tokenizer
    need_teacher = a.lambda_geo > 0

    ds = ImageDataset([r["image_path"] for r in train], model.processor.image_processor)
    dl = DataLoader(ds, batch_size=a.bs, shuffle=True, drop_last=True, num_workers=a.workers, pin_memory=True,
                    persistent_workers=True, generator=torch.Generator().manual_seed(a.seed))
    params = model.trainable_parameters()
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay)
    total = a.epochs * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, cosine_with_warmup(total, max(1, int(a.warmup_frac * total))))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    cap_rng = np.random.default_rng(a.seed)

    log = {"config": vars(a), "epochs": [], "done": False}
    dump = lambda: json.dump(log, open(os.path.join(out, "train_log.json"), "w"), indent=2)
    m = validate(model, val, gallery, device, a.workers)
    log["epochs"].append({"epoch": 0, **m})
    best = -1.0
    print(f"[{a.name}_s{a.seed}] epoch 0 (zero-shot) " + " ".join(f"{k}={v:.4f}" for k, v in m.items()), flush=True)
    dump()

    for ep in range(1, a.epochs + 1):
        model.train()
        choice = cap_rng.integers(0, 5, size=len(train))
        sums, nb, t0 = {}, 0, time.time()
        for px, idx in dl:
            idx = idx.numpy()
            caps = [train[i]["captions"][choice[i]] for i in idx]
            px = px.to(device, non_blocking=True)
            ids, mask = tokenize(tok, caps, device)
            I_t = T_t = None
            if need_teacher:
                I_t, T_t = model.teacher_embeddings(px, ids, mask)
            I, T = model.encode_images(px), model.encode_texts(ids, mask)
            loss, terms = total_loss(I, T, I_t, T_t, s=s, align=a.align, lambda_align=a.lambda_align,
                                     lambda_geo=a.lambda_geo, tau=a.tau, n_dirs=a.n_dirs)
            if not torch.isfinite(loss):
                log["error"] = f"non-finite loss ep {ep} batch {nb}"; dump(); raise RuntimeError(log["error"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            for k, v in terms.items():
                sums[k] = sums.get(k, 0.0) + float(v)
            nb += 1
        m = validate(model, val, gallery, device, a.workers)
        saved = m["val_r10"] > best
        if saved:
            best = m["val_r10"]
            model.save_lora(os.path.join(out, "lora_best.pt"))
            log["best_epoch"] = ep
        log["epochs"].append({"epoch": ep, **{k: v / nb for k, v in sums.items()}, **m, "saved": saved,
                              "epoch_time_s": time.time() - t0})
        log["best_val_r10"] = best
        dump()
        e = log["epochs"][-1]
        print(f"[{a.name}_s{a.seed}] ep {ep} nce={e['nce']:.4f} align={e.get('align', 0):.4f} geo={e.get('geo', 0):.4f} "
              f"bgap={e['batch_gap']:.3f} | val R@1={m['val_r1']:.2f} R@10={m['val_r10']:.2f} gap={m['val_gap']:.4f} "
              f"dSW={m['val_dsw']:.4f} {'*' if saved else ''} ({e['epoch_time_s']:.0f}s)", flush=True)
    log["done"] = True
    dump()


if __name__ == "__main__":
    main()
