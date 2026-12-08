"""Encode everything Experiment 2 needs, once per model (no training). Writes cache/<model>.npz (float16):

  test_img  (5K)    test_txt (25K, 5 per image, image-major)   dis_img (60K)   -> 65K test index
  val_img   (1K)    val_txt  (5K)                              valx_img (16.3K) -> 17.3K validation index
  bank_txt  (200K)  all captions of the 40K training images: the reference "query bank" for hubness
                    statistics. No bank caption describes an image of either index.

  bank_img  (40K)   the training images paired with bank_txt (caption i -> image i // 5); only with --bank_img,
                    written to cache/<model>_bankimg.npy (used by the validation ablations)

    ../.venv/bin/python encode.py                                   # all models in config.MODELS (skips cached ones)
    ../.venv/bin/python encode.py --bank_img --models nce_s0 nce_s1 nce_s2
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import config as C
from common import encode_captions, encode_image_paths, get_device, load_jsonl, seed_all  # Experiment 1
from model import CLIPLoRA                                                             # Experiment 1


def load_splits():
    J = lambda n: load_jsonl(os.path.join(C.DATA, f"{n}.jsonl"))
    s = {n: J(n) for n in ("test", "distractors", "val", "val_extra", "train")}
    assert len(s["test"]) == 5000 and len(s["distractors"]) == 60000 and len(s["val"]) == 1000
    ids = {n: {r["image_id"] for r in v} for n, v in s.items()}
    names = list(ids)
    for i, a in enumerate(names):  # all splits are image-disjoint
        for b in names[i + 1:]:
            assert not (ids[a] & ids[b]), f"{a} overlaps {b}"
    return s


def write_meta(s):
    """Category ids (for the useful/harmful-hub diagnosis on test only) and image ids."""
    path = os.path.join(C.CACHE, "meta.json")
    if os.path.exists(path):
        return
    meta = {"test_image_id": [r["image_id"] for r in s["test"]],
            "dis_image_id": [r["image_id"] for r in s["distractors"]],
            "test_cats": [r["category_ids"] for r in s["test"]],
            "dis_cats": [r["category_ids"] for r in s["distractors"]]}
    json.dump(meta, open(path, "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=C.MODELS)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--bank_img", action="store_true", help="only encode the 40K training images")
    a = ap.parse_args()
    os.makedirs(C.CACHE, exist_ok=True)
    seed_all(0)
    dev = get_device()
    s = load_splits()
    write_meta(s)
    caps = lambda recs: [c for r in recs for c in r["captions"]]
    for m in a.models:
        if a.bank_img:
            out = os.path.join(C.CACHE, f"{m}_bankimg.npy")
            if not os.path.exists(out):
                model = CLIPLoRA().to(dev).eval()
                if m != "zeroshot":
                    model.load_lora(os.path.join(C.EXP1_RUNS, m, "lora_best.pt"))
                np.save(out, encode_image_paths(model, [r["image_path"] for r in s["train"]], dev,
                                                workers=a.workers).astype(np.float16))
                del model
            continue
        out = os.path.join(C.CACHE, f"{m}.npz")
        if os.path.exists(out):
            continue
        t0 = time.time()
        model = CLIPLoRA().to(dev).eval()
        if m != "zeroshot":
            model.load_lora(os.path.join(C.EXP1_RUNS, m, "lora_best.pt"))
        img = lambda recs: encode_image_paths(model, [r["image_path"] for r in recs], dev, workers=a.workers)
        txt = lambda c: encode_captions(model, c, dev)
        E = {"test_img": img(s["test"]), "test_txt": txt(caps(s["test"])), "dis_img": img(s["distractors"]),
             "val_img": img(s["val"]), "val_txt": txt(caps(s["val"])), "valx_img": img(s["val_extra"]),
             "bank_txt": txt(caps(s["train"]))}
        for k, v in E.items():
            assert np.isfinite(v).all() and np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-3), k
        np.savez(out, **{k: v.astype(np.float16) for k, v in E.items()})
        del model
        torch.cuda.empty_cache()
        print(f"[encode] {m}: " + ", ".join(f"{k} {v.shape[0]}" for k, v in E.items()) + f"  ({time.time() - t0:.0f}s)",
              flush=True)


if __name__ == "__main__":
    main()
