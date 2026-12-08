"""Shared helpers: JSONL loading, image datasets, batched encoding, exact top-k search."""
import json
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def seed_all(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    # exact search / losses must not silently use TF32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ImageDataset(Dataset):
    """Returns (CLIP-preprocessed pixel tensor, index). No augmentation."""

    def __init__(self, paths, image_processor):
        self.paths = paths
        self.proc = image_processor

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        px = self.proc(images=img, return_tensors="pt")["pixel_values"][0]
        return px, i


def tokenize(tokenizer, captions, device):
    tok = tokenizer(list(captions), padding=True, truncation=True, max_length=77, return_tensors="pt")
    return tok["input_ids"].to(device, non_blocking=True), tok["attention_mask"].to(device, non_blocking=True)


@torch.no_grad()
def encode_image_paths(model, paths, device, teacher=False, bs=256, workers=8):
    model.eval()
    dl = DataLoader(ImageDataset(paths, model.processor.image_processor), batch_size=bs,
                    shuffle=False, num_workers=workers, pin_memory=True)
    out = np.empty((len(paths), 512), dtype=np.float32)
    for px, idx in dl:
        e = model.encode_images(px.to(device, non_blocking=True), teacher=teacher)
        out[idx.numpy()] = e.cpu().numpy()
    return out


@torch.no_grad()
def encode_captions(model, captions, device, teacher=False, bs=1024):
    model.eval()
    tok = model.processor.tokenizer
    out = np.empty((len(captions), 512), dtype=np.float32)
    for i in range(0, len(captions), bs):
        ids, mask = tokenize(tok, captions[i:i + bs], device)
        out[i:i + bs] = model.encode_texts(ids, mask, teacher=teacher).cpu().numpy()
    return out


@torch.no_grad()
def topk_ip(Q, X, k, device, chunk=1024, exclude_self=False):
    """Exact inner-product top-k of rows of Q against rows of X. Returns int64 indices (nq, k)."""
    Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)).to(device)
    out = np.empty((Q.shape[0], k), dtype=np.int64)
    for i in range(0, Q.shape[0], chunk):
        q = torch.from_numpy(np.ascontiguousarray(Q[i:i + chunk], dtype=np.float32)).to(device)
        s = q @ Xt.t()
        if exclude_self:
            r = torch.arange(q.shape[0], device=device)
            s[r, r + i] = -float("inf")
        out[i:i + chunk] = s.topk(k, dim=1).indices.cpu().numpy()
    del Xt
    return out


def t2i_hits(topk, gt_img, ks=(1, 5, 10)):
    """topk: (n_caps, K) image indices; gt_img: (n_caps,). Returns {k: bool array}."""
    eq = topk == gt_img[:, None]
    return {k: eq[:, :k].any(1) for k in ks}


def i2t_hits(topk, n_caps_per_img=5, ks=(1, 5, 10)):
    """topk: (n_imgs, K) caption indices into an index whose first 5*n_imgs rows are image i's captions."""
    n = topk.shape[0]
    eq = (topk // n_caps_per_img == np.arange(n)[:, None]) & (topk < n * n_caps_per_img)
    return {k: eq[:, :k].any(1) for k in ks}
