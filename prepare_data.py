"""Download MS-COCO 2014 and build the Karpathy-based splits used by every experiment.

Usage:
    python prepare_data.py                                   # -> data/coco_raw (images), data/coco_splits (jsonl)
    python prepare_data.py --coco_root /path/to/coco --out /path/to/splits --skip_download

Writes train (40K), val (1K), test (Karpathy 5K), distractors (60K), control (1K) and val_extra
(the other 4K Karpathy-val images + unused train-pool images) as JSONL. Seed 0 reproduces the paper splits.
"""
import argparse
import json
import os
import shutil
import subprocess
import urllib.request
import zipfile
from collections import defaultdict

import numpy as np

COCO_URLS = {
    "train2014": "http://images.cocodataset.org/zips/train2014.zip",
    "val2014": "http://images.cocodataset.org/zips/val2014.zip",
    "annotations": "http://images.cocodataset.org/annotations/annotations_trainval2014.zip",
}
N_TRAIN, N_VAL, N_DISTRACT, N_CONTROL = 40_000, 1_000, 60_000, 1_000
HERE = os.path.dirname(os.path.abspath(__file__))


def download(url, dst):
    if os.path.exists(dst):
        print(f"[skip] {dst} exists")
        return
    tmp = dst + ".part"
    print(f"[download] {url}")
    if shutil.which("wget"):
        subprocess.run(["wget", "-c", "-O", tmp, url], check=True)
    elif shutil.which("curl"):
        subprocess.run(["curl", "-L", "-C", "-", "-o", tmp, url], check=True)
    else:
        urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, dst)


def download_coco(root):
    os.makedirs(root, exist_ok=True)
    for name, url in COCO_URLS.items():
        zp = os.path.join(root, os.path.basename(url))
        download(url, zp)
        marker = "annotations/instances_train2014.json" if name == "annotations" else name
        if not os.path.exists(os.path.join(root, marker)):
            print(f"[extract] {zp}")
            with zipfile.ZipFile(zp) as zf:
                zf.extractall(root)


def load_categories(root):
    cats = defaultdict(set)
    for split in ["train2014", "val2014"]:
        with open(os.path.join(root, "annotations", f"instances_{split}.json")) as f:
            for ann in json.load(f)["annotations"]:
                cats[ann["image_id"]].add(int(ann["category_id"]))
    return cats


def load_karpathy():
    from datasets import concatenate_datasets, load_dataset

    ds = load_dataset("yerevann/coco-karpathy")
    rows = concatenate_datasets([ds[k] for k in ds.keys()])
    return [{"filepath": r["filepath"], "filename": r["filename"], "cocoid": int(r["cocoid"]),
             "split": r["split"], "sentences": r["sentences"]} for r in rows]


def to_record(r, root, cats):
    caps = [(s["raw"] if isinstance(s, dict) else s).strip() for s in r["sentences"]][:5]
    assert len(caps) == 5, f"image {r['cocoid']} has <5 captions"
    return {"image_id": r["cocoid"], "image_path": os.path.join(root, r["filepath"], r["filename"]),
            "captions": caps, "category_ids": sorted(cats.get(r["cocoid"], set()))}


def write_jsonl(path, recs):
    with open(path, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco_root", default=os.path.join(HERE, "data", "coco_raw"),
                    help="holds (or receives) train2014/ val2014/ annotations/")
    ap.add_argument("--out", default=os.path.join(HERE, "data", "coco_splits"))
    ap.add_argument("--skip_download", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    root = os.path.abspath(args.coco_root)
    os.makedirs(args.out, exist_ok=True)
    if not args.skip_download:
        download_coco(root)

    cats = load_categories(root)
    rows = load_karpathy()
    by_split = defaultdict(list)
    for r in rows:
        by_split[r["split"]].append(r)

    pool = sorted(by_split["train"] + by_split["restval"], key=lambda r: r["cocoid"])
    perm = np.random.default_rng(args.seed).permutation(len(pool))
    need = N_TRAIN + N_DISTRACT + N_CONTROL
    train = [pool[i] for i in perm[:N_TRAIN]]
    distractors = [pool[i] for i in perm[N_TRAIN:N_TRAIN + N_DISTRACT]]
    control = [pool[i] for i in perm[N_TRAIN + N_DISTRACT:need]]
    val = by_split["val"][:N_VAL]
    test = by_split["test"]
    assert len(test) == 5000, len(test)

    splits = {"train": train, "val": val, "test": test, "distractors": distractors, "control": control}
    splits = {k: [to_record(r, root, cats) for r in v] for k, v in splits.items()}
    ids = {k: {r["image_id"] for r in v} for k, v in splits.items()}
    names = list(ids)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not (ids[a] & ids[b]), f"splits {a} and {b} overlap"
    for k, v in splits.items():
        missing = [r["image_path"] for r in v if not os.path.exists(r["image_path"])]
        assert not missing, f"{len(missing)} missing images in {k}, e.g. {missing[:3]}"
        write_jsonl(os.path.join(args.out, f"{k}.jsonl"), v)
        print(f"{k:12s} {len(v):6d} images")

    # val_extra: the other Karpathy-val images (validation gallery) + unused pool images
    used_pool = ids["train"] | ids["distractors"] | ids["control"]
    extra = []
    for r in sorted(rows, key=lambda r: r["cocoid"]):
        cid = r["cocoid"]
        if r["split"] == "val" and cid not in ids["val"]:
            src = "karpathy_val"
        elif r["split"] in ("train", "restval") and cid not in used_pool:
            src = "pool"
        else:
            continue
        extra.append({"image_id": cid, "image_path": os.path.join(root, r["filepath"], r["filename"]), "source": src})
    assert sum(r["source"] == "karpathy_val" for r in extra) == 5000 - N_VAL
    write_jsonl(os.path.join(args.out, "val_extra.jsonl"), extra)
    print(f"{'val_extra':12s} {len(extra):6d} images")


if __name__ == "__main__":
    main()
