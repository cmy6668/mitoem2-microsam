from pathlib import Path
import argparse
import numpy as np
import tifffile
import z5py
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm

class UnionFind:
    def __init__(self):
        self.parent = {}

    def add(self, x):
        self.parent.setdefault(x, x)

    def find(self, x):
        p = self.parent.setdefault(x, x)
        if p != x:
            self.parent[x] = self.find(p)
        return self.parent[x]

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra

def load_and_offset(pred_dir, depth):
    stack = []
    offset = 0

    for z in tqdm(range(depth), desc="load predictions"):
        arr = tifffile.imread(Path(pred_dir) / f"pred_z{z:04d}.tif").astype(np.uint64, copy=False)
        ids = np.unique(arr)
        ids = ids[ids != 0]

        if len(ids):
            lut = np.zeros(int(ids.max()) + 1, dtype=np.uint64)
            new_ids = np.arange(1, len(ids) + 1, dtype=np.uint64) + offset
            lut[ids] = new_ids
            arr = lut[arr]
            offset += len(ids)

        stack.append(arr)

    return np.stack(stack, axis=0)

def merge_stack(stack, iou_thr=0.10, overlap_thr=0.35):
    uf = UnionFind()
    ids = np.unique(stack)
    ids = ids[ids != 0]

    for x in ids:
        uf.add(int(x))

    for z in tqdm(range(stack.shape[0] - 1), desc="merge adjacent slices"):
        a = stack[z]
        b = stack[z + 1]

        mask = (a != 0) & (b != 0)
        if not mask.any():
            continue

        pairs, inter = np.unique(
            np.stack([a[mask], b[mask]], axis=1),
            axis=0,
            return_counts=True,
        )

        a_sizes = np.bincount(a.ravel().astype(np.int64))
        b_sizes = np.bincount(b.ravel().astype(np.int64))

        for (ida, idb), n in zip(pairs, inter):
            ida = int(ida)
            idb = int(idb)
            n = int(n)

            union = a_sizes[ida] + b_sizes[idb] - n
            iou = n / union if union else 0.0
            overlap = n / min(a_sizes[ida], b_sizes[idb])

            if iou >= iou_thr or overlap >= overlap_thr:
                uf.union(ida, idb)

    ids = np.unique(stack)
    ids = ids[ids != 0]

    root_to_new = {}
    lut = np.zeros(int(ids.max()) + 1, dtype=np.uint32)
    next_id = 1

    for old_id in tqdm(ids, desc="build relabel lut"):
        old_id = int(old_id)
        root = uf.find(old_id)
        if root not in root_to_new:
            root_to_new[root] = next_id
            next_id += 1
        lut[old_id] = root_to_new[root]

    return lut[stack]

def accuracy50_3d(gt, pred, threshold=0.5):
    gt_ids = np.array([x for x in np.unique(gt) if x != 0], dtype=np.uint64)
    pred_ids = np.array([x for x in np.unique(pred) if x != 0], dtype=np.uint64)

    print("gt instances:", len(gt_ids))
    print("pred instances:", len(pred_ids))

    if len(gt_ids) == 0:
        tp = 0
        fp = len(pred_ids)
        fn = 0
        acc = 1.0 if fp == 0 else 0.0
        return tp, fp, fn, acc

    if len(pred_ids) == 0:
        return 0, 0, len(gt_ids), 0.0

    gt_flat = gt.ravel().astype(np.int64, copy=False)
    pred_flat = pred.ravel().astype(np.int64, copy=False)

    gt_sizes = np.bincount(gt_flat)
    pred_sizes = np.bincount(pred_flat)

    mask = (gt_flat != 0) & (pred_flat != 0)
    pair_array = np.stack([gt_flat[mask], pred_flat[mask]], axis=1)

    if len(pair_array) == 0:
        return 0, len(pred_ids), len(gt_ids), 0.0

    pairs, inter = np.unique(pair_array, axis=0, return_counts=True)

    gt_index = {int(v): i for i, v in enumerate(gt_ids)}
    pred_index = {int(v): i for i, v in enumerate(pred_ids)}
    iou = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.float32)

    for (g, p), n in tqdm(zip(pairs, inter), total=len(inter), desc="compute 3d iou"):
        g = int(g)
        p = int(p)
        n = int(n)

        union = gt_sizes[g] + pred_sizes[p] - n
        if union > 0:
            iou[gt_index[g], pred_index[p]] = n / union

    rows, cols = linear_sum_assignment(-iou)
    matched = iou[rows, cols] >= threshold

    tp = int(matched.sum())
    fp = int(len(pred_ids) - tp)
    fn = int(len(gt_ids) - tp)
    acc = tp / (tp + fp + fn) if (tp + fp + fn) else 1.0
    return tp, fp, fn, acc

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n5", default="/root/autodl-tmp/data/mitoem2/n5_data/jurkat/me2-jurkat_test01.n5")
    parser.add_argument("--pred-dir", default="outputs/jurkat_test01_2d_ais")
    parser.add_argument("--out", default="outputs/jurkat_test01_ais_merged.tif")
    parser.add_argument("--iou-thr", type=float, default=0.10)
    parser.add_argument("--overlap-thr", type=float, default=0.35)
    args = parser.parse_args()

    f = z5py.File(args.n5, "r")
    gt = f["labels"][:].astype(np.uint64, copy=False)

    stack = load_and_offset(args.pred_dir, gt.shape[0])
    pred = merge_stack(stack, iou_thr=args.iou_thr, overlap_thr=args.overlap_thr)

    tifffile.imwrite(args.out, pred)
    tp, fp, fn, acc = accuracy50_3d(gt, pred)

    print(f"\n3D Accuracy@50 merged: {acc:.4f} tp={tp} fp={fp} fn={fn}")
    print("saved:", args.out)

if __name__ == "__main__":
    main()
