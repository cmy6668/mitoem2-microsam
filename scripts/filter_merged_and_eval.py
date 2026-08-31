from pathlib import Path
import argparse
import numpy as np
import tifffile
import z5py
from scipy.optimize import linear_sum_assignment

def filter_small(pred, min_size):
    ids, counts = np.unique(pred, return_counts=True)
    keep = ids[(ids != 0) & (counts >= min_size)]
    lut = np.zeros(int(pred.max()) + 1, dtype=np.uint32)
    lut[keep] = np.arange(1, len(keep) + 1, dtype=np.uint32)
    return lut[pred]

def accuracy50_3d(gt, pred, threshold=0.5):
    gt_ids = np.array([x for x in np.unique(gt) if x != 0], dtype=np.uint64)
    pred_ids = np.array([x for x in np.unique(pred) if x != 0], dtype=np.uint64)

    gt_flat = gt.ravel().astype(np.int64, copy=False)
    pred_flat = pred.ravel().astype(np.int64, copy=False)

    if len(pred_ids) == 0:
        return 0, 0, len(gt_ids), 0.0

    gt_sizes = np.bincount(gt_flat)
    pred_sizes = np.bincount(pred_flat)

    mask = (gt_flat != 0) & (pred_flat != 0)
    if not mask.any():
        return 0, len(pred_ids), len(gt_ids), 0.0

    pairs, inter = np.unique(np.stack([gt_flat[mask], pred_flat[mask]], axis=1), axis=0, return_counts=True)
    gt_index = {int(v): i for i, v in enumerate(gt_ids)}
    pred_index = {int(v): i for i, v in enumerate(pred_ids)}
    iou = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.float32)

    for (g, p), n in zip(pairs, inter):
        g = int(g)
        p = int(p)
        union = gt_sizes[g] + pred_sizes[p] - int(n)
        if union > 0:
            iou[gt_index[g], pred_index[p]] = int(n) / union

    rows, cols = linear_sum_assignment(-iou)
    tp = int((iou[rows, cols] >= threshold).sum())
    fp = int(len(pred_ids) - tp)
    fn = int(len(gt_ids) - tp)
    acc = tp / (tp + fp + fn) if tp + fp + fn else 1.0
    return tp, fp, fn, acc

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n5", default="/root/autodl-tmp/data/mitoem2/n5_data/jurkat/me2-jurkat_test01.n5")
    ap.add_argument("--pred", default="outputs/jurkat_test01_ais_merged.tif")
    ap.add_argument("--sizes", default="0,100,250,500,1000,2000,5000,10000")
    args = ap.parse_args()

    gt = z5py.File(args.n5, "r")["labels"][:].astype(np.uint64)
    pred0 = tifffile.imread(args.pred).astype(np.uint32)

    for s in [int(x) for x in args.sizes.split(",")]:
        pred = pred0 if s == 0 else filter_small(pred0, s)
        tp, fp, fn, acc = accuracy50_3d(gt, pred)
        n_pred = len(np.unique(pred)) - int(0 in np.unique(pred))
        print(f"min_size={s:5d} pred={n_pred:4d} acc50={acc:.4f} tp={tp:3d} fp={fp:4d} fn={fn:3d}")

if __name__ == "__main__":
    main()
