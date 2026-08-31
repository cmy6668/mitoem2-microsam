from pathlib import Path
import argparse
import numpy as np
import SimpleITK as sitk
from scipy.optimize import linear_sum_assignment

def read_nii(path):
    return sitk.GetArrayFromImage(sitk.ReadImage(str(path)))

def accuracy50_3d(gt, pred, threshold=0.5):
    gt_ids = np.array([x for x in np.unique(gt) if x != 0], dtype=np.uint64)
    pred_ids = np.array([x for x in np.unique(pred) if x != 0], dtype=np.uint64)

    gt_flat = gt.ravel().astype(np.int64, copy=False)
    pred_flat = pred.ravel().astype(np.int64, copy=False)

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

def semantic_accuracy(gt, pred):
    gt_fg = gt != 0
    pred_fg = pred != 0
    tp = int(np.logical_and(gt_fg, pred_fg).sum())
    fp = int(np.logical_and(~gt_fg, pred_fg).sum())
    fn = int(np.logical_and(gt_fg, ~pred_fg).sum())
    acc = tp / (tp + fp + fn) if (tp + fp + fn) else 1.0
    return tp, fp, fn, acc

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True)
    args = ap.parse_args()

    gt = read_nii(args.gt).astype(np.uint64)
    pred = read_nii(args.pred).astype(np.uint64)

    print("gt shape:", gt.shape, "instances:", len(np.unique(gt)) - int(0 in np.unique(gt)))
    print("pred shape:", pred.shape, "instances:", len(np.unique(pred)) - int(0 in np.unique(pred)))

    stp, sfp, sfn, sacc = semantic_accuracy(gt, pred)
    print(f"Semantic Accuracy: {sacc:.4f} tp={stp} fp={sfp} fn={sfn}")

    tp, fp, fn, acc = accuracy50_3d(gt, pred)
    print(f"Instance Accuracy@50: {acc:.4f} tp={tp} fp={fp} fn={fn}")

if __name__ == "__main__":
    main()
