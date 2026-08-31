from pathlib import Path
import argparse
import numpy as np
import tifffile
import z5py
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm

def relabel_stack_without_merging(pred_dir, depth):
    stack = []
    offset = 0
    for z in tqdm(range(depth), desc="load predictions"):
        pred = tifffile.imread(Path(pred_dir) / f"pred_z{z:04d}.tif").astype(np.uint64, copy=False)
        ids = np.unique(pred)
        ids = ids[ids != 0]
        if len(ids):
            # Make ids dense per slice then offset globally.
            mapping = np.zeros(int(ids.max()) + 1, dtype=np.uint64)
            mapping[ids] = np.arange(1, len(ids) + 1, dtype=np.uint64) + offset
            pred = mapping[pred]
            offset += len(ids)
        stack.append(pred.astype(np.uint64, copy=False))
    return np.stack(stack, axis=0)

def accuracy50_3d(gt, pred, threshold=0.5):
    gt_ids = np.array([x for x in np.unique(gt) if x != 0], dtype=np.uint64)
    pred_ids = np.array([x for x in np.unique(pred) if x != 0], dtype=np.uint64)
    print("gt instances:", len(gt_ids), "pred instances:", len(pred_ids))

    if len(gt_ids) == 0:
        return 0, len(pred_ids), 0, 1.0 if len(pred_ids) == 0 else 0.0
    if len(pred_ids) == 0:
        return 0, 0, len(gt_ids), 0.0

    gt_sizes = np.bincount(gt.ravel().astype(np.int64))
    pred_sizes = np.bincount(pred.ravel().astype(np.int64))

    pairs = np.stack([gt.ravel(), pred.ravel()], axis=1)
    pairs = pairs[(pairs[:, 0] != 0) & (pairs[:, 1] != 0)]
    pair_ids, inter = np.unique(pairs, axis=0, return_counts=True)

    gt_index = {int(v): i for i, v in enumerate(gt_ids)}
    pred_index = {int(v): i for i, v in enumerate(pred_ids)}
    iou = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.float32)

    for (g, p), n in tqdm(zip(pair_ids, inter), total=len(inter), desc="compute iou"):
        g = int(g); p = int(p)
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
    args = parser.parse_args()

    f = z5py.File(args.n5, "r")
    gt = f["labels"][:].astype(np.uint64, copy=False)
    pred = relabel_stack_without_merging(args.pred_dir, gt.shape[0])

    tp, fp, fn, acc = accuracy50_3d(gt, pred)
    print(f"\n3D Accuracy@50 no-merge: {acc:.4f} tp={tp} fp={fp} fn={fn}")

if __name__ == "__main__":
    main()
