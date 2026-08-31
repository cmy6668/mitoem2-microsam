from pathlib import Path
import numpy as np
import tifffile
from scipy.optimize import linear_sum_assignment

ROOT = Path("outputs/jurkat_smoke")

def accuracy50(gt, pred, threshold=0.5):
    gt_ids = np.array([x for x in np.unique(gt) if x != 0], dtype=np.uint64)
    pred_ids = np.array([x for x in np.unique(pred) if x != 0], dtype=np.uint64)

    if len(gt_ids) == 0:
        return {"tp": 0, "fp": len(pred_ids), "fn": 0, "accuracy": 1.0 if len(pred_ids) == 0 else 0.0}
    if len(pred_ids) == 0:
        return {"tp": 0, "fp": 0, "fn": len(gt_ids), "accuracy": 0.0}

    gt_map = {int(v): i for i, v in enumerate(gt_ids)}
    pred_map = {int(v): i for i, v in enumerate(pred_ids)}

    gt_flat = gt.ravel()
    pred_flat = pred.ravel()
    mask = (gt_flat != 0) | (pred_flat != 0)

    inter = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.float64)
    for g, p in zip(gt_flat[mask], pred_flat[mask]):
        if g != 0 and p != 0:
            inter[gt_map[int(g)], pred_map[int(p)]] += 1

    gt_sizes = np.array([(gt == gid).sum() for gid in gt_ids], dtype=np.float64)
    pred_sizes = np.array([(pred == pid).sum() for pid in pred_ids], dtype=np.float64)
    union = gt_sizes[:, None] + pred_sizes[None, :] - inter
    iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)

    rows, cols = linear_sum_assignment(-iou)
    matches = iou[rows, cols] >= threshold
    tp = int(matches.sum())
    fp = int(len(pred_ids) - tp)
    fn = int(len(gt_ids) - tp)
    acc = tp / (tp + fp + fn) if (tp + fp + fn) else 1.0
    return {"tp": tp, "fp": fp, "fn": fn, "accuracy": acc}

total = {"tp": 0, "fp": 0, "fn": 0}
for gt_path in sorted(ROOT.glob("gt_z*.tif")):
    z = gt_path.stem.split("_z")[-1]
    pred_path = ROOT / f"pred_ais_z{z}.tif"
    gt = tifffile.imread(gt_path)
    pred = tifffile.imread(pred_path)

    res = accuracy50(gt, pred)
    for k in total:
        total[k] += res[k]
    print(f"z={z}: acc50={res['accuracy']:.4f} tp={res['tp']} fp={res['fp']} fn={res['fn']}")

den = total["tp"] + total["fp"] + total["fn"]
print(f"\npooled: acc50={total['tp'] / den if den else 1.0:.4f} tp={total['tp']} fp={total['fp']} fn={total['fn']}")
