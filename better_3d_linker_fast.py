import numpy as np
from scipy.optimize import linear_sum_assignment
from skimage.measure import regionprops


def link_instances_3d_fast(seg, min_iou=0.05, max_centroid_dist=40.0, size_ratio_min=0.3):
    seg = seg.astype(np.int64, copy=False)
    out = np.zeros_like(seg, dtype=np.uint32)

    next_id = 1
    prev_global = {}

    for z in range(seg.shape[0]):
        cur = seg[z]
        curr_props = {p.label: p for p in regionprops(cur)}
        curr_labels = list(curr_props.keys())

        if z == 0:
            for lab in curr_labels:
                out[z][cur == lab] = next_id
                prev_global[lab] = next_id
                next_id += 1
            continue

        prev = seg[z - 1]
        prev_props = {p.label: p for p in regionprops(prev)}
        prev_labels = list(prev_props.keys())

        curr_global = {}

        if len(prev_labels) == 0 or len(curr_labels) == 0:
            for lab in curr_labels:
                curr_global[lab] = next_id
                out[z][cur == lab] = next_id
                next_id += 1
            prev_global = curr_global
            continue

        max_cur = int(cur.max()) + 1

        mask = (prev > 0) & (cur > 0)
        pairs = prev[mask] * max_cur + cur[mask]
        pair_ids, counts = np.unique(pairs, return_counts=True)

        overlap = {}
        for pid, cnt in zip(pair_ids, counts):
            plab = int(pid // max_cur)
            clab = int(pid % max_cur)
            overlap[(plab, clab)] = int(cnt)

        cost = np.full((len(prev_labels), len(curr_labels)), 1e6, dtype=np.float32)

        for i, plab in enumerate(prev_labels):
            pp = prev_props[plab]
            py, px = pp.centroid
            psize = pp.area

            for j, clab in enumerate(curr_labels):
                inter = overlap.get((plab, clab), 0)
                if inter == 0:
                    continue

                cp = curr_props[clab]
                cy, cx = cp.centroid
                csize = cp.area

                union = psize + csize - inter
                iou = inter / union

                if iou < min_iou:
                    continue

                dist = ((py - cy) ** 2 + (px - cx) ** 2) ** 0.5
                if dist > max_centroid_dist:
                    continue

                size_ratio = min(psize, csize) / max(psize, csize)
                if size_ratio < size_ratio_min:
                    continue

                score = (
                    0.6 * iou
                    + 0.25 * np.exp(-dist / 20.0)
                    + 0.15 * size_ratio
                )

                cost[i, j] = -score

        rows, cols = linear_sum_assignment(cost)
        assigned = set()

        for i, j in zip(rows, cols):
            if cost[i, j] >= 0:
                continue

            plab = prev_labels[i]
            clab = curr_labels[j]

            if plab not in prev_global:
                continue

            curr_global[clab] = prev_global[plab]
            assigned.add(clab)

        for clab in curr_labels:
            if clab not in assigned:
                curr_global[clab] = next_id
                next_id += 1

            out[z][cur == clab] = curr_global[clab]

        prev_global = curr_global

    return out
