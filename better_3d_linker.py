import numpy as np
from scipy.optimize import linear_sum_assignment
from skimage.measure import regionprops


def link_instances_3d(seg, min_iou=0.05, max_centroid_dist=40.0, size_ratio_min=0.3):
    seg = seg.copy()
    out = np.zeros_like(seg, dtype=np.uint32)

    next_id = 1
    prev_props = {}
    prev_ids = {}

    for z in range(seg.shape[0]):
        props = regionprops(seg[z])

        curr_props = {p.label: p for p in props}
        curr_labels = list(curr_props.keys())

        if z == 0 or len(prev_props) == 0 or len(curr_props) == 0:
            for lab in curr_labels:
                out[z][seg[z] == lab] = next_id
                prev_ids[lab] = next_id
                next_id += 1

            prev_props = curr_props
            continue

        prev_labels = list(prev_props.keys())

        cost = np.full(
            (len(prev_labels), len(curr_labels)),
            1e6,
            dtype=np.float32
        )

        for i, plab in enumerate(prev_labels):
            pmask = seg[z - 1] == plab
            pp = prev_props[plab]
            psize = pp.area
            py, px = pp.centroid

            for j, clab in enumerate(curr_labels):
                cmask = seg[z] == clab
                cp = curr_props[clab]
                csize = cp.area
                cy, cx = cp.centroid

                inter = np.logical_and(pmask, cmask).sum()
                union = psize + csize - inter
                iou = inter / union if union > 0 else 0.0

                dist = np.sqrt((py - cy) ** 2 + (px - cx) ** 2)

                size_ratio = min(psize, csize) / max(psize, csize)

                if iou < min_iou:
                    continue
                if dist > max_centroid_dist:
                    continue
                if size_ratio < size_ratio_min:
                    continue

                score = (
                    0.6 * iou
                    + 0.25 * np.exp(-dist / 20.0)
                    + 0.15 * size_ratio
                )

                cost[i, j] = -score

        rows, cols = linear_sum_assignment(cost)

        assigned_curr = set()
        curr_ids = {}

        for i, j in zip(rows, cols):
            if cost[i, j] >= 0:
                continue

            plab = prev_labels[i]
            clab = curr_labels[j]

            gid = prev_ids[plab]
            curr_ids[clab] = gid
            assigned_curr.add(clab)

        for clab in curr_labels:
            if clab not in assigned_curr:
                curr_ids[clab] = next_id
                next_id += 1

            out[z][seg[z] == clab] = curr_ids[clab]

        prev_props = curr_props
        prev_ids = curr_ids

    return out
