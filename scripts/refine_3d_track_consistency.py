from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy.spatial import cKDTree
from tqdm import tqdm


class UnionFind:
    def __init__(self, n: int):
        self.parent = np.arange(n, dtype=np.int64)
        self.rank = np.zeros(n, dtype=np.uint8)

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = int(self.parent[x])
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            self.parent[ra] = rb
        elif self.rank[ra] > self.rank[rb]:
            self.parent[rb] = ra
        else:
            self.parent[rb] = ra
            self.rank[ra] += 1


def read_nifti(path):
    img = sitk.ReadImage(str(path))
    arr = sitk.GetArrayFromImage(img)
    return img, arr


def write_nifti(ref_img, arr, path):
    out = sitk.GetImageFromArray(arr)
    out.CopyInformation(ref_img)
    sitk.WriteImage(out, str(path))


def slice_stats(label_slice):
    labels = np.unique(label_slice)
    labels = labels[labels != 0]
    if len(labels) == 0:
        return labels, {}, None

    max_label = int(label_slice.max())
    flat = label_slice.reshape(-1)
    counts = np.bincount(flat, minlength=max_label + 1).astype(np.float64)

    yy, xx = np.indices(label_slice.shape)
    sum_y = np.bincount(flat, weights=yy.reshape(-1), minlength=max_label + 1)
    sum_x = np.bincount(flat, weights=xx.reshape(-1), minlength=max_label + 1)

    stats = {}
    points = []
    for lab in labels:
        lab = int(lab)
        area = counts[lab]
        cy = sum_y[lab] / area
        cx = sum_x[lab] / area
        stats[lab] = {
            "area": area,
            "centroid": (cy, cx),
        }
        points.append((cy, cx))

    return labels.astype(np.int64), stats, np.asarray(points, dtype=np.float32)


def overlap_edges(a, b, labels_a, labels_b, stats_a, stats_b, min_iou, min_overlap):
    if len(labels_a) == 0 or len(labels_b) == 0:
        return []

    mask = (a > 0) & (b > 0)
    if not np.any(mask):
        return []

    max_b = int(b.max()) + 1
    encoded = a[mask].astype(np.int64) * max_b + b[mask].astype(np.int64)
    pairs, inter = np.unique(encoded, return_counts=True)

    edges = []
    for code, inter_count in zip(pairs, inter):
        la = int(code // max_b)
        lb = int(code % max_b)
        if la == 0 or lb == 0:
            continue

        area_a = stats_a[la]["area"]
        area_b = stats_b[lb]["area"]
        union = area_a + area_b - inter_count
        iou = inter_count / union
        overlap = inter_count / min(area_a, area_b)

        if iou >= min_iou or overlap >= min_overlap:
            edges.append((la, lb))

    return edges


def centroid_edges(labels_a, labels_b, stats_a, stats_b, pts_a, pts_b, max_dist, max_area_change):
    if len(labels_a) == 0 or len(labels_b) == 0:
        return []

    tree = cKDTree(pts_b)
    edges = []

    for i, lab_a in enumerate(labels_a):
        near = tree.query_ball_point(pts_a[i], r=max_dist)
        area_a = stats_a[int(lab_a)]["area"]

        for j in near:
            lab_b = int(labels_b[j])
            area_b = stats_b[lab_b]["area"]
            ratio = max(area_a, area_b) / max(1.0, min(area_a, area_b))
            if ratio <= max_area_change:
                edges.append((int(lab_a), lab_b))

    return edges


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--min-iou", type=float, default=0.01)
    ap.add_argument("--min-overlap", type=float, default=0.10)
    ap.add_argument("--max-centroid-dist", type=float, default=20.0)
    ap.add_argument("--max-area-change", type=float, default=4.0)
    ap.add_argument("--max-gap", type=int, default=1)
    ap.add_argument("--min-volume", type=int, default=500)
    ap.add_argument("--min-z-span", type=int, default=2)
    args = ap.parse_args()

    ref, pred = read_nifti(args.pred)
    pred = pred.astype(np.int64, copy=False)
    zdim = pred.shape[0]

    print("input:", pred.shape, pred.dtype, "instances:", len(np.unique(pred)) - 1)

    slice_infos = []
    key_to_node = {}
    node_to_key = []

    for z in tqdm(range(zdim), desc="collect slice nodes"):
        labels, stats, points = slice_stats(pred[z])
        label_to_node = {}
        for lab in labels:
            key = (z, int(lab))
            node_id = len(node_to_key)
            key_to_node[key] = node_id
            node_to_key.append(key)
            label_to_node[int(lab)] = node_id
        slice_infos.append({
            "labels": labels,
            "stats": stats,
            "points": points,
            "label_to_node": label_to_node,
        })

    uf = UnionFind(len(node_to_key))

    for z in tqdm(range(zdim), desc="associate across z"):
        info_a = slice_infos[z]

        for gap in range(1, args.max_gap + 2):
            zz = z + gap
            if zz >= zdim:
                continue

            info_b = slice_infos[zz]
            edges = []

            edges.extend(overlap_edges(
                pred[z], pred[zz],
                info_a["labels"], info_b["labels"],
                info_a["stats"], info_b["stats"],
                args.min_iou, args.min_overlap,
            ))

            edges.extend(centroid_edges(
                info_a["labels"], info_b["labels"],
                info_a["stats"], info_b["stats"],
                info_a["points"], info_b["points"],
                args.max_centroid_dist,
                args.max_area_change,
            ))

            for la, lb in edges:
                na = info_a["label_to_node"].get(la)
                nb = info_b["label_to_node"].get(lb)
                if na is not None and nb is not None:
                    uf.union(na, nb)

    tracks = {}
    for node_id, (z, lab) in enumerate(node_to_key):
        root = uf.find(node_id)
        tracks.setdefault(root, []).append((z, lab))

    out = np.zeros(pred.shape, dtype=np.uint32)
    next_id = 1
    kept = 0
    removed = 0

    for nodes in tqdm(tracks.values(), desc="render refined volume"):
        zs = {z for z, _ in nodes}
        volume = 0
        for z, lab in nodes:
            volume += int(np.count_nonzero(pred[z] == lab))

        if volume < args.min_volume or len(zs) < args.min_z_span:
            removed += 1
            continue

        for z, lab in nodes:
            out[z][pred[z] == lab] = next_id

        next_id += 1
        kept += 1

    print("tracks kept:", kept, "removed:", removed)
    print("output instances:", next_id - 1)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    write_nifti(ref, out, args.output)
    print("saved:", args.output)


if __name__ == "__main__":
    main()
