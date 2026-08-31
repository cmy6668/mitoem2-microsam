from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from tqdm import tqdm
from skimage import measure

from micro_sam.automatic_segmentation import get_predictor_and_segmenter
from micro_sam.util import precompute_image_embeddings


def read_nifti(path):
    img = sitk.ReadImage(str(path))
    arr = sitk.GetArrayFromImage(img)
    return img, arr


def write_nifti(ref_img, arr, path):
    out = sitk.GetImageFromArray(arr.astype(np.uint32))
    out.CopyInformation(ref_img)
    sitk.WriteImage(out, str(path))


def filter_and_relabel(seg, min_size=500):
    labels, counts = np.unique(seg, return_counts=True)
    small = labels[(labels != 0) & (counts < min_size)]
    if len(small):
        seg = seg.copy()
        seg[np.isin(seg, small)] = 0
    relabeled, n = measure.label(seg, background=0, return_num=True)
    return relabeled.astype(np.uint32), n


image_path = Path("/root/autodl-tmp/data/mitoem2/Dataset003_ME2-Macro/imagesTs/me2-macro_test01_0000.nii.gz")
out_path = Path("outputs/official_microsam_macro/me2-macro_test01_apg_box_refine.nii.gz")
embedding_dir = Path("outputs/official_microsam_macro/apg_embeddings_macro_test01")
embedding_dir.mkdir(parents=True, exist_ok=True)

ref_img, vol = read_nifti(image_path)
print("image:", vol.shape, vol.dtype)

device = "cuda" if torch.cuda.is_available() else "cpu"
predictor, segmenter = get_predictor_and_segmenter(
    model_type="vit_b_em_organelles",
    device=device,
    segmentation_mode="apg",
    is_tiled=False,
)

pred = np.zeros(vol.shape, dtype=np.uint32)
offset = 0

for z in tqdm(range(vol.shape[0]), desc="APG box refine"):
    image = vol[z]
    emb_path = embedding_dir / f"z{z:04d}.zarr"

    image_embeddings = precompute_image_embeddings(
        predictor=predictor,
        input_=image,
        save_path=emb_path,
        ndim=2,
        verbose=False,
    )

    segmenter.initialize(
        image=image,
        image_embeddings=image_embeddings,
        verbose=False,
    )

    seg2d = segmenter.generate(
        foreground_threshold=0.5,
        center_distance_threshold=0.5,
        boundary_distance_threshold=0.5,
        min_size=25,
        batch_size=32,
        nms_threshold=0.9,
        refine_with_box_prompts=True,
        output_mode="instance_segmentation",
    ).astype(np.uint32)

    if seg2d.max() > 0:
        seg2d[seg2d > 0] += offset
        offset = int(seg2d.max())

    pred[z] = seg2d

pred, n = filter_and_relabel(pred, min_size=500)
print("final instances:", n)

out_path.parent.mkdir(parents=True, exist_ok=True)
write_nifti(ref_img, pred, out_path)
print("saved:", out_path)
