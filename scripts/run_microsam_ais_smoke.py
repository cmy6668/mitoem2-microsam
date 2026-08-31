from pathlib import Path
import numpy as np
import tifffile
import z5py
import torch

from micro_sam.automatic_segmentation import (
    get_predictor_and_segmenter,
    automatic_instance_segmentation,
)

DATA = Path("/root/autodl-tmp/data/mitoem2/n5_data/jurkat/me2-jurkat_test01.n5")
OUT = Path("outputs/jurkat_smoke")
OUT.mkdir(parents=True, exist_ok=True)

model_type = "vit_b_em_organelles"
device = "cuda" if torch.cuda.is_available() else "cpu"

print("device:", device)
print("model:", model_type)

f = z5py.File(str(DATA), "r")
raw = f["raw"]
labels = f["labels"]

# Pick a few middle-ish slices. Later we will run the whole volume.
slices = [80, 128, 176]

predictor, segmenter = get_predictor_and_segmenter(
    model_type=model_type,
    device=device,
    segmentation_mode="ais",
)

for z in slices:
    image = raw[z]
    gt = labels[z]

    print(f"\nSlice z={z}: image={image.shape} {image.dtype}, gt instances={len(np.unique(gt)) - int(0 in np.unique(gt))}")

    pred = automatic_instance_segmentation(
        predictor=predictor,
        segmenter=segmenter,
        input_path=image,
        ndim=2,
        verbose=True,
        batch_size=1,
    )

    pred = pred.astype("uint32", copy=False)
    print("pred:", pred.shape, pred.dtype, "instances:", len(np.unique(pred)) - int(0 in np.unique(pred)))

    tifffile.imwrite(OUT / f"raw_z{z:03d}.tif", image)
    tifffile.imwrite(OUT / f"gt_z{z:03d}.tif", gt.astype("uint16"))
    tifffile.imwrite(OUT / f"pred_ais_z{z:03d}.tif", pred)

print("\nDone. Outputs:", OUT.resolve())
