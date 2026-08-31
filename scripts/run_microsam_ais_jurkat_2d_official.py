from pathlib import Path
import argparse
import numpy as np
import z5py
import tifffile
import torch
from tqdm import tqdm

from micro_sam.automatic_segmentation import (
    get_predictor_and_segmenter,
    automatic_instance_segmentation,
)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="/root/autodl-tmp/data/mitoem2/n5_data/jurkat/me2-jurkat_test01.n5")
    parser.add_argument("--out", default="outputs/jurkat_test01_2d_ais_official")
    parser.add_argument("--model", default="vit_b_em_organelles")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=None)
    parser.add_argument("--tile-shape", type=int, nargs=2, default=(512, 512))
    parser.add_argument("--halo", type=int, nargs=2, default=(16, 16))
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    f = z5py.File(args.data, "r")
    raw = f["raw"]
    stop = raw.shape[0] if args.stop is None else args.stop

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    print("model:", args.model)
    print("tile_shape:", tuple(args.tile_shape), "halo:", tuple(args.halo))
    print("slices:", args.start, stop)

    predictor, segmenter = get_predictor_and_segmenter(
        model_type=args.model,
        device=device,
        segmentation_mode="ais",
        is_tiled=True,
    )

    for z in tqdm(range(args.start, stop), desc="AIS official slices"):
        pred_path = out / f"pred_z{z:04d}.tif"
        if pred_path.exists():
            continue

        image = raw[z]
        pred = automatic_instance_segmentation(
            predictor=predictor,
            segmenter=segmenter,
            input_path=image,
            ndim=2,
            tile_shape=tuple(args.tile_shape),
            halo=tuple(args.halo),
            verbose=False,
            batch_size=1,
        )
        tifffile.imwrite(pred_path, pred.astype("uint32", copy=False))

    print("done:", out.resolve())

if __name__ == "__main__":
    main()
