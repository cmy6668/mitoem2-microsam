import sys
sys.path.insert(0, "/root/autodl-tmp/mitoem2-microsam")
sys.path.insert(0, "/root/external/CSAM")

import os
import zarr
import torch
import numpy as np

from mitoem2.models.microsam.model import MicroSAMModel
from csam_decoder_adapter import CSAMDecoderAdapter

device = "cuda"

# 1) load official micro-SAM decoder
model = MicroSAMModel()
predictor, segmenter = model.get_predictor_and_segmenter(
    device=device,
    amg=False,
    is_tiled=True,
)

net = CSAMDecoderAdapter(segmenter._decoder).to(device)

# 2) load trained CSAM weights
state = torch.load("csam_decoder_macro.pt", map_location=device)
net.csam_z9.load_state_dict(state["csam_z9"])
net.csam_z6.load_state_dict(state["csam_z6"])
net.csam_z3.load_state_dict(state["csam_z3"])

net.eval()

# 3) run inference over all z
base = "outputs/official_microsam_macro/apg_embeddings_macro_test01"
out_dir = "ais_maps/Macro/csam"
os.makedirs(out_dir, exist_ok=True)

all_fg = []
all_center = []
all_boundary = []

with torch.no_grad():
    for center in range(256):
        xs = []
        ids = []
        for z in range(center - 2, center + 3):
            zz = max(0, min(255, z))
            ids.append(zz)
            g = zarr.open(f"{base}/z{zz:04d}.zarr", mode="r")
            xs.append(torch.from_numpy(g["features"][:]))

        x = torch.cat(xs, dim=0).float().to(device)   # [5,256,64,64]

        with torch.cuda.amp.autocast(dtype=torch.float16):
            pred = net.forward_features(x)[2].float().cpu().numpy()  # center slice only, [3,1024,1024]

        fg = pred[0]
        center_map = pred[1]
        boundary_map = pred[2]

        np.savez_compressed(
            f"{out_dir}/slice_{center:04d}.npz",
            foreground=fg.astype(np.float32),
            center_distances=center_map.astype(np.float32),
            boundary_distances=boundary_map.astype(np.float32),
        )

        all_fg.append(fg.astype(np.float32))
        all_center.append(center_map.astype(np.float32))
        all_boundary.append(boundary_map.astype(np.float32))

        if (center + 1) % 16 == 0:
            print(f"slice {center+1}/256 done")

all_fg = np.stack(all_fg, axis=0)
all_center = np.stack(all_center, axis=0)
all_boundary = np.stack(all_boundary, axis=0)

np.save(f"{out_dir}/foreground_3d.npy", all_fg)
np.save(f"{out_dir}/center_distances_3d.npy", all_center)
np.save(f"{out_dir}/boundary_distances_3d.npy", all_boundary)

print("saved:", out_dir)
print("foreground:", all_fg.shape)
print("center:", all_center.shape)
print("boundary:", all_boundary.shape)
