import sys
sys.path.insert(0, "/root/autodl-tmp/mitoem2-microsam")
sys.path.insert(0, "/root/external/ConvLSTM_pytorch")

import zarr
import torch
import numpy as np

from mitoem2.models.microsam.model import MicroSAMModel
from convlstm_embedding_adapter import ConvLSTMEmbeddingAdapter

device = "cuda"
root = "ais_maps/Macro/convlstm"

import os
os.makedirs(root, exist_ok=True)

# Official decoder
model = MicroSAMModel()
predictor, segmenter = model.get_predictor_and_segmenter(
    device=device,
    amg=False,
    is_tiled=True,
)

decoder = segmenter._decoder.to(device).eval()

adapter = ConvLSTMEmbeddingAdapter().to(device)
adapter.load_state_dict(
    torch.load("convlstm_macro.pt", map_location=device)
)
adapter.eval()

base = "outputs/official_microsam_macro/apg_embeddings_macro_test01"

all_fg = []
all_center = []
all_boundary = []

with torch.no_grad():
    for center in range(256):
        xs = []

        for z in range(center - 2, center + 3):
            zz = max(0, min(255, z))

            g = zarr.open(
                f"{base}/z{zz:04d}.zarr",
                mode="r"
            )

            xs.append(
                torch.from_numpy(g["features"][:])
            )

        x = torch.cat(xs, dim=0).unsqueeze(0).float().to(device)

        with torch.cuda.amp.autocast(dtype=torch.float16):
            refined = adapter(x)
            center_embedding = refined[:, 2]

            pred = decoder._forward_impl(center_embedding)[0]

        pred = pred.float().cpu().numpy()

        all_fg.append(pred[0].astype(np.float32))
        all_center.append(pred[1].astype(np.float32))
        all_boundary.append(pred[2].astype(np.float32))

        if (center + 1) % 32 == 0:
            print(f"slice {center+1}/256")

all_fg = np.stack(all_fg, axis=0)
all_center = np.stack(all_center, axis=0)
all_boundary = np.stack(all_boundary, axis=0)

np.save(f"{root}/foreground_3d.npy", all_fg)
np.save(f"{root}/center_distances_3d.npy", all_center)
np.save(f"{root}/boundary_distances_3d.npy", all_boundary)

print("saved:", root)
print("foreground:", all_fg.shape)
print("center:", all_center.shape)
print("boundary:", all_boundary.shape)
