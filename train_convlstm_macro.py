import sys
sys.path.insert(0, "/root/autodl-tmp/mitoem2-microsam")
sys.path.insert(0, "/root/external/ConvLSTM_pytorch")

import zarr
import torch
import numpy as np
import nibabel as nib
from torch_em.transform.label import PerObjectDistanceTransform

from mitoem2.models.microsam.model import MicroSAMModel
from convlstm_embedding_adapter import ConvLSTMEmbeddingAdapter


device = "cuda"

# Official micro-SAM decoder.
model = MicroSAMModel()
predictor, segmenter = model.get_predictor_and_segmenter(
    device=device,
    amg=False,
    is_tiled=True,
)

decoder = segmenter._decoder.to(device).eval()

for p in decoder.parameters():
    p.requires_grad = False

adapter = ConvLSTMEmbeddingAdapter().to(device)

optimizer = torch.optim.Adam(
    adapter.parameters(),
    lr=1e-4,
)

gt = nib.load(
    "/root/autodl-tmp/data/mitoem2/Dataset003_ME2-Macro/labelsTs/me2-macro_test01.nii.gz"
).get_fdata().astype(np.int32)

gt = np.transpose(gt, (2, 1, 0))

trafo = PerObjectDistanceTransform(
    distances=True,
    boundary_distances=True,
    directed_distances=False,
    foreground=True,
    instances=False,
    min_size=0,
)

base = "outputs/official_microsam_macro/apg_embeddings_macro_test01"

scaler = torch.cuda.amp.GradScaler()

adapter.train()

for step in range(200):
    center = np.random.randint(2, 254)

    xs = []
    for z in range(center - 2, center + 3):
        g = zarr.open(f"{base}/z{z:04d}.zarr", mode="r")
        xs.append(torch.from_numpy(g["features"][:]))

    x = torch.cat(xs, dim=0).unsqueeze(0).float().to(device)
    # [1,5,256,64,64]

    target = trafo(gt[center]).astype(np.float32)
    target = torch.from_numpy(target).to(device)

    optimizer.zero_grad(set_to_none=True)

    with torch.cuda.amp.autocast(dtype=torch.float16):
        refined = adapter(x)

        # Only decode center slice.
        center_embedding = refined[:, 2]

        pred = decoder._forward_impl(center_embedding)[0]

        loss = ((pred - target) ** 2).mean()

    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()

    if (step + 1) % 20 == 0:
        print(f"step {step+1}/200 loss={loss.item():.6f}")

torch.save(
    adapter.state_dict(),
    "convlstm_macro.pt"
)

print("saved: convlstm_macro.pt")
