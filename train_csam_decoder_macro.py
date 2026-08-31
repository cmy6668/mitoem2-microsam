import sys
sys.path.insert(0, "/root/autodl-tmp/mitoem2-microsam")
sys.path.insert(0, "/root/external/CSAM")

import zarr
import torch
import numpy as np
import nibabel as nib
from torch_em.transform.label import PerObjectDistanceTransform

from mitoem2.models.microsam.model import MicroSAMModel
from csam_decoder_adapter import CSAMDecoderAdapter


device = "cuda"

model = MicroSAMModel()
predictor, segmenter = model.get_predictor_and_segmenter(
    device=device,
    amg=False,
    is_tiled=True,
)

net = CSAMDecoderAdapter(segmenter._decoder).to(device)

# Freeze original micro-SAM decoder.
for p in net.parameters():
    p.requires_grad = False

# Train CSAM only.
for module in [net.csam_z9, net.csam_z6, net.csam_z3]:
    for p in module.parameters():
        p.requires_grad = True

optimizer = torch.optim.Adam(
    [p for p in net.parameters() if p.requires_grad],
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

net.train()
scaler = torch.cuda.amp.GradScaler()

for step in range(100):
    center = np.random.randint(2, 254)

    xs = []
    for z in range(center - 2, center + 3):
        g = zarr.open(f"{base}/z{z:04d}.zarr", mode="r")
        xs.append(torch.from_numpy(g["features"][:]))

    x = torch.cat(xs, dim=0).float().to(device)

    target = trafo(gt[center]).astype(np.float32)
    target = torch.from_numpy(target).to(device)

    optimizer.zero_grad(set_to_none=True)

    with torch.cuda.amp.autocast(dtype=torch.float16):
        pred = net.forward_features(x)[2]
        loss = ((pred - target) ** 2).mean()

    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()

    if (step + 1) % 10 == 0:
        print(f"step {step+1}/100 loss={loss.item():.6f}")

torch.save(
    {
        "csam_z9": net.csam_z9.state_dict(),
        "csam_z6": net.csam_z6.state_dict(),
        "csam_z3": net.csam_z3.state_dict(),
    },
    "csam_decoder_macro.pt",
)

print("saved: csam_decoder_macro.pt")
