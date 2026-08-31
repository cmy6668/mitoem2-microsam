import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from conres_residual_branch import ResidualBranch


class ResidualPatchDataset(Dataset):
    def __init__(
        self,
        image_res,
        fg_map,
        gt_res,
        patch_depth=5,
        patch_hw=128,
        n_samples=400,
    ):
        self.image_res = image_res
        self.fg_map = fg_map
        self.gt_res = gt_res

        self.patch_depth = patch_depth
        self.patch_hw = patch_hw
        self.n_samples = n_samples

        self.Z, self.H, self.W = image_res.shape

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        dz = self.patch_depth
        dh = self.patch_hw
        dw = self.patch_hw

        z0 = np.random.randint(0, self.Z - dz + 1)
        y0 = np.random.randint(0, self.H - dh + 1)
        x0 = np.random.randint(0, self.W - dw + 1)

        r = self.image_res[z0:z0+dz, y0:y0+dh, x0:x0+dw]
        f = self.fg_map[z0:z0+dz, y0:y0+dh, x0:x0+dw]
        y = self.gt_res[z0:z0+dz, y0:y0+dh, x0:x0+dw]

        x = np.stack([r, f], axis=0).astype(np.float32)
        y = y[None].astype(np.float32)

        return torch.from_numpy(x), torch.from_numpy(y)


device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)

root = "ais_maps/Macro"

image_res = np.load(f"{root}/image_residual_3d.npy").astype(np.float32)

# Normalize image residual.
scale = np.percentile(image_res, 99.5)
image_res = np.clip(image_res / max(scale, 1e-6), 0, 1)

# Original AIS foreground as segmentation cue.
fg_map = np.load(f"{root}/foreground_3d.npy").astype(np.float32)

gt_res = np.load(f"{root}/gt_residual_3d.npy").astype(np.float32)

ds = ResidualPatchDataset(
    image_res,
    fg_map,
    gt_res,
)

loader = DataLoader(
    ds,
    batch_size=2,
    shuffle=True,
    num_workers=0,
)

model = ResidualBranch().to(device)

# Residual positives are very sparse (~0.5%), so use positive weighting.
pos_weight = torch.tensor([20.0], device=device)

loss_fn = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=1e-3,
)

for epoch in range(5):
    model.train()
    total = 0.0

    for step, (xb, yb) in enumerate(loader):
        xb = xb.to(device)
        yb = yb.to(device)

        logits = model(xb)
        loss = loss_fn(logits, yb)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total += loss.item()

        if (step + 1) % 20 == 0:
            print(
                f"epoch {epoch+1} "
                f"step {step+1}/{len(loader)} "
                f"loss={loss.item():.6f}"
            )

    print(
        f"epoch {epoch+1} "
        f"avg_loss={total/len(loader):.6f}"
    )

torch.save(
    model.state_dict(),
    "conres_residual_macro.pt"
)

print("saved: conres_residual_macro.pt")
