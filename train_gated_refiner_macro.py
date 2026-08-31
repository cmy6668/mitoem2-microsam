import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from gated_3d_refiner import Gated3DRefiner


class RandomPatchDataset(Dataset):
    def __init__(self, x, y, patch_depth=5, patch_hw=128, n_samples=400):
        self.x = x
        self.y = y
        self.patch_depth = patch_depth
        self.patch_hw = patch_hw
        self.n_samples = n_samples

        _, self.Z, self.H, self.W = x.shape

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        dz = self.patch_depth
        dh = self.patch_hw
        dw = self.patch_hw

        z0 = np.random.randint(0, self.Z - dz + 1)
        y0 = np.random.randint(0, self.H - dh + 1)
        x0 = np.random.randint(0, self.W - dw + 1)

        xb = self.x[:, z0:z0+dz, y0:y0+dh, x0:x0+dw]
        yb = self.y[:, z0:z0+dz, y0:y0+dh, x0:x0+dw]

        return torch.from_numpy(xb), torch.from_numpy(yb)


device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)

x = np.load("ais_maps/Macro/ais_fcb_3d.npy").astype(np.float32)
y = np.load("ais_maps/Macro/gt_fcb_3d.npy").astype(np.float32)

ds = RandomPatchDataset(x, y)
loader = DataLoader(ds, batch_size=2, shuffle=True, num_workers=0)

model = Gated3DRefiner().to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

for epoch in range(5):
    model.train()
    total = 0.0

    for step, (xb, yb) in enumerate(loader):
        xb = xb.to(device)
        yb = yb.to(device)

        pred = model(xb)
        loss = loss_fn(pred, yb)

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
    "gated_3d_refiner_macro.pt"
)

print("saved: gated_3d_refiner_macro.pt")
