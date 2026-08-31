import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from simple_3d_refiner import Simple3DRefiner


class RandomPatchDataset(Dataset):
    def __init__(self, x, y, patch_depth=5, patch_hw=128, n_samples=400):
        self.x = x
        self.y = y
        self.patch_depth = patch_depth
        self.patch_hw = patch_hw
        self.n_samples = n_samples

        _, self.Z, self.H, self.W = x.shape

        assert patch_depth % 2 == 1
        assert patch_depth <= self.Z
        assert patch_hw <= self.H and patch_hw <= self.W

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        dz = self.patch_depth
        dh = self.patch_hw
        dw = self.patch_hw

        z0 = np.random.randint(0, self.Z - dz + 1)
        y0 = np.random.randint(0, self.H - dh + 1)
        x0 = np.random.randint(0, self.W - dw + 1)

        x = self.x[:, z0:z0+dz, y0:y0+dh, x0:x0+dw]
        y = self.y[:, z0:z0+dz, y0:y0+dh, x0:x0+dw]

        return torch.from_numpy(x), torch.from_numpy(y)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    x = np.load("ais_maps/Macro/ais_fcb_3d.npy").astype(np.float32)
    y = np.load("ais_maps/Macro/gt_fcb_3d.npy").astype(np.float32)

    train_ds = RandomPatchDataset(
        x, y,
        patch_depth=5,
        patch_hw=128,
        n_samples=400,
    )
    train_loader = DataLoader(train_ds, batch_size=2, shuffle=True, num_workers=0)

    model = Simple3DRefiner().to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    epochs = 5

    for epoch in range(epochs):
        model.train()
        running = 0.0

        for step, (xb, yb) in enumerate(train_loader):
            xb = xb.to(device)
            yb = yb.to(device)

            pred = model(xb)

            # Give GT foreground voxels 10x weight.
            # yb[:, 0] is the foreground target.
            weight = 1.0 + 9.0 * yb[:, 0:1]

            loss_map = (pred - yb) ** 2
            loss = (loss_map * weight).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running += loss.item()

            if (step + 1) % 20 == 0:
                print(f"epoch {epoch+1} step {step+1}/{len(train_loader)} loss={loss.item():.6f}")

        avg = running / len(train_loader)
        print(f"epoch {epoch+1} avg_loss={avg:.6f}")

    torch.save(model.state_dict(), "simple_3d_refiner_macro_weighted.pt")
    print("saved: simple_3d_refiner_macro_weighted.pt")


if __name__ == "__main__":
    main()
