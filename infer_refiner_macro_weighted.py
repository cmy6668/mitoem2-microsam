import numpy as np
import torch

from simple_3d_refiner import Simple3DRefiner

root = "ais_maps/Macro"

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)

x = np.load(f"{root}/ais_fcb_3d.npy").astype(np.float32)

model = Simple3DRefiner().to(device)
model.load_state_dict(torch.load("simple_3d_refiner_macro_weighted.pt", map_location=device))
model.eval()

out = np.zeros_like(x, dtype=np.float32)

depth = 5
half = depth // 2

with torch.no_grad():
    for z in range(x.shape[1]):
        z0 = max(0, z - half)
        z1 = min(x.shape[1], z + half + 1)

        patch = x[:, z0:z1]

        if patch.shape[1] < depth:
            pad_before = max(0, half - z)
            pad_after = depth - patch.shape[1] - pad_before
            patch = np.pad(
                patch,
                ((0, 0), (pad_before, pad_after), (0, 0), (0, 0)),
                mode="edge"
            )

        inp = torch.from_numpy(patch[None]).to(device)

        pred = model(inp)[0, :, half].cpu().numpy()

        out[:, z] = pred

        if z % 32 == 0:
            print("slice", z)

out = np.clip(out, 0.0, 1.0)

np.save(f"{root}/ais_fcb_3d_refined_weighted.npy", out)

print("saved:", f"{root}/ais_fcb_3d_refined_weighted.npy")
print("shape:", out.shape)
