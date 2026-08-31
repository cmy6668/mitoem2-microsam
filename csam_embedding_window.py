import numpy as np
import torch


def get_embedding_window(image_embeddings, center_i, radius=2, device="cuda"):
    features = image_embeddings["features"]
    zdim = features.shape[0]

    ids = []
    for dz in range(-radius, radius + 1):
        j = center_i + dz
        j = max(0, min(zdim - 1, j))
        ids.append(j)

    if torch.is_tensor(features):
        x = features[ids].to(device)
    else:
        x = torch.from_numpy(features[ids]).to(device)

    # [5, 1, C, H, W] -> [5, C, H, W]
    x = x.squeeze(1)

    return x, ids


if __name__ == "__main__":
    print("created helper")
