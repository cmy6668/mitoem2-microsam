import torch


def get_tiled_embedding_window(tile_features, center_i, radius=2, device="cuda"):
    zdim = tile_features.shape[0]

    ids = []
    for dz in range(-radius, radius + 1):
        j = center_i + dz
        j = max(0, min(zdim - 1, j))
        ids.append(j)

    x = torch.from_numpy(tile_features[ids]).to(device)

    # [5,1,256,64,64] -> [5,256,64,64]
    x = x.squeeze(1)

    return x, ids


print("created csam_tiled_window.py")
