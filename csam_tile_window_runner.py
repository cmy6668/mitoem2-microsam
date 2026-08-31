import torch


def get_same_tile_z_window(
    image_embeddings,
    tile_id,
    center_i,
    radius=2,
    device="cuda",
):
    # One tile contains embeddings for all z:
    # [Z, 1, 256, 64, 64]
    tile_features = image_embeddings["features"][str(tile_id)]

    zdim = tile_features.shape[0]

    ids = []
    for dz in range(-radius, radius + 1):
        z = center_i + dz
        z = max(0, min(zdim - 1, z))
        ids.append(z)

    x = torch.from_numpy(
        tile_features[ids]
    ).to(device)

    # [5,1,256,64,64] -> [5,256,64,64]
    x = x.squeeze(1)

    return x, ids


print("created csam_tile_window_runner.py")
