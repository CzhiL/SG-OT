import torch
import ot
import numpy as np
import torch.nn.functional as F
from geomloss import SamplesLoss


def topk_ot_loss(emb_voxel, emb_image, score, m_ratio=0.5, device='cuda'):
    batch_size, dim_a, emb_dim = emb_voxel.size()
    _, dim_b, _ = emb_image.size()
    # alpha = 0.5
    losses = []

    # Initialize Sinkhorn solver with entropy regularization
    sinkhorn = SamplesLoss(
        loss="sinkhorn",
        p=2,
        blur=0.05,
        scaling=0.9,
        backend="tensorized"
    )

    for ba in range(batch_size):
        voxel_sample = emb_voxel[ba]  # (256, 1024)
        image_sample = emb_image[ba]  # (256, 1024)
        s = score[ba]

        # Select top-k voxel features and
        n = voxel_sample.size(0)
        k = max(1, int(m_ratio * n))
        topk_idx = torch.topk(s, k=k).indices
        voxel_sel = voxel_sample[topk_idx]
        image_sel = image_sample

        # Perform L2 normalization for both modalities
        voxel_norm = F.normalize(voxel_sel, dim=-1)
        image_norm = F.normalize(image_sel, dim=-1)

        a = torch.ones(k, device=voxel_norm.device) / k
        b_dist = torch.ones(image_norm.size(0), device=voxel_sample.device) / image_sel.size(0)

        # OT loss
        loss = sinkhorn(a, voxel_norm, b_dist, image_norm)
        losses.append(loss)

    loss = torch.stack(losses).mean()
    return loss

