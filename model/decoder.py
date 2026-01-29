"""
SeedFormer Decoder for Point Cloud Generation

Based on "SeedFormer: Patch Seeds based Point Cloud Completion" (Zhou et al., 2022)
Progressive upsampling from seeds to dense point cloud.
"""

import torch
from torch import nn
from .encoder import DGCNNEncoder
from .transformer import PointTransformerBlock


class PointUpsampleBlock(nn.Module):
    """
    Upsampling block with self-attention and cross-attention to encoder context.

    Expands point count by upsample_factor while refining features.
    """

    def __init__(self, embed_dim, num_heads, upsample_factor, context_dim=1024):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.upsample_factor = upsample_factor

        self.expand_layer = nn.Linear(embed_dim, embed_dim * upsample_factor, bias=False)

        # Self-attention (points interact with each other)
        self.self_attention = PointTransformerBlock(self.embed_dim, self.num_heads)

        # Cross-attention (points query encoder context)
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            kdim=context_dim,
            vdim=context_dim,
            batch_first=True
        )
        self.ln_cross = nn.LayerNorm(embed_dim)

    def forward(self, x, context):
        """
        Args:
            x: (B, N, embed_dim) - points being upsampled
            context: (B, context_dim) - global encoder latent
        Returns:
            (B, N*upsample_factor, embed_dim) - upsampled points conditioned on context
        """
        batch_size, num_points, _ = x.shape

        # Expand points
        x = self.expand_layer(x)  # (B, num_points, embed_dim * upsample_factor)
        x = x.view(batch_size, num_points * self.upsample_factor, self.embed_dim)

        # Self-attention (points interact with each other)
        x = self.self_attention(x)

        # Cross-attention (points query global context for geometric guidance)
        context_expanded = context.unsqueeze(1)  # (B, 1, context_dim)
        attn_out, _ = self.cross_attention(
            query=self.ln_cross(x),
            key=context_expanded,
            value=context_expanded
        )
        x = x + attn_out  # Residual connection

        return x


class SeedFormer(nn.Module):
    """
    Complete model: DGCNN Encoder + SeedFormer Decoder

    Input: Incomplete scene (2048 points with XYZ + normals)
    Output: Missing tooth (2048 points with XYZ + normals)

    Architecture:
        1. DGCNN encoder extracts global features from jaw context
        2. Seed generation creates 64 initial seed points
        3. Progressive upsampling: 64 -> 256 -> 2048 points
        4. Output head predicts XYZ + normals
    """

    def __init__(self, feature_dim=1024, decoder_dim=128, num_seeds=64):
        super().__init__()
        self.num_seeds = num_seeds
        self.decoder_dim = decoder_dim

        self.encoder = DGCNNEncoder(input_dim=6, feature_dim=feature_dim, k=20)

        self.seed_layer = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, num_seeds * decoder_dim)
        )

        self.seed_head = nn.Linear(decoder_dim, 3)

        self.decoder_stages = nn.ModuleList([
            PointUpsampleBlock(decoder_dim, 4, 4, context_dim=feature_dim),
            PointUpsampleBlock(decoder_dim, 4, 8, context_dim=feature_dim)
        ])

        self.head = nn.Linear(decoder_dim, 6)

    def forward(self, x):
        """
        Args:
            x: (B, N, 6) - incomplete scenes (jaw context)
        Returns:
            dict with:
                - 'seeds': (B, 64, 3) - initial seed positions
                - 'final': (B, 2048, 6) - predicted crown (XYZ + normals)
        """
        batch_size, _, _ = x.shape

        # Store intermediate outputs for the loss function
        outputs = {}

        features = self.encoder(x)  # (B, feature_dim)

        seeds = self.seed_layer(features)  # (B, num_seeds * decoder_dim)
        x = seeds.view(batch_size, self.num_seeds, self.decoder_dim)

        outputs['seeds'] = self.seed_head(x)

        for layer in self.decoder_stages:
            x = layer(x, features)

        out = self.head(x)
        outputs['final'] = out

        return outputs


class SeedFormerLoss(nn.Module):
    """
    Multi-component loss function for SeedFormer training.

    Components:
        - Chamfer Distance (final output + seeds)
        - Repulsion Loss (prevent point clustering)
        - Density Uniformity Loss (enforce even spacing)
        - Cosine Loss (normal alignment)
    """

    def __init__(self):
        super().__init__()

    def chamfer_distance(self, pred, target):
        """Symmetric Chamfer Distance between two point clouds."""
        diff = pred.unsqueeze(2) - target.unsqueeze(1)
        dist = torch.sum(diff ** 2, dim=-1)
        min_dist_pred, _ = torch.min(dist, dim=2)
        min_dist_target, _ = torch.min(dist, dim=1)
        return torch.mean(min_dist_pred) + torch.mean(min_dist_target)

    def get_repulsion_loss(self, pred, k=4, h=0.03):
        """
        Repulsion loss to prevent point clustering.

        Penalizes points that are closer than radius h.
        """
        dist = torch.cdist(pred, pred, p=2)  # (B, N, N)

        # Get k nearest neighbors
        k_dists, _ = torch.topk(dist, k + 1, largest=False, sorted=True)
        nearest_dists = k_dists[:, :, 1:]  # Drop self-distance

        # Penalize if distance < h
        loss = torch.clamp(h - nearest_dists, min=0).mean()
        return loss

    def density_uniformity_loss(self, pred, k=20):
        """
        Penalize uneven point spacing using Coefficient of Variation (CV).
        Lower CV = more uniform distribution.
        """
        dist = torch.cdist(pred, pred, p=2)  # (B, N, N)
        k_dists, _ = torch.topk(dist, k + 1, dim=-1, largest=False)
        nearest_dists = k_dists[:, :, 1:]  # Drop self-distance (B, N, k)

        # Average distance to k neighbors for each point
        mean_neighbor_dist = nearest_dists.mean(dim=-1)  # (B, N)

        # Coefficient of Variation: std/mean
        cv = torch.std(mean_neighbor_dist) / (torch.mean(mean_neighbor_dist) + 1e-8)

        return cv

    def cosine_loss(self, pred_normals, target_normals):
        """
        Cosine similarity loss for normal alignment.

        Loss = 1 - cos(angle) = 0 when aligned, 2 when opposite.
        """
        pred_norm = torch.nn.functional.normalize(pred_normals, dim=-1)
        cosine = torch.sum(pred_norm * target_normals, dim=-1)
        return torch.mean(1 - cosine)

    def forward(self, outputs, targets, seeds_targets):
        """
        Compute total loss.

        Args:
            outputs: dict with 'seeds' (B, 64, 3) and 'final' (B, 2048, 6)
            targets: ground truth positions (B, 2048, 3)
            seeds_targets: ground truth seeds (B, 64, 3)

        Returns:
            total_loss, loss_final, loss_seeds
        """
        # Loss on final output
        loss_final = self.chamfer_distance(outputs['final'][:, :, :3], targets)

        # Loss on seeds
        loss_seeds = self.chamfer_distance(outputs['seeds'][:, :, :3], seeds_targets)

        # Combine (seeds are critical early in training)
        total_loss = loss_final + loss_seeds

        return total_loss, loss_final, loss_seeds
