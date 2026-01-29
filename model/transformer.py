"""
Point Transformer Block

Transformer block for point cloud feature refinement with self-attention and MLP.
"""

import torch
from torch import nn
from .attention import ManualSelfAttention


class PointTransformerBlock(nn.Module):
    """
    Transformer block for point features.

    Architecture:
        - LayerNorm + Self-Attention + Residual
        - LayerNorm + MLP (4x expansion) + Residual

    Input: (B, N, embed_dim)
    Output: (B, N, embed_dim)
    """

    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.attention = ManualSelfAttention(embed_dim, num_heads)

        self.ln1 = nn.LayerNorm(embed_dim)
        self.ln2 = nn.LayerNorm(embed_dim)

        # 4x expansion is standard
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Linear(4 * embed_dim, embed_dim),
        )

    def forward(self, x):
        x = x + self.attention(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x
