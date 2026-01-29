"""
Manual Self-Attention Implementation

Multi-headed self-attention for point cloud transformers.
"""

import torch
from torch import nn


class ManualSelfAttention(nn.Module):
    """
    Multi-headed self-attention module.

    Input: (B, N, embed_dim) - sequence of point features
    Output: (B, N, embed_dim) - attended features
    """

    def __init__(self, embed_dim, num_heads):
        super().__init__()

        if embed_dim % num_heads != 0:
            raise ValueError(f"Embedding dim {embed_dim} must be divisible by heads {num_heads}")

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.Q = nn.Linear(embed_dim, embed_dim, bias=False)
        self.K = nn.Linear(embed_dim, embed_dim, bias=False)
        self.V = nn.Linear(embed_dim, embed_dim, bias=False)

        self.out = nn.Linear(embed_dim, embed_dim, bias=False)

    def forward(self, x):
        batch_size, num_points, _ = x.shape

        q = self.Q(x)  # (B, num_points, embed_dim)
        k = self.K(x)  # (B, num_points, embed_dim)
        v = self.V(x)  # (B, num_points, embed_dim)

        q = q.view(batch_size, num_points, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, num_points, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, num_points, self.num_heads, self.head_dim).transpose(1, 2)

        wei = q @ k.transpose(-2, -1) / (self.head_dim ** 0.5)
        wei = wei.softmax(dim=-1)
        wei = wei @ v

        # Transpose back: (B, N, num_heads, head_dim) -> (B, N, embed_dim)
        out = wei.transpose(1, 2).contiguous().view(batch_size, num_points, self.embed_dim)

        return self.out(out)
