import torch
from torch import nn
from manual_attention import ManualSelfAttention

class PointTransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.attention = ManualSelfAttention(embed_dim, num_heads)

        self.ln1 = nn.LayerNorm(embed_dim)
        self.ln2 = nn.LayerNorm(embed_dim)

        # 4x is standard apparently
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Linear(4 * embed_dim, embed_dim),
            # TODO: dropout is usually added here in production, but optional for now
        )

    def forward(self, x):
        x = x + self.attention(self.ln1(x))

        x = x + self.mlp(self.ln2(x))

        return x