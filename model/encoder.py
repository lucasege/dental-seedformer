"""
DGCNN Encoder for Point Cloud Feature Extraction

Based on "Dynamic Graph CNN for Learning on Point Clouds" (Wang et al., 2019)
Extracts global geometric features from jaw scan context.
"""

import torch
import torch.nn as nn


def knn(x, k):
    """
    K-Nearest Neighbors on the GPU.
    x: (B, C, N)
    """
    inner = -2 * torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x**2, dim=1, keepdim=True)
    pairwise_distance = -xx - inner - xx.transpose(2, 1)

    # (B, N, k) indices of the nearest neighbors
    idx = pairwise_distance.topk(k=k, dim=-1)[1]
    return idx


def get_graph_feature(x, k=20, idx=None):
    """
    The 'Dynamic Graph' magic.
    Constructs a tensor linking every point to its k neighbors.
    """
    batch_size = x.size(0)
    num_points = x.size(2)
    x = x.view(batch_size, -1, num_points)

    if idx is None:
        idx = knn(x, k=k)  # (B, N, k)

    device = x.device
    idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1) * num_points
    idx = idx + idx_base
    idx = idx.view(-1)

    _, num_dims, _ = x.size()
    x = x.transpose(2, 1).contiguous()

    # Fetch neighbors
    feature = x.view(batch_size * num_points, -1)[idx, :]
    feature = feature.view(batch_size, num_points, k, num_dims)
    x = x.view(batch_size, num_points, 1, num_dims).repeat(1, 1, k, 1)

    # Concatenate [x, x - neighbor] -> This captures local geometry
    feature = torch.cat((feature-x, x), dim=3).permute(0, 3, 1, 2).contiguous()
    return feature  # (B, 2*C, N, k)


class DGCNNEncoder(nn.Module):
    """
    DGCNN Encoder for extracting global features from point clouds.

    Architecture:
        - 4 EdgeConv layers with dynamic k-NN graph construction
        - Multi-scale feature aggregation (64+64+128+256 = 512)
        - Final projection to feature_dim (default: 1024)
        - Global max pooling

    Input: (B, N, 6) - point cloud with XYZ + normals
    Output: (B, feature_dim) - global feature vector
    """

    def __init__(self, input_dim=6, feature_dim=1024, k=10):
        super().__init__()
        self.k = k

        # Layer 1: Input (6) -> 64
        self.conv1 = nn.Sequential(
            nn.Conv2d(input_dim*2, 64, kernel_size=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.LeakyReLU(negative_slope=0.2)
        )

        # Layer 2: 64 -> 64
        self.conv2 = nn.Sequential(
            nn.Conv2d(64*2, 64, kernel_size=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.LeakyReLU(negative_slope=0.2)
        )

        # Layer 3: 64 -> 128
        self.conv3 = nn.Sequential(
            nn.Conv2d(64*2, 128, kernel_size=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.LeakyReLU(negative_slope=0.2)
        )

        # Layer 4: 128 -> 256
        self.conv4 = nn.Sequential(
            nn.Conv2d(128*2, 256, kernel_size=1, bias=False),
            nn.GroupNorm(8, 256),
            nn.LeakyReLU(negative_slope=0.2)
        )

        # Aggregation: (64+64+128+256) -> feature_dim
        self.conv5 = nn.Sequential(
            nn.Conv1d(512, feature_dim, kernel_size=1, bias=False),
            nn.GroupNorm(32, feature_dim),
            nn.LeakyReLU(negative_slope=0.2)
        )

    def forward(self, x):
        # x: (B, N, C) -> Need (B, C, N)
        x = x.transpose(1, 2)

        # 1. EdgeConv Layers (The "Graph" part)
        # We max-pool over the 'k' neighbors to get the strongest local feature
        x1 = self.conv1(get_graph_feature(x, k=self.k)).max(dim=-1, keepdim=False)[0]
        x2 = self.conv2(get_graph_feature(x1, k=self.k)).max(dim=-1, keepdim=False)[0]
        x3 = self.conv3(get_graph_feature(x2, k=self.k)).max(dim=-1, keepdim=False)[0]
        x4 = self.conv4(get_graph_feature(x3, k=self.k)).max(dim=-1, keepdim=False)[0]

        # 2. Concatenate Multi-Scale Features
        # This keeps both low-level detail and high-level structure
        x = torch.cat((x1, x2, x3, x4), dim=1)

        # 3. Final MLP to merge everything
        x = self.conv5(x)  # (B, feature_dim, N)

        # 4. Global Max Pool
        x = x.max(dim=-1, keepdim=False)[0]  # (B, feature_dim)
        return x
