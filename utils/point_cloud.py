"""
Point Cloud Utilities

Farthest Point Sampling (FPS) and point indexing operations.
"""

import torch


def farthest_point_sample(xyz, npoint):
    """
    Farthest Point Sampling for point cloud downsampling.

    Iteratively selects points that are farthest from the already selected set,
    ensuring good coverage of the point cloud geometry.

    Args:
        xyz: Point cloud data (B, N, 3)
        npoint: Number of points to sample

    Returns:
        centroids: Sampled point indices (B, npoint)
    """
    device = xyz.device
    B, N, C = xyz.shape

    # Initialize centroids and distance cache
    centroids = torch.zeros(B, npoint, dtype=torch.long).to(device)
    distance = torch.ones(B, N).to(device) * 1e10

    # Randomly pick the first point
    farthest = torch.randint(0, N, (B,), dtype=torch.long).to(device)

    batch_indices = torch.arange(B, dtype=torch.long).to(device)

    for i in range(npoint):
        centroids[:, i] = farthest

        # Get the current farthest point's coordinates
        centroid = xyz[batch_indices, farthest, :].view(B, 1, 3)

        # Calculate dist from this new centroid to ALL other points
        dist = torch.sum((xyz - centroid) ** 2, -1)

        # Update the distance cache:
        # For every point, is the NEW centroid closer than the closest one we've seen so far?
        mask = dist < distance
        distance[mask] = dist[mask]

        # Pick the point that is farthest from ALL currently selected centroids
        farthest = torch.max(distance, -1)[1]

    return centroids


def index_points(points, idx):
    """
    Index into point cloud using given indices.

    Args:
        points: Input points data (B, N, C)
        idx: Sample index data (B, S)

    Returns:
        new_points: Indexed points data (B, S, C)
    """
    device = points.device
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, dtype=torch.long).to(device).view(view_shape).repeat(repeat_shape)
    new_points = points[batch_indices, idx, :]
    return new_points
