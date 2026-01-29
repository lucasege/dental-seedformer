"""
Point Cloud Quality Metrics

Used to measure how well the model generates evenly-distributed point clouds.
Target: CV (Coefficient of Variation) < 0.5 for good uniformity.
"""

import math
import torch


def compute_spacing_metrics(pred, k=20):
    """
    Compute point spacing quality metrics.

    Args:
        pred: Predicted point cloud tensor (B, N, 3) or (N, 3)
        k: Number of nearest neighbors to consider (default: 20)

    Returns:
        dict with:
            - mean_spacing: Average distance to k-NN neighbors
            - std_spacing: Standard deviation of k-NN distances
            - cv: Coefficient of variation (std/mean) - lower is better
            - min_dist: Minimum inter-point distance
            - max_dist: Maximum k-NN distance

    Interpretation:
        - CV < 0.3: Excellent uniformity
        - CV < 0.5: Good uniformity
        - CV > 0.7: Poor uniformity (clustered points)
    """
    # Handle both batched and unbatched input
    if pred.dim() == 2:
        pred = pred.unsqueeze(0)

    # Compute pairwise distances
    dist = torch.cdist(pred, pred, p=2)  # (B, N, N)

    # Get k nearest neighbors (excluding self-distance)
    k_dists, _ = torch.topk(dist, k + 1, dim=-1, largest=False)
    nearest_dists = k_dists[:, :, 1:]  # Drop self-distance (B, N, k)

    # Compute statistics
    mean_spacing = nearest_dists.mean()
    std_spacing = nearest_dists.std()
    cv = std_spacing / (mean_spacing + 1e-8)
    min_dist = nearest_dists.min()
    max_dist = nearest_dists.max()

    return {
        'mean_spacing': mean_spacing.item(),
        'std_spacing': std_spacing.item(),
        'cv': cv.item(),
        'min_dist': min_dist.item(),
        'max_dist': max_dist.item()
    }


def expected_uniform_spacing(num_points, radius=0.5):
    """
    Calculate expected spacing for uniformly distributed points on a sphere.

    Args:
        num_points: Number of points in the cloud
        radius: Approximate radius of the object (default: 0.5 for normalized tooth)

    Returns:
        Expected average spacing between neighboring points

    Formula: spacing = radius * sqrt(4*pi / num_points)
    """
    surface_area = 4 * math.pi * (radius ** 2)
    area_per_point = surface_area / num_points
    spacing = math.sqrt(area_per_point)
    return spacing
