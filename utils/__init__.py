"""
Utility functions for dental crown generation.

- point_cloud: FPS sampling and point indexing
- visualization: 3D visualization with Open3D
- metrics: Point cloud quality metrics
"""

from .point_cloud import farthest_point_sample, index_points
from .visualization import visualize_dental_pro
from .metrics import compute_spacing_metrics, expected_uniform_spacing

__all__ = [
    'farthest_point_sample',
    'index_points',
    'visualize_dental_pro',
    'compute_spacing_metrics',
    'expected_uniform_spacing',
]
