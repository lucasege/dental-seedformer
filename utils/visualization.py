"""
3D Visualization Utilities

Interactive visualization for dental point clouds using Open3D.
"""

import open3d as o3d
import torch


def visualize_dental_pro(X, Y, sample_idx=0, paint_color=[1.0, 0.706, 0.0]):
    """
    Interactive 3D viewer for dental point clouds.

    Displays jaw context in grey and target/predicted tooth in gold (or custom color).

    Args:
        X: Jaw/context point cloud (B, N, 6) - XYZ + normals
        Y: Tooth point cloud (B, M, 3 or 6) - XYZ (+ optional normals)
        sample_idx: Which sample to visualize (default: 0)
        paint_color: RGB color for the tooth (default: gold)

    Controls:
        - Mouse drag: Rotate view
        - Scroll: Zoom
        - Press 'N': Toggle normal visualization
    """
    if torch.is_tensor(X):
        X = X.cpu().numpy()
    if torch.is_tensor(Y):
        Y = Y.cpu().numpy()

    # Get sample
    x_sample = X[sample_idx]
    y_sample = Y[sample_idx]

    # Create Context Cloud (The Jaw)
    pcd_jaw = o3d.geometry.PointCloud()
    pcd_jaw.points = o3d.utility.Vector3dVector(x_sample[:, :3])
    pcd_jaw.normals = o3d.utility.Vector3dVector(x_sample[:, 3:6])
    pcd_jaw.paint_uniform_color([0.7, 0.7, 0.7])  # Grey

    # Create Target Cloud (The Tooth)
    pcd_tooth = o3d.geometry.PointCloud()
    pcd_tooth.points = o3d.utility.Vector3dVector(y_sample[:, :3])

    # Check if Y has normals
    has_normals = y_sample.shape[1] >= 6
    if has_normals:
        pcd_tooth.normals = o3d.utility.Vector3dVector(y_sample[:, 3:6])
    else:
        # Estimate normals for visualization
        pcd_tooth.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30)
        )

    pcd_tooth.paint_uniform_color(paint_color)

    # Visualize
    o3d.visualization.draw_geometries(
        [pcd_jaw, pcd_tooth],
        window_name="Dental Point Cloud",
        width=800,
        height=600
    )
