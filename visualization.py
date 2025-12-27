import open3d as o3d
import torch

def visualize_dental_pro(X, Y, sample_idx=0, paint_color=[1.0, 0.706, 0.0]):
    """
    Interactive 3D viewer.
    - Jaw (Context) = Grey
    - Missing Tooth (Target) = Gold
    """
    if torch.is_tensor(X): X = X.cpu().numpy()
    if torch.is_tensor(Y): Y = Y.cpu().numpy()

    # Get sample
    x_sample = X[sample_idx]
    y_sample = Y[sample_idx]

    # --- Create Context Cloud (The Jaw) ---
    pcd_jaw = o3d.geometry.PointCloud()
    pcd_jaw.points = o3d.utility.Vector3dVector(x_sample[:, :3])
    # Use the normals from your dataset!
    pcd_jaw.normals = o3d.utility.Vector3dVector(x_sample[:, 3:6])
    pcd_jaw.paint_uniform_color([0.7, 0.7, 0.7]) # Grey

    # --- Create Target Cloud (The Tooth) ---
    pcd_tooth = o3d.geometry.PointCloud()
    pcd_tooth.points = o3d.utility.Vector3dVector(y_sample[:, :3])

    # Check shape of Y
    # Y shape is likely (2025, 3) now
    has_normals = y_sample.shape[1] >= 6
    if has_normals:
        # If we have ground truth normals, use them
        pcd_tooth.normals = o3d.utility.Vector3dVector(y_sample[:, 3:6])
    else:
        # If model only predicts position, estimate normals for visualization
        # This looks at neighbors to figure out which way "up" is
        pcd_tooth.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30)
        )

    pcd_tooth.paint_uniform_color(paint_color)

    # --- Visualize ---
    # This opens a window. You can rotate with mouse, zoom with scroll.
    # Press 'N' in the window to see the point normals!
    o3d.visualization.draw_geometries([pcd_jaw, pcd_tooth], 
                                      window_name="Dental Point Cloud Check",
                                      width=800, height=600)
