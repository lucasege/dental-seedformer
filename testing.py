import matplotlib.pyplot as plt
import torch
from mpl_toolkits.mplot3d import Axes3D
import numpy as np


def visualize_dental_crown_matplotlib(X, Y, sample_idx=0):
    """
    X: (B, 4096, 6) tensor or numpy array
    Y: (B, 2048, 6) tensor or numpy array
    """
    # 1. Extract specific sample and convert to numpy
    if torch.is_tensor(X): X = X.cpu().numpy()
    if torch.is_tensor(Y): Y = Y.cpu().numpy()
    
    x_sample = X[sample_idx]
    y_sample = Y[sample_idx]

    # 2. Setup Plot
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')

    # 3. Plot Context (The Jaw) - Blue
    # We strip every 4th point (::4) to make the plot faster/clearer
    ax.scatter(x_sample[::4, 0], x_sample[::4, 1], x_sample[::4, 2], 
               c='lightblue', s=5, alpha=0.5, label='Context (Jaw)')

    # 4. Plot Target (The Missing Tooth) - Red
    ax.scatter(y_sample[:, 0], y_sample[:, 1], y_sample[:, 2], 
               c='darkred', s=15, alpha=1.0, label='Target (Tooth)')

    # 5. Make axes equal (Crucial for dental data!)
    # Without this, the tooth will look stretched
    max_range = np.array([x_sample[:, 0].max()-x_sample[:, 0].min(), 
                          x_sample[:, 1].max()-x_sample[:, 1].min(), 
                          x_sample[:, 2].max()-x_sample[:, 2].min()]).max() / 2.0

    mid_x = (x_sample[:, 0].max()+x_sample[:, 0].min()) * 0.5
    mid_y = (x_sample[:, 1].max()+x_sample[:, 1].min()) * 0.5
    mid_z = (x_sample[:, 2].max()+x_sample[:, 2].min()) * 0.5

    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)

    plt.legend()
    plt.show()

import open3d as o3d

def visualize_dental_pro(X, Y, sample_idx=0):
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
    pcd_tooth.normals = o3d.utility.Vector3dVector(y_sample[:, 3:6])
    pcd_tooth.paint_uniform_color([1.0, 0.706, 0.0]) # Gold

    # --- Visualize ---
    # This opens a window. You can rotate with mouse, zoom with scroll.
    # Press 'N' in the window to see the point normals!
    o3d.visualization.draw_geometries([pcd_jaw, pcd_tooth], 
                                      window_name="Dental Point Cloud Check",
                                      width=800, height=600)

if __name__ == "__main__":
    # Load data
    X_trn = np.load('X_trn.npy')
    Y_trn = np.load('Y_trn.npy')
    # Visualize first sample
    # visualize_dental_crown_matplotlib(X_trn, Y_trn, sample_idx=0)
    visualize_dental_pro(X_trn, Y_trn, sample_idx=1)