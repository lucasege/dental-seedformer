"""
Explore the incomplete scene (X) only, with different coordinate transformations
to find the correct viewing angle/coordinate system.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Load data
X_trn = np.load('X_trn.npy')

def visualize_scene_transforms(X_sample, sample_idx=0):
    """Visualize scene with different coordinate transformations"""
    fig = plt.figure(figsize=(20, 15))
    
    X_coords = X_sample[:, :3]
    
    # Different coordinate transformations to try
    transforms = [
        # (name, x_col, y_col, z_col, description)
        ('Original (X, Y, Z)', 0, 1, 2, 'No transformation'),
        ('Swap Y↔Z (X, Z, Y)', 0, 2, 1, 'Y and Z swapped'),
        ('Swap X↔Y (Y, X, Z)', 1, 0, 2, 'X and Y swapped'),
        ('Swap X↔Z (Z, Y, X)', 2, 1, 0, 'X and Z swapped'),
        ('Rotate 90° Z (Y, -X, Z)', 1, 0, 2, '90° rotation around Z axis'),
        ('Rotate -90° Z (-Y, X, Z)', 1, 0, 2, '-90° rotation around Z axis'),
        ('Rotate 90° Y (Z, Y, -X)', 2, 1, 0, '90° rotation around Y axis'),
        ('Rotate 90° X (X, -Z, Y)', 0, 2, 1, '90° rotation around X axis'),
        ('All axes swapped (Z, X, Y)', 2, 0, 1, 'All axes permuted'),
    ]
    
    # Apply sign flips for rotations
    sign_flips = [
        (1, 1, 1),   # Original
        (1, 1, 1),   # Swap Y↔Z
        (1, 1, 1),   # Swap X↔Y
        (1, 1, 1),   # Swap X↔Z
        (1, -1, 1),  # Rotate 90° Z
        (-1, 1, 1),  # Rotate -90° Z
        (-1, 1, 1),  # Rotate 90° Y
        (1, -1, 1),  # Rotate 90° X
        (1, 1, 1),   # All axes swapped
    ]
    
    for i, ((name, x_idx, y_idx, z_idx, desc), (sx, sy, sz)) in enumerate(zip(transforms, sign_flips)):
        ax = fig.add_subplot(3, 3, i+1, projection='3d')
        
        # Extract and apply transformation
        x_vals = X_coords[:, x_idx] * sx
        y_vals = X_coords[:, y_idx] * sy
        z_vals = X_coords[:, z_idx] * sz
        
        # Color by Z coordinate for depth perception
        ax.scatter(x_vals, y_vals, z_vals,
                  c=z_vals, cmap='viridis', s=0.5, alpha=0.6)
        
        ax.view_init(elev=30, azim=45)
        ax.set_title(f'{name}\n{desc}', fontsize=9)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        
        # Set equal aspect ratio
        max_range = np.array([x_vals.max()-x_vals.min(),
                             y_vals.max()-y_vals.min(),
                             z_vals.max()-z_vals.min()]).max() / 2.0
        mid_x = (x_vals.max()+x_vals.min()) * 0.5
        mid_y = (y_vals.max()+y_vals.min()) * 0.5
        mid_z = (z_vals.max()+z_vals.min()) * 0.5
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    plt.tight_layout()
    plt.savefig(f'sample_{sample_idx}_scene_only_transforms.png', dpi=150, bbox_inches='tight')
    print(f"Saved sample_{sample_idx}_scene_only_transforms.png")
    plt.close()

def visualize_multiple_angles(X_sample, sample_idx=0):
    """Visualize scene from multiple viewing angles"""
    fig = plt.figure(figsize=(20, 12))
    
    X_coords = X_sample[:, :3]
    
    # Different viewing angles
    views = [
        (30, 45, 'Oblique View 1'),
        (0, 0, 'Front View (along Z)'),
        (90, 0, 'Top View (down Y)'),
        (0, 90, 'Side View (along X)'),
        (30, -45, 'Oblique View 2'),
        (60, 30, 'Oblique View 3'),
        (30, 135, 'Oblique View 4'),
        (0, 180, 'Back View'),
        (45, 45, 'Oblique View 5'),
    ]
    
    for i, (elev, azim, title) in enumerate(views):
        ax = fig.add_subplot(3, 3, i+1, projection='3d')
        
        # Color by Z coordinate
        ax.scatter(X_coords[:, 0], X_coords[:, 1], X_coords[:, 2],
                  c=X_coords[:, 2], cmap='viridis', s=0.5, alpha=0.6)
        
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(title)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        
        # Set equal aspect ratio
        max_range = np.array([X_coords[:, 0].max()-X_coords[:, 0].min(),
                             X_coords[:, 1].max()-X_coords[:, 1].min(),
                             X_coords[:, 2].max()-X_coords[:, 2].min()]).max() / 2.0
        mid_x = (X_coords[:, 0].max()+X_coords[:, 0].min()) * 0.5
        mid_y = (X_coords[:, 1].max()+X_coords[:, 1].min()) * 0.5
        mid_z = (X_coords[:, 2].max()+X_coords[:, 2].min()) * 0.5
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    plt.tight_layout()
    plt.savefig(f'sample_{sample_idx}_scene_only_angles.png', dpi=150, bbox_inches='tight')
    print(f"Saved sample_{sample_idx}_scene_only_angles.png")
    plt.close()

def print_coordinate_info(X_sample, sample_idx=0):
    """Print coordinate information"""
    X_coords = X_sample[:, :3]
    
    print(f"\n=== Sample {sample_idx} Coordinate Information ===")
    print("Coordinate ranges:")
    for i, axis in enumerate(['X', 'Y', 'Z']):
        print(f"  {axis}: [{X_coords[:, i].min():.2f}, {X_coords[:, i].max():.2f}] "
              f"(span: {X_coords[:, i].max() - X_coords[:, i].min():.2f})")
    
    print(f"\nCenter: {X_coords.mean(axis=0)}")
    print(f"Number of points: {len(X_coords)}")

# Analyze and visualize
print("=== Exploring Incomplete Scene (X) Only ===")
print_coordinate_info(X_trn[0], sample_idx=0)

print("\n=== Creating Coordinate Transformation Visualizations ===")
visualize_scene_transforms(X_trn[0], sample_idx=0)

print("\n=== Creating Multiple Angle Visualizations ===")
visualize_multiple_angles(X_trn[0], sample_idx=0)

print("\nDone! Check the generated images:")
print("  - sample_0_scene_only_transforms.png: Different coordinate transformations")
print("  - sample_0_scene_only_angles.png: Different viewing angles")
print("\nWhich one looks like teeth? Let me know and we can fix the coordinate system!")

