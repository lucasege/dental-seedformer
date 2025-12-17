"""
Improved visualization with multiple viewing angles and coordinate system checks
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Load data
X_trn = np.load('X_trn.npy')
Y_trn = np.load('Y_trn.npy')

def visualize_multiple_views(X_sample, Y_sample, sample_idx=0):
    """Visualize from multiple angles to understand the structure"""
    fig = plt.figure(figsize=(20, 12))
    
    X_coords = X_sample[:, :3]
    Y_coords = Y_sample[:, :3]
    
    # Different viewing angles
    views = [
        (30, 45, 'Oblique View'),
        (0, 0, 'Front View (looking along Z)'),
        (90, 0, 'Top View (looking down Y)'),
        (0, 90, 'Side View (looking along X)'),
        (30, -45, 'Oblique View 2'),
        (60, 30, 'Oblique View 3')
    ]
    
    for i, (elev, azim, title) in enumerate(views):
        ax = fig.add_subplot(2, 3, i+1, projection='3d')
        
        # Plot scene points
        ax.scatter(X_coords[:, 0], X_coords[:, 1], X_coords[:, 2],
                  c='lightblue', s=0.5, alpha=0.4, label='Scene')
        
        # Plot missing tooth
        ax.scatter(Y_coords[:, 0], Y_coords[:, 1], Y_coords[:, 2],
                  c='red', s=1, alpha=0.8, label='Missing Tooth')
        
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(title)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.legend(fontsize=8)
    
    plt.tight_layout()
    plt.savefig(f'sample_{sample_idx}_multiple_views.png', dpi=150, bbox_inches='tight')
    print(f"Saved sample_{sample_idx}_multiple_views.png")
    plt.close()

def check_coordinate_distribution(X_sample, Y_sample):
    """Check if coordinates are distributed in a way that suggests a coordinate issue"""
    X_coords = X_sample[:, :3]
    Y_coords = Y_sample[:, :3]
    
    print("\n=== Coordinate Distribution Analysis ===")
    print("X (Scene) coordinate ranges:")
    for i, axis in enumerate(['X', 'Y', 'Z']):
        print(f"  {axis}: [{X_coords[:, i].min():.2f}, {X_coords[:, i].max():.2f}] "
              f"(span: {X_coords[:, i].max() - X_coords[:, i].min():.2f})")
    
    print("\nY (Tooth) coordinate ranges:")
    for i, axis in enumerate(['X', 'Y', 'Z']):
        print(f"  {axis}: [{Y_coords[:, i].min():.2f}, {Y_coords[:, i].max():.2f}] "
              f"(span: {Y_coords[:, i].max() - Y_coords[:, i].min():.2f})")
    
    # Check if there's symmetry that might indicate a coordinate issue
    X_center = X_coords.mean(axis=0)
    Y_center = Y_coords.mean(axis=0)
    
    print(f"\nCenters:")
    print(f"  X center: {X_center}")
    print(f"  Y center: {Y_center}")
    print(f"  Distance: {np.linalg.norm(X_center - Y_center):.2f}")
    
    # Check for potential coordinate system issues
    # If Y values are symmetric around 0, might indicate a coordinate issue
    print(f"\nY-axis symmetry check:")
    print(f"  X Y-values: {X_coords[:, 1].min():.2f} to {X_coords[:, 1].max():.2f}")
    print(f"  Y Y-values: {Y_coords[:, 1].min():.2f} to {Y_coords[:, 1].max():.2f}")
    
    if abs(X_coords[:, 1].min() + X_coords[:, 1].max()) < 1.0:
        print("  ⚠️  X appears symmetric around Y=0 - might indicate coordinate issue")
    if abs(Y_coords[:, 1].min() + Y_coords[:, 1].max()) < 1.0:
        print("  ⚠️  Y appears symmetric around Y=0 - might indicate coordinate issue")

def try_coordinate_transforms(X_sample, Y_sample, sample_idx=0):
    """Try different coordinate transformations to see if data looks better"""
    fig = plt.figure(figsize=(20, 5))
    
    X_coords = X_sample[:, :3]
    Y_coords = Y_sample[:, :3]
    
    # Original
    ax1 = fig.add_subplot(141, projection='3d')
    ax1.scatter(X_coords[:, 0], X_coords[:, 1], X_coords[:, 2],
               c='lightblue', s=0.5, alpha=0.4)
    ax1.scatter(Y_coords[:, 0], Y_coords[:, 1], Y_coords[:, 2],
               c='red', s=1, alpha=0.8)
    ax1.view_init(30, 45)
    ax1.set_title('Original (X, Y, Z)')
    
    # Swap Y and Z
    ax2 = fig.add_subplot(142, projection='3d')
    ax2.scatter(X_coords[:, 0], X_coords[:, 2], X_coords[:, 1],
               c='lightblue', s=0.5, alpha=0.4)
    ax2.scatter(Y_coords[:, 0], Y_coords[:, 2], Y_coords[:, 1],
               c='red', s=1, alpha=0.8)
    ax2.view_init(30, 45)
    ax2.set_title('Swap Y↔Z (X, Z, Y)')
    
    # Swap X and Y
    ax3 = fig.add_subplot(143, projection='3d')
    ax3.scatter(X_coords[:, 1], X_coords[:, 0], X_coords[:, 2],
               c='lightblue', s=0.5, alpha=0.4)
    ax3.scatter(Y_coords[:, 1], Y_coords[:, 0], Y_coords[:, 2],
               c='red', s=1, alpha=0.8)
    ax3.view_init(30, 45)
    ax3.set_title('Swap X↔Y (Y, X, Z)')
    
    # Rotate 90 degrees around Z
    ax4 = fig.add_subplot(144, projection='3d')
    # Rotate: new_x = -old_y, new_y = old_x
    X_rot = X_coords.copy()
    X_rot[:, [0, 1]] = X_coords[:, [1, 0]]
    X_rot[:, 0] *= -1
    Y_rot = Y_coords.copy()
    Y_rot[:, [0, 1]] = Y_coords[:, [1, 0]]
    Y_rot[:, 0] *= -1
    ax4.scatter(X_rot[:, 0], X_rot[:, 1], X_rot[:, 2],
               c='lightblue', s=0.5, alpha=0.4)
    ax4.scatter(Y_rot[:, 0], Y_rot[:, 1], Y_rot[:, 2],
               c='red', s=1, alpha=0.8)
    ax4.view_init(30, 45)
    ax4.set_title('Rotated 90° around Z')
    
    plt.tight_layout()
    plt.savefig(f'sample_{sample_idx}_coordinate_transforms.png', dpi=150, bbox_inches='tight')
    print(f"Saved sample_{sample_idx}_coordinate_transforms.png")
    plt.close()

# Analyze and visualize
print("=== Analyzing Sample 0 ===")
check_coordinate_distribution(X_trn[0], Y_trn[0])

print("\n=== Creating Multiple View Visualizations ===")
visualize_multiple_views(X_trn[0], Y_trn[0], sample_idx=0)

print("\n=== Trying Coordinate Transformations ===")
try_coordinate_transforms(X_trn[0], Y_trn[0], sample_idx=0)

print("\nDone! Check the generated images to see which view looks most like teeth.")

