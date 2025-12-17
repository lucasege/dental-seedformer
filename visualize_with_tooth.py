"""
Visualize scene and missing tooth together with the Rotate 90° X transformation,
and check for scaling/coordinate system mismatches.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Load data
X_trn = np.load('X_trn.npy')
Y_trn = np.load('Y_trn.npy')

def apply_rotate_90_X(coords):
    """Apply Rotate 90° X transformation: (X, -Z, Y)"""
    transformed = coords.copy()
    # Rotate 90° around X: new_y = -old_z, new_z = old_y
    transformed[:, [1, 2]] = coords[:, [2, 1]]
    transformed[:, 1] *= -1  # -Z becomes Y
    return transformed

def check_scaling(X_coords, Y_coords):
    """Check if X and Y have different scales"""
    print("\n=== Scaling Analysis ===")
    
    # Calculate spans for each axis
    X_spans = [X_coords[:, i].max() - X_coords[:, i].min() for i in range(3)]
    Y_spans = [Y_coords[:, i].max() - Y_coords[:, i].min() for i in range(3)]
    
    print("Original coordinate spans:")
    for i, axis in enumerate(['X', 'Y', 'Z']):
        print(f"  {axis} axis:")
        print(f"    Scene (X): {X_spans[i]:.2f}")
        print(f"    Tooth (Y): {Y_spans[i]:.2f}")
        if X_spans[i] > 0:
            ratio = Y_spans[i] / X_spans[i]
            print(f"    Ratio (Y/X): {ratio:.3f}")
    
    # Check point cloud density (points per unit volume)
    X_volume = np.prod(X_spans)
    Y_volume = np.prod(Y_spans)
    X_density = len(X_coords) / X_volume if X_volume > 0 else 0
    Y_density = len(Y_coords) / Y_volume if Y_volume > 0 else 0
    
    print(f"\nPoint cloud densities:")
    print(f"  Scene (X): {X_density:.2f} points per unit volume")
    print(f"  Tooth (Y): {Y_density:.2f} points per unit volume")
    if X_density > 0:
        print(f"  Ratio (Y/X): {Y_density / X_density:.3f}")
    
    # Check average distance between points (using numpy only)
    try:
        from scipy.spatial.distance import pdist
        X_distances = pdist(X_coords[:100])  # Sample to avoid memory issues
        Y_distances = pdist(Y_coords[:100])
        X_avg_dist = np.mean(X_distances)
        Y_avg_dist = np.mean(Y_distances)
        
        print(f"\nAverage inter-point distances (sample of 100 points):")
        print(f"  Scene (X): {X_avg_dist:.4f}")
        print(f"  Tooth (Y): {Y_avg_dist:.4f}")
        if X_avg_dist > 0:
            print(f"  Ratio (Y/X): {Y_avg_dist / X_avg_dist:.3f}")
    except ImportError:
        # Fallback: compute manually for small sample
        X_sample = X_coords[:50]
        Y_sample = Y_coords[:50]
        X_dists = []
        Y_dists = []
        for i in range(len(X_sample)):
            for j in range(i+1, len(X_sample)):
                X_dists.append(np.linalg.norm(X_sample[i] - X_sample[j]))
                Y_dists.append(np.linalg.norm(Y_sample[i] - Y_sample[j]))
        X_avg_dist = np.mean(X_dists) if X_dists else 0
        Y_avg_dist = np.mean(Y_dists) if Y_dists else 0
        
        print(f"\nAverage inter-point distances (sample of 50 points):")
        print(f"  Scene (X): {X_avg_dist:.4f}")
        print(f"  Tooth (Y): {Y_avg_dist:.4f}")
        if X_avg_dist > 0:
            print(f"  Ratio (Y/X): {Y_avg_dist / X_avg_dist:.3f}")

def visualize_with_tooth(X_sample, Y_sample, sample_idx=0):
    """Visualize scene and tooth together with Rotate 90° X transformation"""
    fig = plt.figure(figsize=(20, 10))
    
    # Apply transformation
    X_coords_orig = X_sample[:, :3]
    Y_coords_orig = Y_sample[:, :3]
    
    X_coords = apply_rotate_90_X(X_coords_orig)
    Y_coords = apply_rotate_90_X(Y_coords_orig)
    
    # Different views to try
    views = [
        (30, 45, 'Oblique View 1'),
        (0, 0, 'Front View'),
        (90, 0, 'Top View'),
        (0, 90, 'Side View'),
        (30, -45, 'Oblique View 2'),
        (60, 30, 'Oblique View 3'),
    ]
    
    for i, (elev, azim, title) in enumerate(views):
        ax = fig.add_subplot(2, 3, i+1, projection='3d')
        
        # Plot scene
        ax.scatter(X_coords[:, 0], X_coords[:, 1], X_coords[:, 2],
                  c='lightblue', s=0.5, alpha=0.4, label='Scene')
        
        # Plot tooth
        ax.scatter(Y_coords[:, 0], Y_coords[:, 1], Y_coords[:, 2],
                  c='red', s=2, alpha=0.8, label='Missing Tooth')
        
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(title)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.legend()
        
        # Set equal aspect ratio
        all_coords = np.vstack([X_coords, Y_coords])
        max_range = np.array([all_coords[:, 0].max()-all_coords[:, 0].min(),
                             all_coords[:, 1].max()-all_coords[:, 1].min(),
                             all_coords[:, 2].max()-all_coords[:, 2].min()]).max() / 2.0
        mid_x = (all_coords[:, 0].max()+all_coords[:, 0].min()) * 0.5
        mid_y = (all_coords[:, 1].max()+all_coords[:, 1].min()) * 0.5
        mid_z = (all_coords[:, 2].max()+all_coords[:, 2].min()) * 0.5
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    plt.tight_layout()
    plt.savefig(f'sample_{sample_idx}_with_tooth_rotate90X.png', dpi=150, bbox_inches='tight')
    print(f"Saved sample_{sample_idx}_with_tooth_rotate90X.png")
    plt.close()

def visualize_with_scaling_options(X_sample, Y_sample, sample_idx=0):
    """Try different scaling factors for the tooth"""
    fig = plt.figure(figsize=(20, 10))
    
    # Apply transformation
    X_coords_orig = X_sample[:, :3]
    Y_coords_orig = Y_sample[:, :3]
    
    X_coords = apply_rotate_90_X(X_coords_orig)
    Y_coords = apply_rotate_90_X(Y_coords_orig)
    
    # Calculate centers
    X_center = X_coords.mean(axis=0)
    Y_center = Y_coords.mean(axis=0)
    
    # Center both at origin for scaling
    X_centered = X_coords - X_center
    Y_centered = Y_coords - Y_center
    
    # Try different scaling factors
    scales = [0.5, 0.7, 0.8, 0.9, 1.0, 1.1]
    
    for i, scale in enumerate(scales):
        ax = fig.add_subplot(2, 3, i+1, projection='3d')
        
        # Plot scene
        ax.scatter(X_coords[:, 0], X_coords[:, 1], X_coords[:, 2],
                  c='lightblue', s=0.5, alpha=0.4, label='Scene')
        
        # Scale and translate tooth
        Y_scaled = Y_centered * scale + X_center  # Scale and place at scene center
        
        ax.scatter(Y_scaled[:, 0], Y_scaled[:, 1], Y_scaled[:, 2],
                  c='red', s=2, alpha=0.8, label=f'Tooth (scale={scale})')
        
        ax.view_init(elev=30, azim=45)
        ax.set_title(f'Scale Factor: {scale}')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.legend()
        
        # Set equal aspect ratio
        all_coords = np.vstack([X_coords, Y_scaled])
        max_range = np.array([all_coords[:, 0].max()-all_coords[:, 0].min(),
                             all_coords[:, 1].max()-all_coords[:, 1].min(),
                             all_coords[:, 2].max()-all_coords[:, 2].min()]).max() / 2.0
        mid_x = (all_coords[:, 0].max()+all_coords[:, 0].min()) * 0.5
        mid_y = (all_coords[:, 1].max()+all_coords[:, 1].min()) * 0.5
        mid_z = (all_coords[:, 2].max()+all_coords[:, 2].min()) * 0.5
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    plt.tight_layout()
    plt.savefig(f'sample_{sample_idx}_scaling_options.png', dpi=150, bbox_inches='tight')
    print(f"Saved sample_{sample_idx}_scaling_options.png")
    plt.close()

# Analyze
print("=== Analyzing Scaling Differences ===")
check_scaling(X_trn[0, :, :3], Y_trn[0, :, :3])

print("\n=== Visualizing with Rotate 90° X Transformation ===")
visualize_with_tooth(X_trn[0], Y_trn[0], sample_idx=0)

print("\n=== Trying Different Scaling Factors ===")
visualize_with_scaling_options(X_trn[0], Y_trn[0], sample_idx=0)

print("\nDone! Check the images:")
print("  - sample_0_with_tooth_rotate90X.png: Scene + tooth with Rotate 90° X")
print("  - sample_0_scaling_options.png: Different scaling factors for the tooth")
print("\nWhich scaling factor looks right? Or does the original size work?")

