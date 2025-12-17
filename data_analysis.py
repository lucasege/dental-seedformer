"""
Dental Crown Point Cloud Dataset Analysis

Dataset Description:
====================
This dataset contains 3D point cloud data for dental crown reconstruction.

X (Input): 
- Shape: (1343, 4096, 6)
- Represents 1343 scenes of dental point clouds WITH a missing tooth
- Each scene contains 4096 points
- Each point has 6 features:
  * [x, y, z]: 3D coordinates (likely in millimeters)
  * [nx, ny, nz]: Surface normal vector (normalized, unit length)

Y (Target):
- Shape: (1343, 2048, 6)
- Represents the MISSING TOOTH point cloud that should be reconstructed
- Each missing tooth has 2048 points
- Same feature structure as X: [x, y, z, nx, ny, nz]

Data Characteristics:
- Data type: float16 (memory efficient, but lower precision)
- Coordinate range: approximately -64 to 55 mm
- Normal vectors: normalized to unit length (values between -1 and 1)
- Training/Validation split: Both X and Y have separate train/val files

Task: Point Cloud Completion/Reconstruction
The goal is to predict the missing tooth (Y) given the incomplete scene (X).
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Load the data
print("Loading data...")
X_trn = np.load('X_trn.npy')
X_val = np.load('X_val.npy')
Y_trn = np.load('Y_trn.npy')
Y_val = np.load('Y_val.npy')

print(f"\nDataset Shapes:")
print(f"X_trn: {X_trn.shape}")
print(f"X_val: {X_val.shape}")
print(f"Y_trn: {Y_trn.shape}")
print(f"Y_val: {Y_val.shape}")

# Basic statistics
print(f"\n=== Data Statistics ===")
print(f"X_trn - Coordinates range: [{X_trn[:, :, :3].min():.2f}, {X_trn[:, :, :3].max():.2f}]")
print(f"X_trn - Normals range: [{X_trn[:, :, 3:].min():.2f}, {X_trn[:, :, 3:].max():.2f}]")
print(f"Y_trn - Coordinates range: [{Y_trn[:, :, :3].min():.2f}, {Y_trn[:, :, :3].max():.2f}]")
print(f"Y_trn - Normals range: [{Y_trn[:, :, 3:].min():.2f}, {Y_trn[:, :, 3:].max():.2f}]")

# Check normal vector lengths (should be ~1.0 if normalized)
normal_lengths_X = np.linalg.norm(X_trn[:, :, 3:], axis=2)
normal_lengths_Y = np.linalg.norm(Y_trn[:, :, 3:], axis=2)
print(f"\nNormal vector lengths:")
print(f"X_trn - Mean: {normal_lengths_X.mean():.4f}, Std: {normal_lengths_X.std():.4f}")
print(f"Y_trn - Mean: {normal_lengths_Y.mean():.4f}, Std: {normal_lengths_Y.std():.4f}")

# Visualize a sample
def visualize_sample(X_sample, Y_sample, sample_idx=0):
    """Visualize a single sample: incomplete scene and missing tooth"""
    fig = plt.figure(figsize=(15, 5))
    
    # Plot incomplete scene (X)
    ax1 = fig.add_subplot(131, projection='3d')
    points_X = X_sample[:, :3]
    ax1.scatter(points_X[:, 0], points_X[:, 1], points_X[:, 2], 
                c=points_X[:, 2], cmap='viridis', s=1, alpha=0.6)
    ax1.set_title(f'Sample {sample_idx}: Incomplete Scene (X)\n{len(points_X)} points')
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    
    # Plot missing tooth (Y)
    ax2 = fig.add_subplot(132, projection='3d')
    points_Y = Y_sample[:, :3]
    ax2.scatter(points_Y[:, 0], points_Y[:, 1], points_Y[:, 2],
                c=points_Y[:, 2], cmap='plasma', s=2, alpha=0.8)
    ax2.set_title(f'Missing Tooth (Y)\n{len(points_Y)} points')
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Z')
    
    # Plot combined (reconstructed scene)
    ax3 = fig.add_subplot(133, projection='3d')
    ax3.scatter(points_X[:, 0], points_X[:, 1], points_X[:, 2],
                c='lightblue', s=1, alpha=0.3, label='Scene')
    ax3.scatter(points_Y[:, 0], points_Y[:, 1], points_Y[:, 2],
                c='red', s=2, alpha=0.8, label='Missing Tooth')
    ax3.set_title('Combined Scene')
    ax3.set_xlabel('X')
    ax3.set_ylabel('Y')
    ax3.set_zlabel('Z')
    ax3.legend()
    
    plt.tight_layout()
    plt.savefig(f'sample_{sample_idx}_visualization.png', dpi=150, bbox_inches='tight')
    print(f"\nVisualization saved as 'sample_{sample_idx}_visualization.png'")
    plt.close()

# Visualize first sample
print("\n=== Visualizing Sample 0 ===")
visualize_sample(X_trn[0], Y_trn[0], sample_idx=0)

# Check spatial relationship between X and Y
print("\n=== Spatial Relationship Analysis ===")
sample_idx = 0
X_coords = X_trn[sample_idx, :, :3]
Y_coords = Y_trn[sample_idx, :, :3]

X_center = X_coords.mean(axis=0)
Y_center = Y_coords.mean(axis=0)
distance = np.linalg.norm(X_center - Y_center)

print(f"Sample {sample_idx}:")
print(f"  X center: {X_center}")
print(f"  Y center: {Y_center}")
print(f"  Distance between centers: {distance:.2f} mm")

# Check if Y is a subset of X (it shouldn't be, but let's verify)
print("\n=== Data Validation ===")
print("Checking if missing tooth points overlap with scene points...")
# For a few samples, check if Y points are close to X points
for i in range(min(5, len(X_trn))):
    X_coords = X_trn[i, :, :3]
    Y_coords = Y_trn[i, :, :3]
    
    # Find minimum distance from each Y point to any X point
    from scipy.spatial.distance import cdist
    distances = cdist(Y_coords, X_coords)
    min_distances = distances.min(axis=1)
    print(f"  Sample {i}: Min distance from Y to X = {min_distances.mean():.2f} mm (mean)")

print("\n=== Processing Recommendations ===")
print("""
1. DATA PREPROCESSING:
   - Normalize coordinates (zero-mean, unit variance or scale to [-1, 1])
   - Consider converting float16 to float32 for better precision during training
   - Normal vectors are already normalized, but verify they're unit length

2. MODEL ARCHITECTURE OPTIONS:
   - PointNet/PointNet++: For point cloud processing
   - PCN (Point Completion Network): Specifically for point cloud completion
   - FoldingNet: For generating point clouds
   - Transformer-based models: For sequence-to-sequence point generation
   - Graph Neural Networks: To model point relationships

3. LOSS FUNCTURES:
   - Chamfer Distance: Measures distance between predicted and ground truth point clouds
   - Earth Mover's Distance (EMD): More accurate but computationally expensive
   - L2 distance on point coordinates
   - Normal vector loss (if surface quality matters)

4. DATA AUGMENTATION:
   - Random rotation around vertical axis
   - Random translation
   - Random scaling (if appropriate for dental data)
   - Point cloud subsampling/upsampling

5. TRAINING CONSIDERATIONS:
   - Handle variable point cloud sizes (4096 -> 2048)
   - Consider using FPS (Farthest Point Sampling) for consistent point selection
   - Batch size should account for memory usage (point clouds are memory-intensive)
""")

