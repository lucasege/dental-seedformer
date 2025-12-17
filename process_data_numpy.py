"""
Starter Script for Processing Dental Crown Point Cloud Data (NumPy version)

This script demonstrates how to:
1. Load and preprocess the point cloud data
2. Prepare data for training
3. Basic data processing utilities
"""

import numpy as np
from typing import Tuple, Optional

class DentalCrownDataProcessor:
    """
    Data processor for dental crown point cloud completion task.
    
    X: Incomplete scenes (4096 points)
    Y: Missing tooth point clouds (2048 points)
    """
    
    def __init__(
        self,
        normalize: bool = True,
        dtype: str = 'float32'
    ):
        """
        Args:
            normalize: Whether to normalize coordinates to zero-mean, unit-variance
            dtype: Data type to use ('float32' or 'float16')
        """
        self.normalize = normalize
        self.dtype = dtype
        self.coord_mean = None
        self.coord_std = None
    
    def load_data(
        self,
        X_path: str,
        Y_path: str
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Load and preprocess data"""
        # Load data
        X = np.load(X_path).astype(self.dtype)
        Y = np.load(Y_path).astype(self.dtype)
        
        # Compute normalization statistics
        if self.normalize:
            self.coord_mean = X[:, :, :3].mean()
            self.coord_std = X[:, :, :3].std()
            print(f"Normalization stats - Mean: {self.coord_mean:.2f}, Std: {self.coord_std:.2f}")
            
            # Normalize coordinates (not normals)
            X[:, :, :3] = (X[:, :, :3] - self.coord_mean) / self.coord_std
            Y[:, :, :3] = (Y[:, :, :3] - self.coord_mean) / self.coord_std
        else:
            print("Normalization disabled - using raw coordinates")
        
        return X, Y
    
    def augment_sample(
        self,
        X: np.ndarray,
        Y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Apply random augmentation to point clouds"""
        X = X.copy()
        Y = Y.copy()
        
        # Random rotation around Z-axis (vertical)
        angle = np.random.uniform(0, 2 * np.pi)
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        rotation_matrix = np.array([
            [cos_a, -sin_a, 0],
            [sin_a, cos_a, 0],
            [0, 0, 1]
        ])
        
        # Apply rotation to coordinates
        X[:, :3] = X[:, :3] @ rotation_matrix.T
        Y[:, :3] = Y[:, :3] @ rotation_matrix.T
        
        # Rotate normals
        X[:, 3:6] = X[:, 3:6] @ rotation_matrix.T
        Y[:, 3:6] = Y[:, 3:6] @ rotation_matrix.T
        
        # Random translation (small)
        translation = np.random.uniform(-0.1, 0.1, size=(1, 3))
        X[:, :3] += translation
        Y[:, :3] += translation
        
        # Random scaling (slight)
        scale = np.random.uniform(0.95, 1.05)
        X[:, :3] *= scale
        Y[:, :3] *= scale
        
        return X, Y


def chamfer_distance(pred: np.ndarray, target: np.ndarray) -> float:
    """
    Compute Chamfer Distance between two point clouds.
    
    Args:
        pred: Predicted point cloud (N, 3)
        target: Target point cloud (M, 3)
    
    Returns:
        Chamfer distance (scalar)
    """
    # Compute pairwise distances
    # Using broadcasting: (N, 1, 3) - (1, M, 3) = (N, M, 3)
    diff = pred[:, None, :] - target[None, :, :]  # (N, M, 3)
    dist_matrix = np.sqrt((diff ** 2).sum(axis=2))  # (N, M)
    
    # Distance from pred to target
    dist_pred_to_target = dist_matrix.min(axis=1)  # (N,)
    
    # Distance from target to pred
    dist_target_to_pred = dist_matrix.min(axis=0)  # (M,)
    
    # Chamfer distance
    chamfer = dist_pred_to_target.mean() + dist_target_to_pred.mean()
    
    return chamfer


def farthest_point_sampling(points: np.ndarray, n_samples: int) -> np.ndarray:
    """
    Farthest Point Sampling (FPS) for downsampling point clouds.
    
    Args:
        points: Point cloud (N, 3)
        n_samples: Number of points to sample
    
    Returns:
        Indices of sampled points
    """
    N = len(points)
    if n_samples >= N:
        return np.arange(N)
    
    # Initialize
    sampled_indices = np.zeros(n_samples, dtype=np.int64)
    distances = np.ones(N) * np.inf
    farthest_idx = 0
    
    for i in range(n_samples):
        sampled_indices[i] = farthest_idx
        
        # Compute distances from farthest point to all points
        point = points[farthest_idx]
        dists = np.sqrt(((points - point) ** 2).sum(axis=1))
        
        # Update minimum distances
        distances = np.minimum(distances, dists)
        
        # Find next farthest point
        farthest_idx = np.argmax(distances)
    
    return sampled_indices


# Example usage
if __name__ == "__main__":
    print("=== Processing Dental Crown Data ===\n")
    
    # Initialize processor
    processor = DentalCrownDataProcessor(normalize=True, dtype='float32')
    
    # Load training data
    print("Loading training data...")
    X_trn, Y_trn = processor.load_data('X_trn.npy', 'Y_trn.npy')
    print(f"X_trn shape: {X_trn.shape}")
    print(f"Y_trn shape: {Y_trn.shape}")
    
    # Load validation data
    print("\nLoading validation data...")
    X_val, Y_val = processor.load_data('X_val.npy', 'Y_val.npy')
    print(f"X_val shape: {X_val.shape}")
    print(f"Y_val shape: {Y_val.shape}")
    
    # Test data augmentation
    print("\n=== Testing Data Augmentation ===")
    X_sample = X_trn[0]
    Y_sample = Y_trn[0]
    X_aug, Y_aug = processor.augment_sample(X_sample, Y_sample)
    print(f"Original X center: {X_sample[:, :3].mean(axis=0)}")
    print(f"Augmented X center: {X_aug[:, :3].mean(axis=0)}")
    
    # Test Chamfer distance
    print("\n=== Testing Chamfer Distance ===")
    X_coords = X_trn[0, :, :3]
    Y_coords = Y_trn[0, :, :3]
    chamfer_dist = chamfer_distance(X_coords, Y_coords)
    print(f"Chamfer distance (X to Y): {chamfer_dist:.4f}")
    
    # Test FPS
    print("\n=== Testing Farthest Point Sampling ===")
    # Downsample X from 4096 to 2048 points
    X_coords = X_trn[0, :, :3]
    fps_indices = farthest_point_sampling(X_coords, n_samples=2048)
    X_downsampled = X_trn[0, fps_indices]
    print(f"Downsampled X shape: {X_downsampled.shape}")
    
    print("\n=== Data Processing Successful! ===")
    print("\nNext steps:")
    print("1. Install PyTorch: pip install torch")
    print("2. Design your model architecture (PointNet, PCN, etc.)")
    print("3. Set up training loop with Chamfer Distance or EMD loss")
    print("4. Train and validate your model")
    print("5. Evaluate on test set and visualize results")

