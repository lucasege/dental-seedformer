"""
Starter Script for Processing Dental Crown Point Cloud Data

This script demonstrates how to:
1. Load and preprocess the point cloud data
2. Prepare data for training
3. Set up basic data loaders
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, Optional
import os

from tqdm import tqdm

from utils import farthest_point_sample, index_points

class DentalCrownDataset(Dataset):
    """
    Dataset class for dental crown point cloud completion task.
    
    X: Incomplete scenes (4096 points)
    Y: Missing tooth point clouds (2048 points)
    """
    
    def __init__(
        self,
        X_path: str,
        Y_path: str,
        seeds_path: str,
        normalize: bool = True,
        dtype: str = 'float32',
        augment: bool = False
    ):
        """
        Args:
            X_path: Path to X numpy file
            Y_path: Path to Y numpy file
            normalize: Whether to normalize coordinates to [-1, 1]
            dtype: Data type to use ('float32' or 'float16')
            augment: Whether to apply data augmentation
        """
        self.normalize = normalize
        self.augment = augment
        self.data = []
        X = np.load(X_path).astype(dtype)
        Y = np.load(Y_path).astype(dtype)
        seeds = np.load(seeds_path).astype(dtype)
        self.X = X
        self.Y = Y
        self.seeds = seeds
        
        # # Compute normalization statistics from training data
        # if normalize:
        #     # Use global statistics across all samples
        #     # self.coord_mean = X[:, :, :3].mean()
        #     # self.coord_std = X[:, :, :3].std()
        #     # Alternative: normalize per sample (uncomment if preferred)
        #     self.coord_mean = X[:, :, :3].mean(axis=(0, 1), keepdims=True)
        #     self.coord_std = X[:, :, :3].std(axis=(0, 1), keepdims=True)
            
        #     print(f"Normalization stats - Mean: {self.coord_mean:.2f}, Std: {self.coord_std:.2f}")
    
    def __len__(self) -> int:
        return len(self.X)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            X_sample: Incomplete scene (4096, 6)
            Y_sample: Missing tooth (2048, 6)
        """
        X_sample = self.X[idx].copy()
        Y_sample = self.Y[idx].copy()
        seeds_sample = self.seeds[idx].copy()
        # Can normalize if data is not already normalized
        # # Normalize coordinates (not normals)
        # if self.normalize:
        #     X_sample, Y_sample = align_scene_to_tooth(X_sample, Y_sample)
        #     # STEP 1: CENTER (Decision: Anchor to the Tooth)
        #     # We want the tooth to be the center of the universe.
        #     centroid = np.mean(Y_sample[:, :3], axis=0)
            
        #     # Apply centering to both
        #     X_centered = X_sample[:, :3] - centroid
        #     Y_centered = Y_sample[:, :3] - centroid
            
        #     # STEP 2: SCALE (Decision: Fit EVERYTHING in the box)
        #     # We calculate the radius of the Jaw and the Tooth independently.
        #     # We assume centered at 0,0,0 now.
        #     r_x = np.max(np.sqrt(np.sum(X_centered**2, axis=1)))
        #     r_y = np.max(np.sqrt(np.sum(Y_centered**2, axis=1)))
            
        #     # We pick the larger radius. This ensures that even the 
        #     # widest part of the jaw is shrunk down to <= 1.0
        #     scale = max(r_x, r_y)
            
        #     # Apply scaling
        #     X_sample[:, :3] = X_centered / scale
        #     Y_sample[:, :3] = Y_centered / scale
        
        # Data augmentation
        if self.augment:
            X_sample, Y_sample = self._augment(X_sample, Y_sample)
        
        # Convert to torch tensors
        X_tensor = torch.from_numpy(X_sample).float()
        Y_tensor = torch.from_numpy(Y_sample).float()
        seeds_tensor = torch.from_numpy(seeds_sample).float()

        return X_tensor, Y_tensor, seeds_tensor
    
    def _augment(self, X: np.ndarray, Y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Apply random augmentation to point clouds"""
        # Random rotation around Z-axis (vertical)
        theta = np.random.uniform(-np.radians(15), np.radians(15))
        cos_a, sin_a = np.cos(theta), np.sin(theta)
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


class SingleSampleDataset(Dataset):
    """
    Dataset class for overfitting tests - repeats a single sample many times.
    
    This is used to test if your model can overfit to a single sample.
    If it can't overfit, there's likely a bug (learning rate, normalization, etc.).
    """
    
    def __init__(
        self,
        X_path: str,
        Y_path: str,
        seeds_path: str,
        sample_idx: int = 0,
        num_repeats: int = 100,
        normalize: bool = True,
        dtype: str = 'float32',
        augment: bool = False
    ):
        """
        Args:
            X_path: Path to X numpy file
            Y_path: Path to Y numpy file
            sample_idx: Which sample to use (default: 0)
            num_repeats: How many times to repeat the sample (default: 100)
            normalize: Whether to normalize coordinates
            dtype: Data type to use ('float32' or 'float16')
            augment: Whether to apply data augmentation (usually False for overfit test)
        """
        # Load data
        X = np.load(X_path).astype(dtype)
        Y = np.load(Y_path).astype(dtype)
        seeds = np.load(seeds_path).astype(dtype)

        # Get single sample
        self.X_sample = X[sample_idx].copy()
        self.Y_sample = Y[sample_idx].copy()
        self.seeds_sample = seeds[sample_idx].copy()
        # self.X_sample, self.Y_sample = align_scene_to_tooth(self.X_sample, self.Y_sample)
        self.num_repeats = num_repeats
        self.normalize = normalize
        self.augment = augment
        
        # Compute normalization statistics from the single sample
        # if normalize:
        #     # Use statistics from this single sample
        #     self.coord_mean = self.X_sample[:, :3].mean()
        #     self.coord_std = self.X_sample[:, :3].std()
        #     print(f"SingleSampleDataset - Sample {sample_idx}")
        #     print(f"  Normalization stats - Mean: {self.coord_mean:.2f}, Std: {self.coord_std:.2f}")
        #     print(f"  Repeating sample {num_repeats} times")
        #     # After loading your single sample, check:
        #     print(f"X coords mean: {self.X_sample[:, :3].mean()}, std: {self.X_sample[:, :3].std()}")
        #     print(f"Y coords mean: {self.Y_sample[:, :3].mean()}, std: {self.Y_sample[:, :3].std()}")
    
    def __len__(self) -> int:
        return self.num_repeats
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns the same sample every time (for overfitting test).
        Note: idx is ignored - always returns the same sample.
        """
        X_sample = self.X_sample.copy()
        Y_sample = self.Y_sample.copy()
        seeds_sample = self.seeds_sample.copy()
        # Normalize coordinates (not normals)
        # if self.normalize:
        #     X_sample[:, :3] = (X_sample[:, :3] - self.coord_mean) / self.coord_std
        #     Y_sample[:, :3] = (Y_sample[:, :3] - self.coord_mean) / self.coord_std
        
        # Data augmentation (usually False for overfit test, but option available)
        if self.augment:
            X_sample, Y_sample = self._augment(X_sample, Y_sample)
        
        # Convert to torch tensors
        X_tensor = torch.from_numpy(X_sample).float()
        Y_tensor = torch.from_numpy(Y_sample).float()
        seeds_tensor = torch.from_numpy(seeds_sample).float()
        return X_tensor, Y_tensor, seeds_tensor
    
    def _augment(self, X: np.ndarray, Y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Apply random augmentation to point clouds (same as DentalCrownDataset)"""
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
    
    def get_sample(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get the original sample (for visualization).
        Returns unnormalized numpy arrays.
        """
        return self.X_sample.copy(), self.Y_sample.copy()


def chamfer_distance(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Compute Chamfer Distance between two point clouds.
    
    Args:
        pred: Predicted point cloud (B, N, 3)
        target: Target point cloud (B, M, 3)
    
    Returns:
        Chamfer distance (scalar)
    """
    # Compute pairwise distances
    dist_matrix = torch.cdist(pred, target)  # (B, N, M)
    
    # Distance from pred to target
    dist_pred_to_target = dist_matrix.min(dim=2)[0]  # (B, N)
    
    # Distance from target to pred
    dist_target_to_pred = dist_matrix.min(dim=1)[0]  # (B, M)
    
    # Chamfer distance
    chamfer = dist_pred_to_target.mean(dim=1) + dist_target_to_pred.mean(dim=1)
    
    return chamfer.mean()


def create_dataloaders(
    batch_size: int = 8,
    normalize: bool = True,
    augment_train: bool = True
) -> Tuple[DataLoader, DataLoader]:
    """
    Create training and validation dataloaders.
    
    Args:
        batch_size: Batch size (keep small due to memory constraints)
        normalize: Whether to normalize coordinates
        augment_train: Whether to augment training data
    
    Returns:
        train_loader, val_loader
    """
    train_dataset = DentalCrownDataset(
        'X_trn.npy',
        'Y_trn.npy',
        normalize=normalize,
        augment=augment_train
    )
    
    val_dataset = DentalCrownDataset(
        'X_val.npy',
        'Y_val.npy',
        normalize=normalize,
        augment=False  # No augmentation for validation
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # Set to 0 for debugging, increase for speed
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    return train_loader, val_loader

def align_scene_to_tooth(X_raw, Y_raw):
    """
    X_raw: (N, 3) Input Jaw/Context
    Y_raw: (M, 3) Target Tooth
    """
    
    # --- 1. SHARED CENTERING (The "Move") ---
    # We want the TOOTH to be at (0,0,0). 
    # The Jaw must follow the Tooth relative to that spot.
    tooth_centroid = np.mean(Y_raw, axis=0)
    
    # Subtract the TOOTH'S centroid from BOTH
    Y_centered = Y_raw - tooth_centroid
    X_centered = X_raw - tooth_centroid 
    # Now the tooth is at 0,0,0 and the Jaw is positioned correctly around it (the hole is at 0,0,0)

    # --- 2. CALCULATE ROTATION FROM TOOTH ONLY ---
    # We only care about aligning the tooth's axes.
    cov_matrix = np.cov(Y_centered.T)
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
    
    # Sort largest variance to smallest (Standard PCA)
    sort_indices = np.argsort(eigenvalues)[::-1]
    rotation_matrix = eigenvectors[:, sort_indices]

    # --- 3. SHARED ROTATION (The "Spin") ---
    # Apply the TOOTH's rotation matrix to BOTH
    Y_aligned = np.dot(Y_centered, rotation_matrix)
    X_aligned = np.dot(X_centered, rotation_matrix)

    # --- 4. FLIP CHECK ---
    # If the tooth ended up upside down, flip BOTH
    if np.mean(Y_aligned[:, 1]) < 0:
        Y_aligned[:, 1] *= -1
        X_aligned[:, 1] *= -1
        
    return X_aligned, Y_aligned

def move_and_normalize_scene(
    X_trn_path: str = 'X_trn.npy',
    Y_trn_path: str = 'Y_trn.npy',
    X_val_path: str = 'X_val.npy',
    Y_val_path: str = 'Y_val.npy',
    output_dir: str = 'processed_data',
    dtype: str = 'float32'
):
    """
    Process all training and validation data by:
    1. Aligning scenes to teeth using align_scene_to_tooth
    2. Normalizing coordinates (centering to tooth centroid, scaling to fit in [-1, 1])
    
    Args:
        X_trn_path: Path to training X numpy file
        Y_trn_path: Path to training Y numpy file
        X_val_path: Path to validation X numpy file
        Y_val_path: Path to validation Y numpy file
        output_dir: Directory to save processed data
        dtype: Data type to use ('float32' or 'float16')
    
    Returns:
        Tuple of (X_trn_processed, Y_trn_processed, X_val_processed, Y_val_processed)
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Load all data
    print("Loading data...")
    X_trn = np.load(X_trn_path).astype(dtype)
    Y_trn = np.load(Y_trn_path).astype(dtype)
    X_val = np.load(X_val_path).astype(dtype)
    Y_val = np.load(Y_val_path).astype(dtype)
    
    print(f"Training samples: {len(X_trn)}")
    print(f"Validation samples: {len(X_val)}")
    
    # Process training data
    print("\nProcessing training data...")
    X_trn_processed = []
    Y_trn_processed = []
    
    for i in range(len(X_trn)):
        if (i + 1) % 100 == 0:
            print(f"  Processing sample {i + 1}/{len(X_trn)}")
        
        X_sample = X_trn[i].copy()
        Y_sample = Y_trn[i].copy()
        
        # Align scene to tooth
        X_sample, Y_sample = align_scene_to_tooth(X_sample, Y_sample)
        
        # Normalize coordinates (same as in __getitem__)
        # STEP 1: CENTER (Anchor to the Tooth)
        centroid = np.mean(Y_sample[:, :3], axis=0)
        
        # Apply centering to both
        X_centered = X_sample[:, :3] - centroid
        Y_centered = Y_sample[:, :3] - centroid
        
        # STEP 2: SCALE (Fit EVERYTHING in the box)
        r_x = np.max(np.sqrt(np.sum(X_centered**2, axis=1)))
        r_y = np.max(np.sqrt(np.sum(Y_centered**2, axis=1)))
        
        # Pick the larger radius
        scale = max(r_x, r_y)
        
        # Apply scaling
        X_sample[:, :3] = X_centered / scale
        Y_sample[:, :3] = Y_centered / scale
        
        X_trn_processed.append(X_sample)
        Y_trn_processed.append(Y_sample)
    
    # Process validation data
    print("\nProcessing validation data...")
    X_val_processed = []
    Y_val_processed = []
    
    for i in range(len(X_val)):
        if (i + 1) % 100 == 0:
            print(f"  Processing sample {i + 1}/{len(X_val)}")
        
        X_sample = X_val[i].copy()
        Y_sample = Y_val[i].copy()
        
        # Align scene to tooth
        X_sample, Y_sample = align_scene_to_tooth(X_sample, Y_sample)
        
        # Normalize coordinates (same as in __getitem__)
        # STEP 1: CENTER (Anchor to the Tooth)
        centroid = np.mean(Y_sample[:, :3], axis=0)
        
        # Apply centering to both
        X_centered = X_sample[:, :3] - centroid
        Y_centered = Y_sample[:, :3] - centroid
        
        # STEP 2: SCALE (Fit EVERYTHING in the box)
        r_x = np.max(np.sqrt(np.sum(X_centered**2, axis=1)))
        r_y = np.max(np.sqrt(np.sum(Y_centered**2, axis=1)))
        
        # Pick the larger radius
        scale = max(r_x, r_y)
        
        # Apply scaling
        X_sample[:, :3] = X_centered / scale
        Y_sample[:, :3] = Y_centered / scale
        
        X_val_processed.append(X_sample)
        Y_val_processed.append(Y_sample)
    
    # Convert to numpy arrays
    X_trn_processed = np.array(X_trn_processed, dtype=dtype)
    Y_trn_processed = np.array(Y_trn_processed, dtype=dtype)
    X_val_processed = np.array(X_val_processed, dtype=dtype)
    Y_val_processed = np.array(Y_val_processed, dtype=dtype)
    
    # Save processed data
    print(f"\nSaving processed data to {output_dir}/...")
    np.save(os.path.join(output_dir, 'X_trn.npy'), X_trn_processed)
    np.save(os.path.join(output_dir, 'Y_trn.npy'), Y_trn_processed)
    np.save(os.path.join(output_dir, 'X_val.npy'), X_val_processed)
    np.save(os.path.join(output_dir, 'Y_val.npy'), Y_val_processed)
    
    print("Processing complete!")
    print(f"  X_trn shape: {X_trn_processed.shape}")
    print(f"  Y_trn shape: {Y_trn_processed.shape}")
    print(f"  X_val shape: {X_val_processed.shape}")
    print(f"  Y_val shape: {Y_val_processed.shape}")
    
    # Print coordinate ranges to verify normalization
    print(f"\nCoordinate ranges (should be roughly in [-1, 1]):")
    print(f"  X_trn: [{X_trn_processed[:, :, :3].min():.4f}, {X_trn_processed[:, :, :3].max():.4f}]")
    print(f"  Y_trn: [{Y_trn_processed[:, :, :3].min():.4f}, {Y_trn_processed[:, :, :3].max():.4f}]")
    print(f"  X_val: [{X_val_processed[:, :, :3].min():.4f}, {X_val_processed[:, :, :3].max():.4f}]")
    print(f"  Y_val: [{Y_val_processed[:, :, :3].min():.4f}, {Y_val_processed[:, :, :3].max():.4f}]")
    
    return X_trn_processed, Y_trn_processed, X_val_processed, Y_val_processed

def preprocess_seeds(data_path, save_path, num_seeds=64):
    print(f"Processing {data_path}...")
    # Load data (B, N, 6) or (B, N, 3)
    data = np.load(data_path) 
    
    # We only need XYZ for FPS
    # Assuming data is (B, N, C)
    points_tensor = torch.tensor(data[:, :, :3], dtype=torch.float32)
    
    # Use MPS if available for speed, otherwise CPU
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    points_tensor = points_tensor.to(device)
    
    all_seeds = []
    
    # Process in batches to avoid OOM
    BATCH_SIZE = 100
    for i in tqdm(range(0, len(points_tensor), BATCH_SIZE)):
        batch = points_tensor[i : i + BATCH_SIZE]
        
        # Run FPS
        # indices: (B, 64)
        indices = farthest_point_sample(batch, num_seeds)
        
        # Gather points
        # seeds: (B, 64, 3)
        seeds = index_points(batch, indices)
        
        all_seeds.append(seeds.cpu().numpy())
        
    all_seeds = np.concatenate(all_seeds, axis=0)
    print(f"Saved seeds shape: {all_seeds.shape}")
    np.save(save_path, all_seeds)

# Example usage
if __name__ == "__main__":
    # move_and_normalize_scene()
    preprocess_seeds('processed_data/Y_trn.npy', 'processed_data/Y_trn_seeds.npy')
    preprocess_seeds('processed_data/Y_val.npy', 'processed_data/Y_val_seeds.npy')
    exit()
    print("=== Creating Data Loaders ===\n")
    
    # Create dataloaders
    train_loader, val_loader = create_dataloaders(
        batch_size=4,  # Small batch size due to large point clouds
        normalize=True,
        augment_train=True
    )
    
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    
    # Test loading a batch
    print("\n=== Testing Data Loading ===")
    X_batch, Y_batch = next(iter(train_loader))
    print(f"X batch shape: {X_batch.shape}")  # (B, 4096, 6)
    print(f"Y batch shape: {Y_batch.shape}")  # (B, 2048, 6)
    print(f"X coordinates range: [{X_batch[:, :, :3].min():.2f}, {X_batch[:, :, :3].max():.2f}]")
    print(f"Y coordinates range: [{Y_batch[:, :, :3].min():.2f}, {Y_batch[:, :, :3].max():.2f}]")
    
    # Test Chamfer distance
    print("\n=== Testing Chamfer Distance ===")
    # Use only coordinates for chamfer distance
    X_coords = X_batch[:, :, :3]
    Y_coords = Y_batch[:, :, :3]
    
    # For demonstration, compute distance between X and Y
    # (In practice, you'd compare predicted Y to ground truth Y)
    chamfer_dist = chamfer_distance(X_coords, Y_coords)
    print(f"Chamfer distance (X to Y): {chamfer_dist.item():.4f}")
    
    print("\n=== Data Loading Successful! ===")
    print("\nNext steps:")
    print("1. Design your model architecture (PointNet, PCN, etc.)")
    print("2. Set up training loop with Chamfer Distance or EMD loss")
    print("3. Train and validate your model")
    print("4. Evaluate on test set and visualize results")

