"""
Data Preprocessing for Dental Crown Generation

Functions for aligning, normalizing, and preparing point cloud data.
"""

import os
import numpy as np
import torch
from tqdm import tqdm

from utils.point_cloud import farthest_point_sample, index_points


def align_scene_to_tooth(X_raw, Y_raw):
    """
    Align jaw and tooth point clouds using PCA on the tooth.

    Steps:
        1. Center both on tooth centroid (tooth becomes origin)
        2. Compute PCA rotation from tooth covariance matrix
        3. Apply rotation to both jaw and tooth
        4. Flip check to ensure consistent orientation

    Args:
        X_raw: Jaw point cloud (N, 6) - XYZ + normals
        Y_raw: Tooth point cloud (M, 6) - XYZ + normals

    Returns:
        X_aligned, Y_aligned: Aligned point clouds
    """
    # 1. Shared centering - tooth at origin
    tooth_centroid = np.mean(Y_raw, axis=0)
    Y_centered = Y_raw - tooth_centroid
    X_centered = X_raw - tooth_centroid

    # 2. Calculate rotation from tooth only
    cov_matrix = np.cov(Y_centered.T)
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

    # Sort largest variance to smallest (Standard PCA)
    sort_indices = np.argsort(eigenvalues)[::-1]
    rotation_matrix = eigenvectors[:, sort_indices]

    # 3. Shared rotation
    Y_aligned = np.dot(Y_centered, rotation_matrix)
    X_aligned = np.dot(X_centered, rotation_matrix)

    # 4. Flip check - ensure consistent orientation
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
    Process all training and validation data.

    Steps:
        1. Align scenes to teeth using PCA
        2. Center on tooth centroid
        3. Scale to fit in [-1, 1] range

    Args:
        X_trn_path: Path to training jaw scans
        Y_trn_path: Path to training crowns
        X_val_path: Path to validation jaw scans
        Y_val_path: Path to validation crowns
        output_dir: Directory to save processed data
        dtype: Data type ('float32' or 'float16')

    Returns:
        Tuple of processed arrays (X_trn, Y_trn, X_val, Y_val)
    """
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

        # Center and scale
        centroid = np.mean(Y_sample[:, :3], axis=0)
        X_centered = X_sample[:, :3] - centroid
        Y_centered = Y_sample[:, :3] - centroid

        r_x = np.max(np.sqrt(np.sum(X_centered**2, axis=1)))
        r_y = np.max(np.sqrt(np.sum(Y_centered**2, axis=1)))
        scale = max(r_x, r_y)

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

        X_sample, Y_sample = align_scene_to_tooth(X_sample, Y_sample)

        centroid = np.mean(Y_sample[:, :3], axis=0)
        X_centered = X_sample[:, :3] - centroid
        Y_centered = Y_sample[:, :3] - centroid

        r_x = np.max(np.sqrt(np.sum(X_centered**2, axis=1)))
        r_y = np.max(np.sqrt(np.sum(Y_centered**2, axis=1)))
        scale = max(r_x, r_y)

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

    # Print coordinate ranges
    print(f"\nCoordinate ranges (should be roughly in [-1, 1]):")
    print(f"  X_trn: [{X_trn_processed[:, :, :3].min():.4f}, {X_trn_processed[:, :, :3].max():.4f}]")
    print(f"  Y_trn: [{Y_trn_processed[:, :, :3].min():.4f}, {Y_trn_processed[:, :, :3].max():.4f}]")

    return X_trn_processed, Y_trn_processed, X_val_processed, Y_val_processed


def preprocess_seeds(data_path, save_path, num_seeds=64):
    """
    Precompute FPS seeds for ground truth crowns.

    Seeds are used to guide the decoder's initial upsampling stage.

    Args:
        data_path: Path to crown numpy file (B, N, C)
        save_path: Path to save seeds (B, num_seeds, 3)
        num_seeds: Number of seed points (default: 64)
    """
    print(f"Processing {data_path}...")
    data = np.load(data_path)

    # We only need XYZ for FPS
    points_tensor = torch.tensor(data[:, :, :3], dtype=torch.float32)

    # Use MPS if available for speed
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    points_tensor = points_tensor.to(device)

    all_seeds = []

    # Process in batches to avoid OOM
    BATCH_SIZE = 100
    for i in tqdm(range(0, len(points_tensor), BATCH_SIZE)):
        batch = points_tensor[i : i + BATCH_SIZE]

        # Run FPS
        indices = farthest_point_sample(batch, num_seeds)

        # Gather points
        seeds = index_points(batch, indices)

        all_seeds.append(seeds.cpu().numpy())

    all_seeds = np.concatenate(all_seeds, axis=0)
    print(f"Saved seeds shape: {all_seeds.shape}")
    np.save(save_path, all_seeds)


if __name__ == "__main__":
    # Run preprocessing
    preprocess_seeds('processed_data/Y_trn.npy', 'processed_data/Y_trn_seeds.npy')
    preprocess_seeds('processed_data/Y_val.npy', 'processed_data/Y_val_seeds.npy')
