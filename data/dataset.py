"""
PyTorch Dataset Classes for Dental Crown Generation

DentalCrownDataset: Standard dataset for training/validation
SingleSampleDataset: For overfitting tests (debugging)
"""

import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Tuple

from utils.point_cloud import farthest_point_sample


class DentalCrownDataset(Dataset):
    """
    Dataset for dental crown point cloud completion task.

    X: Incomplete scenes / jaw context (2048 points after FPS downsampling)
    Y: Missing tooth point clouds (2048 points)

    Args:
        X_path: Path to jaw/context numpy file
        Y_path: Path to crown/tooth numpy file
        seeds_path: Path to precomputed FPS seeds
        normalize: Whether to normalize coordinates (currently disabled, data is pre-normalized)
        dtype: Data type ('float32' or 'float16')
        augment: Whether to apply data augmentation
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
        self.normalize = normalize
        self.augment = augment
        self.X = np.load(X_path).astype(dtype)
        self.Y = np.load(Y_path).astype(dtype)
        self.seeds = np.load(seeds_path).astype(dtype)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            X_tensor: Jaw context (2048, 6) - XYZ + normals
            Y_tensor: Crown target (2048, 6) - XYZ + normals
            seeds_tensor: FPS seeds (64, 3) - XYZ only
        """
        X_sample = self.X[idx].copy()
        Y_sample = self.Y[idx].copy()
        seeds_sample = self.seeds[idx].copy()

        # Downsample input to 2048 points using FPS (preserves geometry better than random)
        if X_sample.shape[0] > 2048:
            X_sample_torch = torch.from_numpy(X_sample[:, :3]).unsqueeze(0).float()

            # Use MPS if available for speed
            device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
            X_sample_torch = X_sample_torch.to(device)

            # FPS returns indices
            indices = farthest_point_sample(X_sample_torch, 2048)[0]
            X_sample = X_sample[indices.cpu().numpy()]

        # Data augmentation
        if self.augment:
            X_sample, Y_sample = self._augment(X_sample, Y_sample)

        # Convert to torch tensors
        X_tensor = torch.from_numpy(X_sample).float()
        Y_tensor = torch.from_numpy(Y_sample).float()
        seeds_tensor = torch.from_numpy(seeds_sample).float()

        return X_tensor, Y_tensor, seeds_tensor

    def _augment(self, X: np.ndarray, Y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Apply random augmentation to point clouds."""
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
    Dataset for overfitting tests - repeats a single sample many times.

    Used to verify the model can fit to one sample (debugging learning rate,
    normalization issues, etc.).

    Args:
        X_path: Path to X numpy file
        Y_path: Path to Y numpy file
        seeds_path: Path to seeds numpy file
        sample_idx: Which sample to use (default: 0)
        num_repeats: How many times to repeat the sample (default: 100)
        normalize: Whether to normalize coordinates
        dtype: Data type ('float32' or 'float16')
        augment: Whether to apply data augmentation (usually False for overfit test)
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
        # Load data
        X = np.load(X_path).astype(dtype)
        Y = np.load(Y_path).astype(dtype)
        seeds = np.load(seeds_path).astype(dtype)

        # Get single sample
        self.X_sample = X[sample_idx].copy()
        self.Y_sample = Y[sample_idx].copy()
        self.seeds_sample = seeds[sample_idx].copy()
        self.num_repeats = num_repeats
        self.normalize = normalize
        self.augment = augment

    def __len__(self) -> int:
        return self.num_repeats

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns the same sample every time (for overfitting test)."""
        X_sample = self.X_sample.copy()
        Y_sample = self.Y_sample.copy()
        seeds_sample = self.seeds_sample.copy()

        if self.augment:
            X_sample, Y_sample = self._augment(X_sample, Y_sample)

        X_tensor = torch.from_numpy(X_sample).float()
        Y_tensor = torch.from_numpy(Y_sample).float()
        seeds_tensor = torch.from_numpy(seeds_sample).float()
        return X_tensor, Y_tensor, seeds_tensor

    def _augment(self, X: np.ndarray, Y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Apply random augmentation to point clouds."""
        angle = np.random.uniform(0, 2 * np.pi)
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        rotation_matrix = np.array([
            [cos_a, -sin_a, 0],
            [sin_a, cos_a, 0],
            [0, 0, 1]
        ])

        X[:, :3] = X[:, :3] @ rotation_matrix.T
        Y[:, :3] = Y[:, :3] @ rotation_matrix.T
        X[:, 3:6] = X[:, 3:6] @ rotation_matrix.T
        Y[:, 3:6] = Y[:, 3:6] @ rotation_matrix.T

        translation = np.random.uniform(-0.1, 0.1, size=(1, 3))
        X[:, :3] += translation
        Y[:, :3] += translation

        scale = np.random.uniform(0.95, 1.05)
        X[:, :3] *= scale
        Y[:, :3] *= scale

        return X, Y

    def get_sample(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get the original sample (for visualization)."""
        return self.X_sample.copy(), self.Y_sample.copy()
