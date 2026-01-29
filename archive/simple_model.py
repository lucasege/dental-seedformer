"""
Simple Point Cloud Completion Model for Dental Crowns

This is a minimal implementation to get you started. It uses:
- PointNet-style encoder (simplified)
- MLP decoder
- Chamfer Distance loss
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from typing import Tuple
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Import our data processor
# Note: Make sure process_data.py is in the same directory
try:
    from process_data import DentalCrownDataset
except ImportError:
    print("Warning: Could not import DentalCrownDataset from process_data.py")
    print("Make sure process_data.py is in the same directory")
    raise


class SimplePointNetEncoder(nn.Module):
    """
    Simple encoder that processes point clouds.
    Takes N points → global feature vector
    """
    def __init__(self, input_dim=6, feature_dim=1024):
        super().__init__()
        # Process each point independently
        self.point_mlp = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
        )
        
        # Global feature extraction (max pooling over all points)
        self.global_mlp = nn.Sequential(
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, feature_dim),
        )
    
    def forward(self, x):
        """
        Args:
            x: (B, N, 6) - batch of point clouds
        Returns:
            features: (B, feature_dim) - global feature vector
        """
        # Process each point: (B, N, 6) -> (B, N, 256)
        point_features = self.point_mlp(x)
        
        # Global max pooling: (B, N, 256) -> (B, 256)
        global_feature, _ = torch.max(point_features, dim=1)
        
        # Expand to final feature: (B, 256) -> (B, feature_dim)
        features = self.global_mlp(global_feature)
        
        return features


class SimplePointDecoder(nn.Module):
    """
    Simple decoder that generates point clouds from features.
    Takes feature vector → M points
    """
    def __init__(self, feature_dim=1024, output_points=2048, output_dim=6):
        super().__init__()
        self.output_points = output_points
        self.output_dim = output_dim
        
        # Generate points from features
        self.decoder = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, 2048),
            nn.ReLU(),
            nn.Linear(2048, output_points * output_dim),  # Flattened output
        )
    
    def forward(self, features):
        """
        Args:
            features: (B, feature_dim) - global feature vector
        Returns:
            points: (B, M, 6) - generated point cloud
        """
        # Generate flattened points: (B, feature_dim) -> (B, M*6)
        flat_points = self.decoder(features)
        
        # Reshape: (B, M*6) -> (B, M, 6)
        points = flat_points.view(-1, self.output_points, self.output_dim)
        
        return points


class SimplePointCloudModel(nn.Module):
    """
    Complete model: Encoder + Decoder
    Input: Incomplete scene (4096 points)
    Output: Missing tooth (2048 points)
    """
    def __init__(self, input_points=4096, output_points=2048, feature_dim=1024):
        super().__init__()
        self.encoder = SimplePointNetEncoder(input_dim=6, feature_dim=feature_dim)
        self.decoder = SimplePointDecoder(feature_dim=feature_dim, 
                                         output_points=output_points, 
                                         output_dim=6)
    
    def forward(self, x):
        """
        Args:
            x: (B, 4096, 6) - incomplete scenes
        Returns:
            y_pred: (B, 2048, 6) - predicted missing teeth
        """
        # Encode: (B, 4096, 6) -> (B, feature_dim)
        features = self.encoder(x)
        
        # Decode: (B, feature_dim) -> (B, 2048, 6)
        y_pred = self.decoder(features)
        
        return y_pred


def chamfer_distance_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Compute Chamfer Distance loss between predicted and target point clouds.
    
    Args:
        pred: (B, N, 3) - predicted point cloud (coordinates only)
        target: (B, M, 3) - target point cloud (coordinates only)
    
    Returns:
        loss: scalar tensor
    """
    # Compute pairwise distances: (B, N, M)
    dist_matrix = torch.cdist(pred, target)
    
    # Distance from pred to target: (B, N)
    dist_pred_to_target = dist_matrix.min(dim=2)[0]
    
    # Distance from target to pred: (B, M)
    dist_target_to_pred = dist_matrix.min(dim=1)[0]
    
    # Chamfer distance: average of both directions
    chamfer = dist_pred_to_target.mean(dim=1) + dist_target_to_pred.mean(dim=1)
    
    return chamfer.mean()


def train_one_epoch(model, train_loader, optimizer, device, epoch):
    """Train for one epoch"""
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    for batch_idx, (X_batch, Y_batch) in enumerate(train_loader):
        X_batch = X_batch.to(device)
        Y_batch = Y_batch.to(device)
        
        # Forward pass
        Y_pred = model(X_batch)
        
        # Compute loss (only on coordinates, not normals)
        loss = chamfer_distance_loss(Y_pred[:, :, :3], Y_batch[:, :, :3])
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
        
        if batch_idx % 10 == 0:
            print(f"  Batch {batch_idx}/{len(train_loader)}, Loss: {loss.item():.4f}")
    
    avg_loss = total_loss / num_batches
    return avg_loss


def validate(model, val_loader, device, return_best_sample=False):
    """
    Validate model
    
    Args:
        return_best_sample: If True, return the sample with lowest loss
    Returns:
        avg_loss: Average validation loss
        best_sample: (X, Y_true, Y_pred, loss) if return_best_sample=True
    """
    model.eval()
    total_loss = 0.0
    num_batches = 0
    num_samples = 0
    
    best_loss = float('inf')
    best_X = None
    best_Y_true = None
    best_Y_pred = None
    
    with torch.no_grad():
        for X_batch, Y_batch in val_loader:
            X_batch = X_batch.to(device)
            Y_batch = Y_batch.to(device)
            
            Y_pred = model(X_batch)
            batch_loss = chamfer_distance_loss(Y_pred[:, :, :3], Y_batch[:, :, :3])
            
            # Track best sample (check each sample in batch)
            if return_best_sample:
                batch_size = X_batch.shape[0]
                for i in range(batch_size):
                    # Compute loss for individual sample
                    sample_pred = Y_pred[i:i+1, :, :3]
                    sample_true = Y_batch[i:i+1, :, :3]
                    sample_loss = chamfer_distance_loss(sample_pred, sample_true).item()
                    
                    if sample_loss < best_loss:
                        best_loss = sample_loss
                        best_X = X_batch[i].cpu().numpy()
                        best_Y_true = Y_batch[i].cpu().numpy()
                        best_Y_pred = Y_pred[i].cpu().numpy()
            
            total_loss += batch_loss.item()
            num_batches += 1
            num_samples += X_batch.shape[0]
    
    avg_loss = total_loss / num_batches
    
    if return_best_sample:
        return avg_loss, (best_X, best_Y_true, best_Y_pred, best_loss)
    return avg_loss


def apply_rotate_90_X(coords):
    """Apply Rotate 90° X transformation: (X, -Z, Y) for better visualization"""
    transformed = coords.copy()
    transformed[:, [1, 2]] = coords[:, [2, 1]]
    transformed[:, 1] *= -1  # -Z becomes Y
    return transformed


def visualize_prediction(X, Y_true, Y_pred, loss, save_path='best_prediction.png'):
    """
    Visualize input scene, ground truth tooth, and predicted tooth
    
    Args:
        X: Input scene (4096, 6)
        Y_true: Ground truth tooth (2048, 6)
        Y_pred: Predicted tooth (2048, 6)
        loss: Loss value for this sample
        save_path: Where to save the visualization
    """
    # Extract coordinates only
    X_coords = X[:, :3]
    Y_true_coords = Y_true[:, :3]
    Y_pred_coords = Y_pred[:, :3]
    
    # Apply transformation for better visualization (Rotate 90° X)
    X_coords = apply_rotate_90_X(X_coords)
    Y_true_coords = apply_rotate_90_X(Y_true_coords)
    Y_pred_coords = apply_rotate_90_X(Y_pred_coords)
    
    # Create figure with 3 subplots
    fig = plt.figure(figsize=(18, 6))
    
    # View angles
    elev, azim = 30, 45
    
    # Plot 1: Input Scene
    ax1 = fig.add_subplot(131, projection='3d')
    ax1.scatter(X_coords[:, 0], X_coords[:, 1], X_coords[:, 2],
               c='lightblue', s=0.5, alpha=0.4)
    ax1.set_title('Input Scene (X)\n4096 points', fontsize=12)
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    ax1.view_init(elev=elev, azim=azim)
    
    # Plot 2: Ground Truth Tooth
    ax2 = fig.add_subplot(132, projection='3d')
    ax2.scatter(Y_true_coords[:, 0], Y_true_coords[:, 1], Y_true_coords[:, 2],
               c='green', s=2, alpha=0.8)
    ax2.set_title(f'Ground Truth Tooth (Y)\n2048 points\nLoss: {loss:.4f}', fontsize=12)
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Z')
    ax2.view_init(elev=elev, azim=azim)
    
    # Plot 3: Predicted Tooth
    ax3 = fig.add_subplot(133, projection='3d')
    ax3.scatter(Y_pred_coords[:, 0], Y_pred_coords[:, 1], Y_pred_coords[:, 2],
               c='red', s=2, alpha=0.8)
    ax3.set_title('Predicted Tooth (Y_pred)\n2048 points', fontsize=12)
    ax3.set_xlabel('X')
    ax3.set_ylabel('Y')
    ax3.set_zlabel('Z')
    ax3.view_init(elev=elev, azim=azim)
    
    # Set equal aspect ratio for all plots
    all_coords = np.vstack([X_coords, Y_true_coords, Y_pred_coords])
    max_range = np.array([
        all_coords[:, 0].max() - all_coords[:, 0].min(),
        all_coords[:, 1].max() - all_coords[:, 1].min(),
        all_coords[:, 2].max() - all_coords[:, 2].min()
    ]).max() / 2.0
    
    mid_x = (all_coords[:, 0].max() + all_coords[:, 0].min()) * 0.5
    mid_y = (all_coords[:, 1].max() + all_coords[:, 1].min()) * 0.5
    mid_z = (all_coords[:, 2].max() + all_coords[:, 2].min()) * 0.5
    
    for ax in [ax1, ax2, ax3]:
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Visualization saved to {save_path}")
    plt.close()
    
    # Also create a comparison plot: Ground Truth vs Prediction side by side
    fig2 = plt.figure(figsize=(12, 6))
    
    ax4 = fig2.add_subplot(121, projection='3d')
    ax4.scatter(Y_true_coords[:, 0], Y_true_coords[:, 1], Y_true_coords[:, 2],
               c='green', s=2, alpha=0.8, label='Ground Truth')
    ax4.set_title('Ground Truth Tooth', fontsize=12)
    ax4.set_xlabel('X')
    ax4.set_ylabel('Y')
    ax4.set_zlabel('Z')
    ax4.view_init(elev=elev, azim=azim)
    ax4.legend()
    
    ax5 = fig2.add_subplot(122, projection='3d')
    ax5.scatter(Y_pred_coords[:, 0], Y_pred_coords[:, 1], Y_pred_coords[:, 2],
               c='red', s=2, alpha=0.8, label='Prediction')
    ax5.set_title(f'Predicted Tooth (Loss: {loss:.4f})', fontsize=12)
    ax5.set_xlabel('X')
    ax5.set_ylabel('Y')
    ax5.set_zlabel('Z')
    ax5.view_init(elev=elev, azim=azim)
    ax5.legend()
    
    # Set equal aspect ratio
    for ax in [ax4, ax5]:
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    plt.tight_layout()
    comparison_path = save_path.replace('.png', '_comparison.png')
    plt.savefig(comparison_path, dpi=150, bbox_inches='tight')
    print(f"✓ Comparison visualization saved to {comparison_path}")
    plt.close()


def main():
    """Main training loop"""
    print("=== Simple Point Cloud Model Training ===\n")
    
    # Check for GPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    # Create datasets
    print("Loading data...")
    train_dataset = DentalCrownDataset(
        'X_trn.npy',
        'Y_trn.npy',
        normalize=True,
        augment=True  # Augment training data
    )
    
    val_dataset = DentalCrownDataset(
        'X_val.npy',
        'Y_val.npy',
        normalize=True,
        augment=False  # No augmentation for validation
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=4,  # Small batch due to large point clouds
        shuffle=True,
        num_workers=0
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0
    )
    
    # Create model
    print("\nCreating model...")
    model = SimplePointCloudModel(
        input_points=4096,
        output_points=2048,
        feature_dim=1024
    ).to(device)
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")
    
    # Setup optimizer
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Training loop
    num_epochs = 10
    print(f"\n=== Training for {num_epochs} epochs ===\n")
    
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        print(f"Epoch {epoch+1}/{num_epochs}")
        
        # Train
        train_loss = train_one_epoch(model, train_loader, optimizer, device, epoch)
        print(f"  Train Loss: {train_loss:.4f}")
        
        # Validate (on last epoch, also get best sample)
        if epoch == num_epochs - 1:
            val_loss, best_sample = validate(model, val_loader, device, return_best_sample=True)
        else:
            val_loss = validate(model, val_loader, device)
        print(f"  Val Loss: {val_loss:.4f}\n")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'best_model.pth')
            print(f"  ✓ Saved best model (val loss: {val_loss:.4f})\n")
    
    print("Training complete!")
    print(f"Best validation loss: {best_val_loss:.4f}\n")
    
    # Load best model and visualize best prediction
    print("=== Visualizing Best Prediction ===")
    model.load_state_dict(torch.load('best_model.pth'))
    model.eval()
    
    # Get the best sample from validation set
    print("Finding best validation sample...")
    val_loss, best_sample = validate(model, val_loader, device, return_best_sample=True)
    X_best, Y_true_best, Y_pred_best, sample_loss = best_sample
    
    print(f"Best sample loss: {sample_loss:.4f}")
    print("Creating visualizations...")
    
    # Visualize
    visualize_prediction(
        X_best, 
        Y_true_best, 
        Y_pred_best, 
        sample_loss,
        save_path='best_prediction.png'
    )
    
    print("\n✓ Done! Check 'best_prediction.png' and 'best_prediction_comparison.png'")


if __name__ == "__main__":
    main()

