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
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from typing import Tuple
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Import our data processor
# Note: Make sure process_data.py is in the same directory
try:
    from process_data import DentalCrownDataset, SingleSampleDataset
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
            nn.Conv1d(input_dim, 64, kernel_size=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 256, kernel_size=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
        )
        
        # Global feature extraction (max pooling over all points)
        self.global_mlp = nn.Sequential(
            nn.Linear(256, 512),
            # nn.LayerNorm(512),   # TODO: test adding this back in later
            nn.ReLU(),
            nn.Linear(512, feature_dim),
            # nn.LayerNorm(feature_dim), # Optional: Normalize the latent vector too
        )
    
    def forward(self, x):
        """
        Args:
            x: (B, N, 6) - batch of point clouds
        Returns:
            features: (B, feature_dim) - global feature vector
        """
        # (B, N, 6) -> (B, 6, N)
        x = x.transpose(1, 2)
        # Process each point: (B, N, 6) -> (B, N, 256)
        point_features = self.point_mlp(x)
        
        # Global max pooling: (B, N, 256) -> (B, 256)
        global_feature, _ = torch.max(point_features, dim=2)
        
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
            # nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            # nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Linear(1024, 2048),
            # nn.BatchNorm1d(2048),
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

class FoldingDecoder(nn.Module):
    def __init__(self, feature_dim=1024, output_points=2048, output_dim=6):
        super().__init__()
        # TODO: estimate grid size based on output? 
        self.register_buffer('grid', generate_grid(n=45))

        # Folding mlp
        self.folding_mlp = nn.Sequential(
            nn.Conv1d(feature_dim + 2, 512, kernel_size=1),
            nn.ReLU(),
            nn.Conv1d(512, 512, kernel_size=1),
            nn.ReLU(),
            nn.Conv1d(512, 3, kernel_size=1),
        )

    def forward(self, global_features):
        B = global_features.shape[0]
        num_points = self.grid.shape[2]

        # B x feature_dim x num_points
        expanded_features = global_features.unsqueeze(-1).expand(-1, -1, num_points) 

        # B x 2 x num_points
        new_grid = self.grid.expand(B, -1, -1)

        concatted = torch.cat([expanded_features, new_grid], dim=1)

        folded_points = self.folding_mlp(concatted)

        return folded_points.transpose(1, 2)



# Creates a 2D grid of NXN points
def generate_grid(n=45):
    coords = torch.linspace(-1, 1, n)
    x, y = torch.meshgrid(coords, coords, indexing='ij')

    stacked = torch.stack([x, y], dim=0)

    stacked = stacked.reshape(2, -1)

    return stacked.unsqueeze(0)


class SimplePointCloudModel(nn.Module):
    """
    Complete model: Encoder + Decoder
    Input: Incomplete scene (4096 points)
    Output: Missing tooth (2048 points)
    """
    def __init__(self, input_points=4096, output_points=2048, feature_dim=1024):
        super().__init__()
        self.encoder = SimplePointNetEncoder(input_dim=6, feature_dim=feature_dim)
        self.decoder = FoldingDecoder(feature_dim=feature_dim, output_points=output_points, output_dim=6)
        # self.decoder = SimplePointDecoder(feature_dim=feature_dim, 
        #                                  output_points=output_points, 
        #                                  output_dim=6)
    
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

def chamfer_distance_with_normals(pred_pos, pred_norm, target_pos, target_norm, lambda_norm=0.1):
    """
    Args:
        pred_pos: (B, N, 3) - Predicted coordinates
        pred_norm: (B, N, 3) - Predicted normal vectors
        target_pos: (B, M, 3) - Real coordinates
        target_norm: (B, M, 3) - Real normal vectors
        lambda_norm: Weight for normal loss (start small, e.g., 0.1 or 0.01)
    """
    # 1. Standard Chamfer (Distance Matrix)
    dist_matrix = torch.cdist(pred_pos, target_pos) # (B, N, M)
    
    # 2. Find indices of nearest neighbors
    # For every predicted point, which target point is closest?
    min_dist_pred, idx_pred = dist_matrix.min(dim=2) # val: (B, N), idx: (B, N)
    
    # For every target point, which predicted point is closest?
    min_dist_target, idx_target = dist_matrix.min(dim=1) # val: (B, M), idx: (B, M)
    
    # 3. Gather the normals corresponding to those nearest neighbors
    # This is the tricky part: we need to grab the specific normal vectors
    # of the points that matched in position.
    
    # Gather target normals for predicted points
    # We need to expand indices for gather: (B, N) -> (B, N, 3)
    batch_size, n_points, _ = pred_pos.shape
    
    # Helper to gather batch-wise
    def batch_gather(values, indices):
        # values: (B, M, 3), indices: (B, N) -> output: (B, N, 3)
        # (This is a simplified gather for clarity, usually requires more dim manipulation)
        dummy = indices.unsqueeze(-1).expand(-1, -1, 3)
        return torch.gather(values, 1, dummy)

    closest_target_normals = batch_gather(target_norm, idx_pred)
    closest_pred_normals = batch_gather(pred_norm, idx_target)

    # 4. Calculate Normal Loss (Cosine Similarity)
    # Cosine distance = 1 - cos(theta). If parallel, loss is 0.
    # We use abs() because normals pointing 180 deg opposite defines the same surface plane
    norm_loss_pred = 1 - torch.abs(F.cosine_similarity(pred_norm, closest_target_normals, dim=2))
    norm_loss_target = 1 - torch.abs(F.cosine_similarity(closest_pred_normals, target_norm, dim=2))
    
    total_norm_loss = norm_loss_pred.mean() + norm_loss_target.mean()
    
    # 5. Combine
    chamfer_loss = min_dist_pred.mean() + min_dist_target.mean()
    
    return chamfer_loss + (lambda_norm * total_norm_loss)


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

    # Check shape of Y
    # Y shape is likely (2025, 3) now
    has_normals = y_sample.shape[1] >= 6
    if has_normals:
        # If we have ground truth normals, use them
        pcd_tooth.normals = o3d.utility.Vector3dVector(y_sample[:, 3:6])
    else:
        # If model only predicts position, estimate normals for visualization
        # This looks at neighbors to figure out which way "up" is
        pcd_tooth.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30)
        )

    pcd_tooth.paint_uniform_color([1.0, 0.706, 0.0]) # Gold

    # --- Visualize ---
    # This opens a window. You can rotate with mouse, zoom with scroll.
    # Press 'N' in the window to see the point normals!
    o3d.visualization.draw_geometries([pcd_jaw, pcd_tooth], 
                                      window_name="Dental Point Cloud Check",
                                      width=800, height=600)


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
    
    # Visualize best predictions
    visualize_best_predictions(model, val_loader, device)


def visualize_best_predictions(model, val_loader, device, model_path='best_model.pth'):
    """
    Load model and visualize best predictions using visualize_dental_pro
    
    Args:
        model: The model (will load weights from model_path)
        val_loader: Validation data loader
        device: Device to run on
        model_path: Path to saved model weights
    """
    print("=== Visualizing Best Prediction ===")
    
    # Load model weights
    try:
        model.load_state_dict(torch.load(model_path))
        print(f"✓ Loaded model from {model_path}")
    except FileNotFoundError:
        print(f"⚠ Warning: {model_path} not found. Using current model state.")
    
    model.eval()
    
    # Get the best sample from validation set
    print("Finding best validation sample...")
    val_loss, best_sample = validate(model, val_loader, device, return_best_sample=True)
    X_best, Y_true_best, Y_pred_best, sample_loss = best_sample
    
    print(f"Best sample loss: {sample_loss:.4f}")
    print("\nCreating visualizations with visualize_dental_pro...")
    print("(This will open interactive 3D windows - close each window to continue)\n")
    
    # Convert to numpy if needed (visualize_dental_pro handles this, but let's be explicit)
    if torch.is_tensor(X_best):
        X_best = X_best.cpu().numpy()
    if torch.is_tensor(Y_true_best):
        Y_true_best = Y_true_best.cpu().numpy()
    if torch.is_tensor(Y_pred_best):
        Y_pred_best = Y_pred_best.cpu().numpy()
    
    # Prepare data for visualization
    # visualize_dental_pro expects (num_samples, num_points, 6) shape
    # We have single samples, so we need to add batch dimension
    X_batch = X_best[np.newaxis, :, :]  # (1, 4096, 6)
    Y_true_batch = Y_true_best[np.newaxis, :, :]  # (1, 2048, 6)
    Y_pred_batch = Y_pred_best[np.newaxis, :, :]  # (1, 2048, 6)
    
    # Visualize Ground Truth
    print("=" * 60)
    print("GROUND TRUTH: Jaw (grey) + Missing Tooth (gold)")
    print("=" * 60)
    print("Close the window to see the prediction...")
    visualize_dental_pro(X_batch, Y_true_batch, sample_idx=0)
    
    # Visualize Prediction
    print("\n" + "=" * 60)
    print("PREDICTION: Jaw (grey) + Predicted Tooth (gold)")
    print("=" * 60)
    print("Close the window when done...")
    visualize_dental_pro(X_batch, Y_pred_batch, sample_idx=0)
    
    print("\n✓ Visualization complete!")
    print(f"  Loss: {sample_loss:.4f}")
    print("  Compare the two windows to see how well the model predicted the tooth shape.")


def overfit_test(sample_idx=0, num_repeats=100, num_epochs=100, lr=1e-4):
    """
    Overfitting test: Train on a single sample to check if model can learn it.
    
    This is the "Point Cloud Cloud" diagnostic test:
    - If model can overfit to one sample → code is fine, architecture needs improvement
    - If model still produces fuzzy blob → bug (likely learning rate or normalization)
    
    Args:
        sample_idx: Which sample to use (default: 0)
        num_repeats: How many times to repeat the sample (default: 100)
        num_epochs: Number of epochs to train (default: 100)
        lr: Learning rate (default: 1e-4, lower than normal to help overfitting)
    """
    print("=" * 60)
    print("OVERFITTING TEST: Single Sample Training")
    print("=" * 60)
    print(f"Sample: {sample_idx}")
    print(f"Repeats: {num_repeats}")
    print(f"Epochs: {num_epochs}")
    print(f"Learning Rate: {lr}")
    print("\nThis test checks if your model can learn a single sample.")
    print("If it can't overfit, there's likely a bug.\n")
    
    # Check for GPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    # Create single sample dataset
    print("Creating single sample dataset...")
    train_dataset = SingleSampleDataset(
        'X_trn.npy',
        'Y_trn.npy',
        sample_idx=sample_idx,
        num_repeats=num_repeats,
        normalize=True,
        augment=False  # No augmentation for overfit test
    )
    
    # Get original sample for visualization (before normalization)
    X_original, Y_original = train_dataset.get_sample()
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=4,
        shuffle=True,  # Shuffle still works (just repeats same sample)
        num_workers=0
    )
    
    # Create model
    print("\nCreating model...")
    model = SimplePointCloudModel(
        input_points=4096,
        output_points=2048,
        feature_dim=1024
    ).to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")
    
    # Setup optimizer with lower learning rate
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # Training loop
    print(f"\n=== Training for {num_epochs} epochs on single sample ===\n")
    
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch_idx, (X_batch, Y_batch) in enumerate(train_loader):
            X_batch = X_batch.to(device)
            Y_batch = Y_batch.to(device)
            
            # Forward pass
            Y_pred = model(X_batch)

            # --- DEBUG PRINTOUT ---
            # We need to know if the Model and the Target are in the same room.
            # print(f"Pred Mean: {Y_pred.detach().mean(dim=1)[0].cpu().numpy()}")
            # print(f"Target Mean: {Y_batch.detach().mean(dim=1)[0].cpu().numpy()}")
            
            # Compute loss
            loss = chamfer_distance_loss(Y_pred[:, :, :3], Y_batch[:, :, :3])
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches
        
        # Print progress every 10 epochs
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.6f}")
    
    print(f"\nTraining complete! Final loss: {avg_loss:.6f}\n")
    
    # Evaluate on the single sample
    print("=== Evaluating on Single Sample ===")
    model.eval()
    with torch.no_grad():
        # Get the sample (normalized)
        X_sample, Y_sample = train_dataset[0]
        X_sample = X_sample.unsqueeze(0).to(device)  # Add batch dimension
        Y_sample = Y_sample.unsqueeze(0).to(device)
        
        # Predict
        Y_pred = model(X_sample)
        
        # Compute loss
        loss = chamfer_distance_loss(Y_pred[:, :, :3], Y_sample[:, :, :3])
        print(f"Final loss on sample: {loss.item():.6f}")
    
    # Visualize results
    print("\n=== Visualizing Results ===")
    print("(This will open interactive 3D windows)\n")
    
    # Convert to numpy for visualization
    X_viz = X_sample[0].cpu().numpy()
    Y_true_viz = Y_sample[0].cpu().numpy()
    Y_pred_viz = Y_pred[0].cpu().numpy()
    
    # Prepare for visualize_dental_pro (needs batch dimension)
    X_batch_viz = X_viz[np.newaxis, :, :]
    Y_true_batch_viz = Y_true_viz[np.newaxis, :, :]
    Y_pred_batch_viz = Y_pred_viz[np.newaxis, :, :]

    # # 1. Get original sample (Raw World Coordinates)
    # # You likely already have this line:
    # X_original, Y_original = train_dataset.get_sample()

    # # 2. Calculate the stats YOURSELF right here
    # # Since we are overfitting on this one sample, its own mean/std 
    # # are the exact stats used to normalize it.
    # data_mean = np.mean(Y_original, axis=0) # Shape (3,)
    # data_std = np.std(Y_original, axis=0)   # Shape (3,)

    # # --- 2. De-normalize Function ---
    # def denormalize(cloud, mean, std):
    #     # (Batch, Points, 3) * (1, 3) + (1, 3)
    #     return (cloud * std) + mean

    # # --- 3. Convert to World Space ---
    # Y_pred_world = denormalize(Y_pred_batch_viz, data_mean[:3], data_std[:3])
    # Y_true_world = denormalize(Y_true_batch_viz, data_mean, data_std)
    
    # Visualize Ground Truth
    print("=" * 60)
    print("GROUND TRUTH: Jaw (grey) + Missing Tooth (gold)")
    print("=" * 60)
    print("Close the window to see the prediction...")
    visualize_dental_pro(X_batch_viz, Y_true_batch_viz, sample_idx=0)
    
    # Visualize Prediction
    print("\n" + "=" * 60)
    print("PREDICTION: Jaw (grey) + Predicted Tooth (gold)")
    print("=" * 60)
    print("Close the window when done...")
    visualize_dental_pro(X_batch_viz, Y_pred_batch_viz, sample_idx=0)
    
    print("\n" + "=" * 60)
    print("OVERFITTING TEST COMPLETE")
    print("=" * 60)
    print("\nInterpretation:")
    print("  ✓ If prediction looks like a perfect tooth:")
    print("    → Your code is fine! The 'fuzzy ball' is a generalization issue.")
    print("    → Proceed to improve the decoder architecture (e.g., Folding).")
    print("\n  ✗ If prediction is still a fuzzy blob:")
    print("    → There's likely a bug.")
    print("    → Try: lower learning rate (1e-5), check normalization, check data loading.")


def visualize_only(model_path='best_model.pth', skip_training=True):
    """
    Skip training and just visualize predictions from a saved model.
    
    Args:
        model_path: Path to saved model weights
        skip_training: If True, skip training and just visualize
    """
    print("=== Visualization Only Mode ===\n")
    
    # Check for GPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    # Create validation dataset only (no training needed)
    print("Loading validation data...")
    val_dataset = DentalCrownDataset(
        'X_val.npy',
        'Y_val.npy',
        normalize=True,
        augment=False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0
    )
    
    # Create model
    print("Creating model...")
    model = SimplePointCloudModel(
        input_points=4096,
        output_points=2048,
        feature_dim=1024
    ).to(device)
    
    # Visualize
    visualize_best_predictions(model, val_loader, device, model_path=model_path)


if __name__ == "__main__":
    import sys
    
    # Check command line arguments
    if len(sys.argv) > 1:
        if sys.argv[1] == '--visualize-only':
            # Just visualize, skip training
            model_path = sys.argv[2] if len(sys.argv) > 2 else 'best_model.pth'
            visualize_only(model_path=model_path)
        elif sys.argv[1] == '--overfit-test':
            # Run overfitting test
            sample_idx = int(sys.argv[2]) if len(sys.argv) > 2 else 0
            num_repeats = int(sys.argv[3]) if len(sys.argv) > 3 else 100
            num_epochs = int(sys.argv[4]) if len(sys.argv) > 4 else 100
            lr = float(sys.argv[5]) if len(sys.argv) > 5 else 1e-4
            overfit_test(sample_idx=sample_idx, num_repeats=num_repeats, 
                        num_epochs=num_epochs, lr=lr)
        else:
            print("Usage:")
            print("  python3 second_model.py                    # Normal training")
            print("  python3 second_model.py --visualize-only   # Just visualize")
            print("  python3 second_model.py --overfit-test [sample_idx] [repeats] [epochs] [lr]")
            print("\nExample overfit test:")
            print("  python3 second_model.py --overfit-test 0 100 100 1e-4")
    else:
        # Normal training + visualization
        main()

