import os
import sys
import argparse
import numpy as np
import torch
import torch.optim as optim
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm  # progress bars
from seedformer import SeedFormer, SeedFormerLoss
from visualization import visualize_dental_pro

from process_data import DentalCrownDataset, SingleSampleDataset

NUM_EPOCHS = 10
REPULSION_WEIGHT = 2.0
NORMALIZATION_WEIGHT = 1.0
REPULSION_RADIUS = 0.01

# Move helper functions outside main so they are cleaner
def chamfer_distance(pred, target):
    """Naive Chamfer Distance: O(N^2)"""
    diff = pred.unsqueeze(2) - target.unsqueeze(1) # (B, N, N, 3)
    dist = torch.sum(diff ** 2, dim=-1) # (B, N, N)
    min_dist_pred, _ = torch.min(dist, dim=2) 
    min_dist_target, _ = torch.min(dist, dim=1)
    return torch.mean(min_dist_pred) + torch.mean(min_dist_target)

def visualize_predictions(model_path='best_seedformer.pth', sample_idx=-1):
    """
    Visualize predictions from a saved model.
    
    Args:
        model_path: Path to saved model weights (default: 'best_seedformer.pth')
        sample_idx: Sample index to visualize. If -1, shows best validation sample
    """
    print("=== Visualization Mode ===\n")
    
    # Setup device
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    print(f"Using device: {device}\n")
    
    # Load validation dataset
    print("Loading validation data...")
    val_dataset = DentalCrownDataset(
        'processed_data/X_trn.npy',
        'processed_data/Y_trn.npy',
        'processed_data/Y_trn_seeds.npy',
        normalize=False,
        augment=False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=8,
        shuffle=False,
        num_workers=min(4, os.cpu_count() or 1)
    )
    
    # Create model
    print("Creating model...")
    model = SeedFormer(feature_dim=1024, decoder_dim=128, num_seeds=64).to(device)
    loss_fn = SeedFormerLoss()
    
    # Load model weights
    try:
        model.load_state_dict(torch.load(model_path))
        print(f"✓ Loaded model from {model_path}")
    except FileNotFoundError:
        print(f"⚠ Warning: {model_path} not found. Using current model state.")
    
    model.eval()
    
    best_loss = None  # Initialize for later use
    
    if sample_idx == -1:
        # Find best validation sample
        print("\nFinding best validation sample...")
        best_loss = float('inf')
        best_X = None
        best_Y_true = None
        best_Y_pred = None
        best_Y_pred_seeds = None
        
        with torch.no_grad():
            for X_batch, Y_batch, seeds_batch in val_loader:
                X_batch = X_batch.to(device)
                Y_batch = Y_batch.to(device)
                seeds_batch = seeds_batch.to(device)
                
                outputs = model(X_batch)  # (B, 2048, 3)
                outputs_final = outputs['final']
                outputs_seeds = outputs['seeds']
                
                # Compute loss for each sample in batch
                batch_size = X_batch.shape[0]
                for i in range(batch_size):
                    # Extract single sample predictions and targets
                    Y_pred = outputs_final[i:i+1, :, :]
                    Y_pred_seeds = outputs_seeds[i:i+1, :, :]
                    sample = {'final': Y_pred, 'seeds': Y_pred_seeds}
                    pred_pos = Y_pred[:, :, :3]
                    pred_norm = Y_pred[:, :, 3:]
                    target = Y_batch[i:i+1, :, :]
                    target_pos = target[:, :, :3]
                    target_norm = target[:, :, 3:]
                    
                    # Compute loss components for this sample (matching training loop)
                    sample_loss_pos, _, _ = loss_fn(sample, target_pos, seeds_batch[i:i+1, :, :])
                    sample_loss_repulsion = loss_fn.get_repulsion_loss(pred_pos, k=4, h=REPULSION_RADIUS)
                    sample_loss_norm = loss_fn.cosine_loss(pred_norm, target_norm)
                    
                    # Combine losses with same weights as training
                    sample_loss = sample_loss_pos + (REPULSION_WEIGHT * sample_loss_repulsion) + (NORMALIZATION_WEIGHT * sample_loss_norm)
                    sample_loss = sample_loss.item()  # Convert to Python float
                    
                    if sample_loss < best_loss:
                        best_loss = sample_loss
                        best_X = X_batch[i].cpu().numpy()
                        best_Y_true = Y_batch[i].cpu().numpy()
                        # Remove batch dimension: Y_pred is (1, 2048, 6), we want (2048, 6)
                        best_Y_pred = Y_pred[0].cpu().detach().numpy()
                        best_Y_pred_seeds = outputs_seeds[i].cpu().detach().numpy()
        
        print(f"Best sample loss: {best_loss:.4f}")
        X_viz = best_X
        Y_true_viz = best_Y_true
        Y_pred_viz = best_Y_pred
        Y_pred_seeds_viz = best_Y_pred_seeds
        
    else:
        # Use specific sample index
        print(f"\nVisualizing sample {sample_idx}...")
        if sample_idx >= len(val_dataset):
            print(f"Error: sample_idx {sample_idx} is out of range (dataset has {len(val_dataset)} samples)")
            return
        
        X_sample, Y_sample, seeds_sample = val_dataset[sample_idx]
        X_sample = X_sample.unsqueeze(0).to(device)  # Add batch dimension
        Y_sample = Y_sample.unsqueeze(0).to(device)
        
        with torch.no_grad():
            outputs = model(X_sample)  # (1, 2048, 3)
            Y_pred = outputs['final']
            Y_pred_seeds_viz = outputs['seeds'][0].cpu().detach().numpy()
        
        # Convert to numpy
        X_viz = X_sample[0].cpu().detach().numpy().astype(np.float64)
        Y_true_viz = Y_sample[0].cpu().detach().numpy().astype(np.float64)
        Y_pred_viz = Y_pred[0].cpu().detach().numpy().astype(np.float64)
    
    # Prepare for visualization
    # visualize_dental_pro expects (num_samples, num_points, 6) shape
    # X has 6 channels (coords + normals), Y_pred only has 3 (coords)
    # We need to pad Y_pred to 6 channels for visualization
    X_batch_viz = X_viz[np.newaxis, :, :]  # (1, 4096, 6)
    Y_true_batch_viz = Y_true_viz[np.newaxis, :, :3]  # (1, 2048, 3)
    
    Y_pred_batch_viz = Y_pred_viz[np.newaxis, :, :3]  # (1, 2048, 3)
    Y_pred_seeds_viz = Y_pred_seeds_viz[np.newaxis, :, :3]  # (1, 2048, 3)
    
    print("\nCreating visualizations with visualize_dental_pro...")
    print("(This will open interactive 3D windows - close each window to continue)\n")
    
    # Visualize Ground Truth
    print("=" * 60)
    print("GROUND TRUTH: Jaw (grey) + Missing Tooth (gold)")
    print("=" * 60)
    print("Close the window to see the prediction...")
    visualize_dental_pro(X_batch_viz, Y_true_batch_viz, sample_idx=0)

    # Visualize Seeds
    print("\n" + "=" * 60)
    print("PREDICTION: Jaw (grey) + Predicted Seeds (gold)")
    print("=" * 60)
    print("Close the window when done...")
    visualize_dental_pro(X_batch_viz, Y_pred_seeds_viz, sample_idx=0, paint_color=[1.0, 0.0, 0.0])
    
    # Visualize Prediction
    print("\n" + "=" * 60)
    print("PREDICTION: Jaw (grey) + Predicted Tooth (gold)")
    print("=" * 60)
    print("Close the window when done...")
    visualize_dental_pro(X_batch_viz, Y_pred_batch_viz, sample_idx=0)
    
    print("\n✓ Visualization complete!")
    if sample_idx == -1:
        print(f"  Best sample loss: {best_loss:.4f}")
    else:
        print(f"  Sample index: {sample_idx}")

def main():
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    print(f"Training on: {device}")
    
    loader_kwargs = {
        "num_workers": min(4, os.cpu_count() or 1),
        "persistent_workers": True,
        "prefetch_factor": 2
    }

    # train_dataset = SingleSampleDataset('processed_data/X_trn.npy', 'processed_data/Y_trn.npy','processed_data/Y_trn_seeds.npy', num_repeats=8, normalize=False, augment=False)
    # val_dataset = SingleSampleDataset('processed_data/X_trn.npy', 'processed_data/Y_trn.npy', 'processed_data/Y_trn_seeds.npy', num_repeats=8, normalize=False, augment=False)
    # val_dataset = SingleSampleDataset('processed_data/X_val.npy', 'processed_data/Y_val.npy', 'processed_data/Y_val_seeds.npy', num_repeats=8, normalize=False, augment=False)
    train_dataset = DentalCrownDataset('processed_data/X_trn.npy', 'processed_data/Y_trn.npy', 'processed_data/Y_trn_seeds.npy', normalize=False, augment=False)
    val_dataset = DentalCrownDataset('processed_data/X_val.npy', 'processed_data/Y_val.npy', 'processed_data/Y_val_seeds.npy', normalize=False, augment=False)

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, **loader_kwargs)

    model = SeedFormer(feature_dim=1024, decoder_dim=128, num_seeds=64).to(device)
    loss_fn = SeedFormerLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    best_val_loss = float('inf')
    save_path = "best_seedformer_encoder.pth"

    # --- THE LOOP ---
    for epoch in range(NUM_EPOCHS):
        # ================= TRAIN =================
        model.train() # Enable gradients
        total_train_loss = 0.0
        
        # tqdm creates a nice progress bar
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS} [Train]")
        
        for X_batch, Y_batch, seeds_batch in pbar:
            X_batch, Y_batch, seeds_batch = X_batch.to(device), Y_batch.to(device), seeds_batch.to(device)
            
            optimizer.zero_grad()
            Y_pred = model(X_batch)
            pred_pos = Y_pred['final'][:, :, :3]  # First 3 = XYZ
            pred_norm = Y_pred['final'][:, :, 3:] # Last 3 = Normals

            target_pos = Y_batch[:, :, :3]
            target_norm = Y_batch[:, :, 3:] 
            
            total_loss_pos, _, _ = loss_fn(Y_pred, target_pos, seeds_batch)

            # Only apply repulsion to the FINAL output
            loss_repulsion = loss_fn.get_repulsion_loss(pred_pos, k=4, h=REPULSION_RADIUS) 
            loss_norm = loss_fn.cosine_loss(pred_norm, target_norm)

            # Weight it significantly to force the spread
            total_loss = total_loss_pos + (REPULSION_WEIGHT * loss_repulsion) + (NORMALIZATION_WEIGHT * loss_norm)
            
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            # Update metrics
            total_train_loss += total_loss.item()
            pbar.set_postfix({'loss': total_loss.item()}) # Update bar with current batch loss

        avg_train_loss = total_train_loss / len(train_loader)

        # ================= VAL =================
        model.eval() # Disable gradients (Critical!)
        total_val_loss = 0.0
        
        with torch.no_grad(): # Save memory (Critical!)
            for X_batch, Y_batch, seeds_batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS} [Val]"):
                X_batch, Y_batch, seeds_batch = X_batch.to(device), Y_batch.to(device), seeds_batch.to(device)
                
                Y_pred = model(X_batch)
                pred_pos = Y_pred['final'][:, :, :3]  # First 3 = XYZ
                pred_norm = Y_pred['final'][:, :, 3:] # Last 3 = Normals

                target_pos = Y_batch[:, :, :3]
                target_norm = Y_batch[:, :, 3:] 
            
                # Slice :3 just in case data has normals
                total_loss_pos, _, _ = loss_fn(Y_pred, target_pos, seeds_batch)

                # Only apply repulsion to the FINAL output
                loss_repulsion = loss_fn.get_repulsion_loss(pred_pos, k=4, h=REPULSION_RADIUS) 
                loss_norm = loss_fn.cosine_loss(pred_norm, target_norm)

                # Weight it significantly to force the spread
                total_loss = total_loss_pos + (REPULSION_WEIGHT * loss_repulsion) + (NORMALIZATION_WEIGHT * loss_norm)
            
                total_val_loss += total_loss.item()
        
        avg_val_loss = total_val_loss / len(val_loader)

        # ================= LOGGING & SAVING =================
        print(f" END EPOCH {epoch+1}: Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        
        if avg_val_loss < best_val_loss:
            print(f"  >>> New Best Model! (Improved from {best_val_loss:.4f} to {avg_val_loss:.4f})")
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), save_path)
        
        print("-" * 60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train or visualize SeedFormer model')
    parser.add_argument('--visualize', action='store_true', 
                       help='Run in visualization mode instead of training')
    parser.add_argument('--model-path', type=str, default='best_seedformer.pth',
                       help='Path to model weights for visualization (default: best_seedformer.pth)')
    parser.add_argument('--sample-idx', type=int, default=-1,
                       help='Sample index to visualize. Use -1 for best validation sample (default: -1)')
    
    args = parser.parse_args()
    
    if args.visualize:
        visualize_predictions(model_path=args.model_path, sample_idx=args.sample_idx)
    else:
        main()