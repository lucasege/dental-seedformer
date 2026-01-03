import torch
from torch import nn
from encoder import DGCNNEncoder
from second_model import SimplePointNetEncoder
from transformer import PointTransformerBlock
from utils import farthest_point_sample, index_points # The functions we wrote above

class PointUpsampleBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, upsample_factor):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.upsample_factor = upsample_factor

        self.expand_layer = nn.Linear(embed_dim, embed_dim * upsample_factor, bias=False)

        self.transformer = PointTransformerBlock(self.embed_dim, self.num_heads)

    def forward(self, x):
        batch_size, num_points, _ = x.shape
        x = self.expand_layer(x) # (B, num_points, embed_dim * upsample_factor)
        
        x = x.view(batch_size, num_points * self.upsample_factor, self.embed_dim)

        return self.transformer(x)

class SeedFormer(nn.Module):
    """
    Complete model: Encoder + Decoder
    Input: Incomplete scene (4096 points)
    Output: Missing tooth (2048 points)
    """
    def __init__(self, feature_dim=1024, decoder_dim=128, num_seeds=64):
        super().__init__()
        self.num_seeds = num_seeds
        self.decoder_dim = decoder_dim

        # self.encoder = SimplePointNetEncoder(input_dim=6, feature_dim=feature_dim)
        self.encoder = DGCNNEncoder(input_dim=6, feature_dim=feature_dim, k=20)

        self.seed_layer = nn.Linear(feature_dim, num_seeds * decoder_dim)

        self.seed_head = nn.Linear(decoder_dim, 3)

        self.decoder_stages = nn.ModuleList([
            PointUpsampleBlock(decoder_dim, 4, 4),
            PointUpsampleBlock(decoder_dim, 4, 8)
        ])

        self.head = nn.Linear(decoder_dim, 6)
    
    def forward(self, x):
        """
        Args:
            x: (B, 4096, 6) - incomplete scenes
        Returns:
            y_pred: (B, 2048, 6) - predicted missing teeth
        """
        batch_size, _, _ = x.shape

        # Store intermediate outputs for the loss function
        outputs = {}

        features = self.encoder(x) # (B, feature_dim)
        # print(f"Latent Stats: Mean={features.mean().item():.4f}, Std={features.std().item():.4f}, Max={features.max().item():.4f}")

        seeds = self.seed_layer(features) # (B, num_seeds * decoder_dim)
        x = seeds.view(batch_size, self.num_seeds, self.decoder_dim) # (B, num_seeds, decoder_dim)

        outputs['seeds'] = self.seed_head(x)

        for i, layer in enumerate(self.decoder_stages):
            x = layer(x)
            # TODO: explore
            # outputs[f'stage_{i}'] = self.layer_head[i](x)

        # (B, num_points, decoder_dim * num_seeds) -> (B, num_points, 3)
        out = self.head(x)
        outputs['final'] = out

        return outputs

class SeedFormerLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def chamfer_distance(self, pred, target):
        # Your existing CD implementation
        diff = pred.unsqueeze(2) - target.unsqueeze(1)
        dist = torch.sum(diff ** 2, dim=-1)
        min_dist_pred, _ = torch.min(dist, dim=2) 
        min_dist_target, _ = torch.min(dist, dim=1)
        return torch.mean(min_dist_pred) + torch.mean(min_dist_target)
    
    def get_repulsion_loss(self, pred, k=4, h=0.03): # h is the radius
        # 1. Pairwise distance
        dist = torch.cdist(pred, pred, p=2) # (B, N, N)
        
        # 2. Neighbors
        # We want to punish points for being TOO close
        k_dists, _ = torch.topk(dist, k + 1, largest=False, sorted=True)
        nearest_dists = k_dists[:, :, 1:] # Drop self-distance
        
        # 3. Penalty
        # Only penalize if distance < h
        loss = torch.clamp(h - nearest_dists, min=0).mean()
        return loss

    def cosine_loss(self, pred_normals, target_normals):
        # Cosine Similarity: Dot product of normalized vectors
        # If they point in same direction, dot = 1. Loss = 0.
        # If opposite, dot = -1. Loss = 2.

        # 1. Normalize predictions (targets are usually already unit length)
        pred_norm = torch.nn.functional.normalize(pred_normals, dim=-1)

        # 2. Dot Product
        # (B, N, 3) * (B, N, 3) -> sum -> (B, N)
        cosine = torch.sum(pred_norm * target_normals, dim=-1)

        # 3. Loss = 1 - cosine (range 0 to 2)
        return torch.mean(1 - cosine)

    def forward(self, outputs, targets, seeds_targets):
        """
        outputs: dict containing 'seeds' (B, 64, 3) and 'final' (B, 2048, 3)
        targets: ground truth (B, 2048, 3)
        seeds_targets: ground truth seeds (B, 64, 3)
        """
        
        # 1. Loss on Final Output (The Standard Exam)
        loss_final = self.chamfer_distance(outputs['final'][:, :, :3], targets)
        
        # 2. Loss on Seeds (The Pop Quiz)
        # We need to compare 64 seeds to the Ground Truth.
        # But we must pick the BEST 64 points from GT to compare against.
        
        # # Use FPS to sample 64 points from the Ground Truth
        # # (B, 64) indices
        # fps_idx = farthest_point_sample(targets, npoint=64) 
        
        # # Gather the actual coordinates
        # # (B, 64, 3)
        # target_seeds = index_points(targets, fps_idx) 
        
        # Calculate CD between Generated Seeds and Sampled GT
        loss_seeds = self.chamfer_distance(outputs['seeds'][:, :, :3], seeds_targets)
        
        # 3. Combine
        # The paper usually weights these. Seeds are critical early on.
        # Let's weight them equally for now.
        total_loss = loss_final + loss_seeds
        
        return total_loss, loss_final, loss_seeds


def test():
    model = SeedFormer(input_points=4096, output_points=2048, feature_dim=1024, num_seeds=64)
    input = torch.randn(2, 4096, 6) # (B, num_points, C)
    out = model(input)
    assert out.shape == (2, 2048, 3) # (B, num_points, C)
    print(out.shape)

if __name__ == "__main__":
    test()