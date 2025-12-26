import torch
from torch import nn
from second_model import SimplePointNetEncoder
from transformer import PointTransformerBlock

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

        self.encoder = SimplePointNetEncoder(input_dim=6, feature_dim=feature_dim)

        self.seed_layer = nn.Linear(feature_dim, num_seeds * decoder_dim)

        self.decoder_stages = nn.ModuleList([
            PointUpsampleBlock(decoder_dim, 4, 4),
            PointUpsampleBlock(decoder_dim, 4, 8)
        ])

        self.head = nn.Linear(decoder_dim, 3)
    
    def forward(self, x):
        """
        Args:
            x: (B, 4096, 6) - incomplete scenes
        Returns:
            y_pred: (B, 2048, 6) - predicted missing teeth
        """
        batch_size, _, _ = x.shape

        features = self.encoder(x) # (B, feature_dim)

        seeds = self.seed_layer(features) # (B, num_seeds * decoder_dim)

        x = seeds.view(batch_size, self.num_seeds, self.decoder_dim) # (B, num_seeds, decoder_dim)

        for layer in self.decoder_stages:
            x = layer(x)

        # (B, num_points, decoder_dim * num_seeds) -> (B, num_points, 3)
        out = self.head(x)

        return out


def test():
    model = SeedFormer(input_points=4096, output_points=2048, feature_dim=1024, num_seeds=64)
    input = torch.randn(2, 4096, 6) # (B, num_points, C)
    out = model(input)
    assert out.shape == (2, 2048, 3) # (B, num_points, C)
    print(out.shape)

if __name__ == "__main__":
    test()