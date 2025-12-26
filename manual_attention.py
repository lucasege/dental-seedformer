import torch
import unittest
from torch import nn

# Multi headed self attention
class ManualSelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()

        if embed_dim % num_heads != 0:
            raise ValueError(f"Embedding dim {embed_dim} must be divisible by heads {num_heads}")

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.Q = nn.Linear(embed_dim, embed_dim, bias=False)
        self.K = nn.Linear(embed_dim, embed_dim, bias=False)
        self.V = nn.Linear(embed_dim, embed_dim, bias=False)

        self.out = nn.Linear(embed_dim, embed_dim, bias=False)

    def forward(self, x):
        batch_size, num_points, _ = x.shape

        q = self.Q(x) # (B, num_points, embed_dim)
        k = self.K(x) # (B, num_points, embed_dim)
        v = self.V(x) # (B, num_points, embed_dim)

        q = q.view(batch_size, num_points, self.num_heads, self.head_dim).transpose(1, 2) # (B, num_heads, N, head_dim)
        k = k.view(batch_size, num_points, self.num_heads, self.head_dim).transpose(1, 2) # (B, num_heads, N, head_dim)
        v = v.view(batch_size, num_points, self.num_heads, self.head_dim).transpose(1, 2) # (B, num_heads, N, head_dim)

        wei = q @ k.transpose(-2, -1) / (self.head_dim ** 0.5)
        wei = wei.softmax(dim=-1)
        wei = wei @ v

        # Transpose back: (B, N, num_heads, head_dim) -> (B, N, embed_dim)
        out = wei.transpose(1, 2).contiguous().view(batch_size, num_points, self.embed_dim)

        return self.out(out)

class TestManualAttention(unittest.TestCase):
    def setUp(self):
        self.batch_size = 2
        self.num_points = 64
        self.embed_dim = 128
        self.num_heads = 4
        
        # Create the module
        self.model = ManualSelfAttention(self.embed_dim, self.num_heads)
        self.input_tensor = torch.randn(self.batch_size, self.num_points, self.embed_dim)

    def test_output_shape(self):
        # TODO: should this be taking in batches?
        """Test 1: Does the output come out the same size it went in?"""
        output = self.model(self.input_tensor)
        self.assertEqual(output.shape, (self.batch_size, self.num_points, self.embed_dim),
                         f"Shape mismatch! Expected {self.input_tensor.shape}, got {output.shape}")

    def test_permutation_equivariance(self):
        """
        Test 2: If I swap Point 1 and Point 2 in the input, 
        Point 1 and Point 2 should just swap in the output.
        (The values shouldn't change, just their positions).
        """
        # Create data where point 0 and 1 are distinct
        x = torch.randn(1, 10, 32) 
        model = ManualSelfAttention(32, 4)
        
        # Original pass
        out_original = model(x)
        
        # Swap input rows 0 and 1
        x_swapped = x.clone()
        x_swapped[:, [0, 1]] = x_swapped[:, [1, 0]]
        
        # Swapped pass
        out_swapped = model(x_swapped)
        
        # Check if output rows 0 and 1 are also swapped versions of original
        row0_is_row1 = torch.allclose(out_original[:, 0], out_swapped[:, 1], atol=1e-5)
        row1_is_row0 = torch.allclose(out_original[:, 1], out_swapped[:, 0], atol=1e-5)
        
        self.assertTrue(row0_is_row1 and row1_is_row0, 
                        "Attention is not permutation equivariant! Did you accidentally mix batch/sequence dims?")

    def test_masking_mechanics(self):
        """Test 3: Does it handle batches independently? (Batch 1 shouldn't affect Batch 2)"""
        # Batch 1 is all zeros, Batch 2 is random
        x = torch.randn(2, 10, 32)
        x[0] = 0.0 # Zero out first batch
        
        model = ManualSelfAttention(32, 4)
        out = model(x)
        
        # Output for batch 0 should be zeros (if bias is 0) or constant
        # Realistically, Q*K will be 0, Softmax will be uniform, V is 0 -> Output 0
        # (Assuming no bias in Linear layers for this strict check, but checking strictly small values works)
        self.assertTrue(torch.allclose(out[0], torch.zeros_like(out[0]), atol=1.0),
                        "Batch leakage detected! Batch index 0 was affected by Batch index 1.")

if __name__ == '__main__':
    unittest.main()