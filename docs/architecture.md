# Architecture Details

Technical documentation for the dental crown generation model.

## Overview

```
Jaw Scan (2048 pts × 6 features)
          ↓
    DGCNN Encoder
          ↓
  Latent Vector (1024)
          ↓
   SeedFormer Decoder
          ↓
Crown Prediction (2048 pts × 6 features)
```

## DGCNN Encoder

**Purpose**: Extract global geometric features from jaw scan context.

### Architecture

| Layer | Input → Output | Description |
|-------|---------------|-------------|
| EdgeConv 1 | 6 → 64 | k-NN graph (k=20), GroupNorm, LeakyReLU |
| EdgeConv 2 | 64 → 64 | Dynamic graph reconstruction |
| EdgeConv 3 | 64 → 128 | Increasing receptive field |
| EdgeConv 4 | 128 → 256 | High-level features |
| Aggregation | 512 → 1024 | Concat + Conv1d |
| Global Pool | 1024 → 1024 | Max pool over points |

### Key Design Choices

- **GroupNorm instead of BatchNorm**: More stable for small batch sizes on MPS
- **k=20 neighbors**: Balance between local detail and compute cost
- **Multi-scale concatenation**: Preserves both low-level and high-level features

## SeedFormer Decoder

**Purpose**: Progressively upsample latent vector to dense point cloud.

### Stages

1. **Seed Generation**: Linear projection (1024 → 64×128), predict 64 seed positions
2. **Stage 1**: 4× upsampling (64 → 256 points)
3. **Stage 2**: 8× upsampling (256 → 2048 points)

### PointUpsampleBlock

```python
PointUpsampleBlock(embed_dim=128, num_heads=4, upsample_factor):
    1. Linear expansion: embed_dim → embed_dim × upsample_factor
    2. Self-attention: PointTransformerBlock
    3. Cross-attention: Query encoder context for geometric guidance
```

### PointTransformerBlock

```python
PointTransformerBlock(embed_dim=128, num_heads=4):
    1. LayerNorm + Multi-head self-attention + Residual
    2. LayerNorm + MLP (4× expansion) + Residual
```

## Loss Function

### Total Loss
```
Total = CD_final + CD_seeds + (0.5 × Repulsion) + (1.0 × Cosine)
```

### Components

| Loss | Purpose | Formula |
|------|---------|---------|
| Chamfer Distance | Shape matching | Σ min_dist(pred→target) + Σ min_dist(target→pred) |
| Repulsion | Prevent clustering | clamp(h - k-NN_dist, 0) for h=0.02, k=20 |
| Cosine | Normal alignment | 1 - cos(pred_normal, target_normal) |

## Data Pipeline

### Preprocessing

1. **PCA Alignment**: Align scenes using tooth covariance matrix
2. **Centering**: Tooth centroid at origin
3. **Scaling**: Max radius ≤ 1.0
4. **FPS Seeds**: Precompute 64 farthest-point samples from ground truth

### Runtime Augmentation (optional)

- Z-axis rotation (±15°)
- Small translation (±0.1)
- Scale jitter (0.95-1.05)

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Batch Size | 2 |
| Learning Rate | 1e-3 (Adam) |
| Gradient Clipping | max_norm=1.0 |
| Device | MPS (Apple Silicon) |

## Key Insights

### What Works
- DGCNN captures multi-tooth context well
- Transformer upsampling enables geometric reasoning
- Multi-component loss addresses multiple objectives

### Trade-offs
- **Quality vs Speed**: Higher k = better quality but slower
- **Uniformity vs Accuracy**: Strong repulsion = uniform but may increase CD
- **Input Resolution**: More points = better context but 4× slower

## References

- DGCNN: Wang et al., "Dynamic Graph CNN for Learning on Point Clouds" (2019)
- SeedFormer: Zhou et al., "SeedFormer: Patch Seeds based Point Cloud Completion" (2022)
