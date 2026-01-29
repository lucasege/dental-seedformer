# Dental Crown Point Cloud Generation

Generate 3D dental crown point clouds from jaw scan context using a seedformer architecture (https://arxiv.org/pdf/2207.10315).

Given a dental scan showing neighboring teeth and the gap where a tooth is missing, this model predicts the 3D geometry of a crown that would fit in that space.

This repo is a PoC with a small dataset (1k samples) just to see what was possible. Results weren't great, but this was mostly for learning. To take this project to production I would:
1. Pre-train a generic seedformer model on a larger public dataset (not just teeth, all shapes/geometries)
2. Fine tune the model with my smaller dental data set
3. Utilize a simpler loss function (chamfer distance + some normalization loss)

## Results

| Ground Truth | Seeds | Prediction |
|:---:|:---:|:---:|
| ![Ground Truth](images/ground_truth.png) | ![Seeds](images/seeds.png) | ![Prediction](images/prediction.png) |
| Target crown | 64 seed points | Final output (2048 pts) |

## Architecture

The model uses a **DGCNN encoder** to extract features from the jaw context and a **SeedFormer decoder** to progressively generate the crown point cloud.

```
Jaw Scan (2048 pts)  →  DGCNN Encoder  →  Latent (1024)  →  SeedFormer Decoder  →  Crown (2048 pts)
```

### Encoder: DGCNN
- Dynamic Graph CNN with k-NN edge convolutions
- Captures multi-scale local geometry
- Handles variable tooth configurations

### Decoder: SeedFormer
- Generates 64 seed points from latent vector
- Transformer-based progressive upsampling (64 → 256 → 2048)
- Cross-attention to encoder features at each stage

### Loss Function
- **Chamfer Distance**: Point cloud similarity
- **Repulsion Loss**: Prevents point clustering
- **Cosine Loss**: Normal alignment

## Usage

### Training
```bash
python train.py
```

### Visualization
```bash
# Visualize best validation sample
python train.py --visualize

# Visualize specific sample
python train.py --visualize --model-path best_model.pth --sample-idx 5
```

## Project Structure

```
├── train.py              # Main training script
├── model/
│   ├── encoder.py        # DGCNN encoder
│   ├── decoder.py        # SeedFormer decoder + loss
│   ├── transformer.py    # Point transformer block
│   └── attention.py      # Self-attention implementation
├── data/
│   ├── dataset.py        # PyTorch dataset classes
│   └── preprocessing.py  # Data alignment & normalization
├── utils/
│   ├── point_cloud.py    # FPS sampling utilities
│   ├── visualization.py  # 3D visualization (Open3D)
│   └── metrics.py        # Point spacing metrics
├── archive/              # Old model iterations
├── docs/
│   └── architecture.md   # Technical details
└── images/               # Result images
```

## Data Format

- **Input (X)**: Jaw scan with missing tooth region (2048 points × 6 features: XYZ + normals)
- **Output (Y)**: Crown point cloud (2048 points × 6 features: XYZ + normals)
- **Seeds**: Precomputed FPS samples for decoder guidance (64 points × 3)

Data is preprocessed with PCA alignment and normalized to [-1, 1] range.

## Requirements

- Python 3.8+
- PyTorch
- Open3D (visualization)
- NumPy
- tqdm

## References

- **DGCNN**: Wang et al., "Dynamic Graph CNN for Learning on Point Clouds" (2019)
- **SeedFormer**: Zhou et al., "SeedFormer: Patch Seeds based Point Cloud Completion" (2022)
