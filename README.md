# Dental Crown Point Cloud Dataset

## Dataset Description

This dataset contains 3D point cloud data for **dental crown reconstruction/completion** tasks.

### Train/Validation Split

The dataset is split into **training** and **validation** sets:

- **`trn`** = **Training set** (used to train your model)
  - `X_trn.npy`: 1343 incomplete scenes for training
  - `Y_trn.npy`: 1343 corresponding missing teeth for training

- **`val`** = **Validation set** (used to evaluate model performance during training)
  - `X_val.npy`: 1343 incomplete scenes for validation
  - `Y_val.npy`: 1343 corresponding missing teeth for validation

**Total**: 2686 samples (1343 training + 1343 validation)

This is a standard machine learning practice:
- **Training set**: Your model learns from this data
- **Validation set**: Used to check how well your model generalizes to unseen data (helps prevent overfitting)

### Data Structure

**X (Input - Incomplete Scenes):**
- **Shape per file**: `(1343, 4096, 6)` (1343 samples × 4096 points × 6 features)
- **Description**: Scenes of dental point clouds **WITH a missing tooth**
- **Features per point**:
  - `[x, y, z]`: 3D coordinates (in millimeters, range approximately -64 to 55 mm)
  - `[nx, ny, nz]`: Surface normal vector (normalized unit vectors)

**Y (Target - Missing Tooth):**
- **Shape per file**: `(1343, 2048, 6)` (1343 samples × 2048 points × 6 features)
- **Description**: The **MISSING TOOTH** point cloud that should be reconstructed
- **Features per point**: Same structure as X - `[x, y, z, nx, ny, nz]`
- **Point count**: 2048 points per missing tooth (half of X's 4096 points)

### Key Characteristics

- **Data type**: `float16` (memory efficient, but consider converting to `float32` for training to improve numerical stability and precision during gradient computations)
- **Coordinate range**: Approximately -64 to 55 mm
- **Normal vectors**: Already normalized (unit length ~1.0)
- **Spatial relationship**: Missing tooth (Y) is spatially close to the incomplete scene (X), with centers typically 1-2 mm apart
- **Point cloud sizes**: 
  - Input (X): 4096 points
  - Output (Y): 2048 points

### Task

**Point Cloud Completion/Reconstruction**: Given an incomplete dental scene (X) with a missing tooth, predict the missing tooth point cloud (Y).

---

## Getting Started

### 1. Data Analysis

Run the analysis script to understand your data:

```bash
python3 data_analysis.py
```

This will:
- Display dataset statistics
- Visualize sample point clouds
- Analyze spatial relationships
- Generate visualization images

### 2. Data Processing

**Option A: NumPy-only version** (no dependencies):
```bash
python3 process_data_numpy.py
```

**Option B: PyTorch version** (requires PyTorch):
```bash
pip install torch
python3 process_data.py
```

Both scripts demonstrate:
- Data loading and normalization
- Data augmentation (rotation, translation, scaling)
- Chamfer distance calculation
- Farthest Point Sampling (FPS)

---

## Processing Pipeline Recommendations

### 1. Data Preprocessing

- **Normalize coordinates**: Zero-mean, unit-variance or scale to [-1, 1]
- **Convert data type**: Consider `float16` → `float32` for better precision
- **Verify normals**: Normal vectors should be unit length (already normalized)

### 2. Model Architecture Options

Popular architectures for point cloud completion:

- **PointNet/PointNet++**: Classic point cloud processing networks
- **PCN (Point Completion Network)**: Specifically designed for completion tasks
- **FoldingNet**: Generative model for point clouds
- **Transformer-based models**: For sequence-to-sequence point generation
- **Graph Neural Networks**: To model point relationships
- **PoinTr**: Transformer-based point cloud completion

### 3. Loss Functions

- **Chamfer Distance**: Fast and commonly used, measures bidirectional distance
- **Earth Mover's Distance (EMD)**: More accurate but computationally expensive
- **L2 distance**: Simple coordinate-based loss
- **Normal vector loss**: If surface quality matters

### 4. Data Augmentation

- Random rotation around vertical (Z) axis
- Random translation (small amounts)
- Random scaling (if appropriate for dental data)
- Point cloud subsampling/upsampling using FPS

### 5. Training Considerations

- **Batch size**: Keep small (4-8) due to memory constraints with large point clouds
- **Point cloud size mismatch**: Handle 4096 → 2048 point reduction
- **FPS**: Use Farthest Point Sampling for consistent point selection
- **Memory**: Point clouds are memory-intensive; monitor GPU/CPU usage

---

## File Structure

```
Crown Toy Dataset/
├── X_trn.npy          # Training incomplete scenes (1343, 4096, 6)
├── X_val.npy          # Validation incomplete scenes (1343, 4096, 6)
├── Y_trn.npy          # Training missing teeth (1343, 2048, 6)
├── Y_val.npy          # Validation missing teeth (1343, 2048, 6)
├── data_analysis.py   # Data exploration and visualization
├── process_data.py    # PyTorch data processing (requires torch)
├── process_data_numpy.py  # NumPy-only data processing
└── README.md          # This file
```

---

## Example Usage

### Basic Data Loading

```python
import numpy as np

# Load data
X_trn = np.load('X_trn.npy')  # (1343, 4096, 6)
Y_trn = np.load('Y_trn.npy')  # (1343, 2048, 6)

# Extract coordinates and normals
X_coords = X_trn[0, :, :3]     # First sample, all points, xyz
X_normals = X_trn[0, :, 3:6]   # First sample, all points, normals
```

### Normalization

```python
# Global normalization
mean = X_trn[:, :, :3].mean()
std = X_trn[:, :, :3].std()
X_normalized = (X_trn[:, :, :3] - mean) / std
```

### Visualization

Use the `data_analysis.py` script which includes 3D visualization using matplotlib.

**Note**: If visualizations look unusual (e.g., "two halves of a mouth facing each other"), there may be a coordinate system issue. Run `improved_visualization.py` to:
- View the data from multiple angles
- Try different coordinate transformations
- Check for coordinate system symmetry issues

---

## Next Steps

1. **Explore the data**: Run `data_analysis.py` to visualize samples
2. **Set up preprocessing**: Use `process_data_numpy.py` or `process_data.py`
3. **Choose architecture**: Select a point cloud completion model
4. **Implement training**: Set up training loop with appropriate loss function
5. **Evaluate**: Use Chamfer Distance or EMD for evaluation
6. **Visualize results**: Compare predicted vs. ground truth point clouds

---

## Notes

- The dataset appears to have both training and validation sets with the same number of samples (1343 each)
- Missing tooth point clouds (Y) are spatially close to the incomplete scenes (X)
- Normal vectors are already normalized, which is good for training
- Consider the dental context: rotations should probably be limited to vertical axis only
- Point count reduction (4096 → 2048) suggests the model needs to learn to downsample or generate fewer points

