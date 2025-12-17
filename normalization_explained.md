# Normalization Explained

## What is Normalization?

**Normalization** scales your data to a standard range/distribution. For point clouds, this typically means:

1. **Zero-mean normalization** (also called standardization):
   - Formula: `(x - mean) / std`
   - Centers data around 0 with unit variance
   - Your data values become roughly in range [-3, 3] (most within [-2, 2])

2. **Min-max normalization** (alternative):
   - Formula: `(x - min) / (max - min)`
   - Scales data to [0, 1] range

## Why Normalize?

### ✅ **You SHOULD normalize when:**

1. **Using neural networks** (especially deep learning):
   - Large coordinate values (like your -64 to 55 mm) can cause:
     - Gradient explosion/vanishing
     - Slow or unstable training
     - Poor convergence
   - Normalized data trains faster and more stably

2. **Using gradient-based optimization**:
   - SGD, Adam, etc. work better with normalized inputs
   - Learning rates are easier to tune

3. **Features have very different scales**:
   - If X, Y, Z had different ranges, normalization helps
   - Your data: X span ~23mm, Y span ~25mm, Z span ~31mm (similar, but normalization still helps)

4. **Using certain loss functions**:
   - Some losses (like Chamfer Distance) can be sensitive to scale
   - Normalization makes loss values more interpretable

### ❌ **You DON'T need normalization when:**

1. **Using tree-based models** (Random Forest, XGBoost):
   - These are scale-invariant

2. **Using distance-based methods** (KNN, clustering):
   - Actually, you might still want it for consistent distance calculations

3. **Your model architecture handles it**:
   - Some models have built-in normalization layers (BatchNorm, LayerNorm)

4. **You want to preserve absolute coordinates**:
   - If your task requires exact millimeter values
   - But you can always denormalize predictions later

## For Your Dental Crown Task

**Recommendation: KEEP normalization** because:
- ✅ You're likely using neural networks (PointNet, PCN, etc.)
- ✅ Your coordinates range from -64 to 55 mm (relatively large)
- ✅ Normalization will help training stability
- ✅ You can always convert predictions back to original scale

**When to remove it:**
- If you're just doing exploratory analysis
- If you're using models that don't need it
- If you want to preserve exact coordinate values during processing

## Implementation Notes

The current code normalizes **coordinates only**, not normal vectors:
- Coordinates: `(x, y, z - mean) / std`
- Normals: Left as-is (already normalized to unit length)

This is correct! Normal vectors should stay as unit vectors.

