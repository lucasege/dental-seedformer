"""
Quick data validation to ensure the data is correct for ML training.
This checks the important things programmatically without relying on visualization.
"""

import numpy as np

def validate_data():
    """Validate that the data is correct for training"""
    print("=== Data Validation for ML Training ===\n")
    
    # Load data
    X_trn = np.load('X_trn.npy')
    X_val = np.load('X_val.npy')
    Y_trn = np.load('Y_trn.npy')
    Y_val = np.load('Y_val.npy')
    
    all_checks_passed = True
    
    # Check 1: Shapes are correct
    print("✓ Check 1: Data shapes")
    expected_X_shape = (1343, 4096, 6)
    expected_Y_shape = (1343, 2048, 6)
    
    shapes_ok = (
        X_trn.shape == expected_X_shape and
        X_val.shape == expected_X_shape and
        Y_trn.shape == expected_Y_shape and
        Y_val.shape == expected_Y_shape
    )
    
    if shapes_ok:
        print("  PASS: All shapes are correct")
        print(f"    X_trn: {X_trn.shape}")
        print(f"    X_val: {X_val.shape}")
        print(f"    Y_trn: {Y_trn.shape}")
        print(f"    Y_val: {Y_val.shape}")
    else:
        print("  FAIL: Shape mismatch!")
        all_checks_passed = False
    
    # Check 2: No NaN or Inf values
    print("\n✓ Check 2: Data quality (NaN/Inf)")
    has_nan = np.isnan(X_trn).any() or np.isnan(X_val).any() or np.isnan(Y_trn).any() or np.isnan(Y_val).any()
    has_inf = np.isinf(X_trn).any() or np.isinf(X_val).any() or np.isinf(Y_trn).any() or np.isinf(Y_val).any()
    
    if not has_nan and not has_inf:
        print("  PASS: No NaN or Inf values found")
    else:
        print("  FAIL: Found NaN or Inf values!")
        if has_nan:
            print(f"    NaN count - X_trn: {np.isnan(X_trn).sum()}, Y_trn: {np.isnan(Y_trn).sum()}")
        if has_inf:
            print(f"    Inf count - X_trn: {np.isinf(X_trn).sum()}, Y_trn: {np.isinf(Y_trn).sum()}")
        all_checks_passed = False
    
    # Check 3: Normal vectors are normalized (approximately)
    print("\n✓ Check 3: Normal vectors")
    X_normals = X_trn[:, :, 3:6]
    Y_normals = Y_trn[:, :, 3:6]
    
    X_normal_lengths = np.linalg.norm(X_normals, axis=2)
    Y_normal_lengths = np.linalg.norm(Y_normals, axis=2)
    
    X_normal_mean = X_normal_lengths.mean()
    Y_normal_mean = Y_normal_lengths.mean()
    
    # Check if normals are close to unit length (within 10%)
    normals_ok = (0.9 < X_normal_mean < 1.1) and (0.9 < Y_normal_mean < 1.1)
    
    if normals_ok:
        print(f"  PASS: Normal vectors are normalized")
        print(f"    X normals mean length: {X_normal_mean:.4f}")
        print(f"    Y normals mean length: {Y_normal_mean:.4f}")
    else:
        print("  WARNING: Normal vectors may not be properly normalized")
        print(f"    X normals mean length: {X_normal_mean:.4f}")
        print(f"    Y normals mean length: {Y_normal_mean:.4f}")
    
    # Check 4: Spatial relationship (Y should be near X)
    print("\n✓ Check 4: Spatial relationship")
    X_centers = X_trn[:, :, :3].mean(axis=1)  # Center of each scene
    Y_centers = Y_trn[:, :, :3].mean(axis=1)  # Center of each tooth
    
    distances = np.linalg.norm(X_centers - Y_centers, axis=1)
    mean_distance = distances.mean()
    max_distance = distances.max()
    
    # Teeth should be close to scenes (within reasonable distance)
    # Using 10mm as a reasonable threshold
    spatial_ok = mean_distance < 10.0
    
    if spatial_ok:
        print(f"  PASS: Missing teeth are spatially close to scenes")
        print(f"    Mean distance: {mean_distance:.2f} mm")
        print(f"    Max distance: {max_distance:.2f} mm")
    else:
        print("  WARNING: Some missing teeth are far from scenes")
        print(f"    Mean distance: {mean_distance:.2f} mm")
        print(f"    Max distance: {max_distance:.2f} mm")
    
    # Check 5: Data ranges are reasonable
    print("\n✓ Check 5: Data ranges")
    X_coords = X_trn[:, :, :3]
    Y_coords = Y_trn[:, :, :3]
    
    print(f"  X coordinates: [{X_coords.min():.2f}, {X_coords.max():.2f}]")
    print(f"  Y coordinates: [{Y_coords.min():.2f}, {Y_coords.max():.2f}]")
    print(f"  Normal vectors: [{X_normals.min():.2f}, {X_normals.max():.2f}]")
    
    # Check 6: Training/validation split
    print("\n✓ Check 6: Train/Val split")
    print(f"  Training samples: {len(X_trn)}")
    print(f"  Validation samples: {len(X_val)}")
    print(f"  Split ratio: {len(X_trn) / (len(X_trn) + len(X_val)):.2%} train")
    
    # Check 7: Data type
    print("\n✓ Check 7: Data type")
    print(f"  X dtype: {X_trn.dtype}")
    print(f"  Y dtype: {Y_trn.dtype}")
    if X_trn.dtype == np.float16:
        print("  NOTE: float16 detected - consider converting to float32 for training")
    
    # Summary
    print("\n" + "="*50)
    if all_checks_passed:
        print("✓ ALL CRITICAL CHECKS PASSED")
        print("\nYour data is ready for ML training!")
        print("You can proceed with model development.")
    else:
        print("⚠ SOME CHECKS FAILED")
        print("Please review the issues above before training.")
    print("="*50)
    
    return all_checks_passed

if __name__ == "__main__":
    validate_data()

