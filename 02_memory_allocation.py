#!/usr/bin/env python3
"""
Example 2: Working with NumPy Arrays on GPU
Demonstrates memory management with TensorRT-compatible data
"""

import numpy as np
import tensorrt as trt

def main():
    print("=== GPU-Ready Array Operations ===\n")
    
    logger = trt.Logger(trt.Logger.WARNING)
    
    # Create host arrays
    size = 1024 * 1024
    print(f"Creating NumPy arrays ({size} elements)...")
    
    # Different data types for GPU processing
    array_f32 = np.random.randn(size).astype(np.float32)
    array_f64 = np.random.randn(size).astype(np.float64)
    array_int32 = np.random.randint(0, 100, size).astype(np.int32)
    
    print(f"Array 1 (float32): {array_f32.nbytes / 1e6:.2f} MB")
    print(f"Array 2 (float64): {array_f64.nbytes / 1e6:.2f} MB")
    print(f"Array 3 (int32): {array_int32.nbytes / 1e6:.2f} MB")
    print(f"Total: {(array_f32.nbytes + array_f64.nbytes + array_int32.nbytes) / 1e6:.2f} MB")
    
    # Basic operations
    print(f"\nArray Statistics:")
    print(f"Array 1 - Min: {array_f32.min():.4f}, Max: {array_f32.max():.4f}, Mean: {array_f32.mean():.4f}")
    print(f"Array 3 - Min: {array_int32.min()}, Max: {array_int32.max()}, Mean: {array_int32.mean():.2f}")
    
    print("\n✓ Array creation and basic operations successful!")

if __name__ == "__main__":
    main()
