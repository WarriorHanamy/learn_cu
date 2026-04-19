#!/usr/bin/env python3
"""
Example 3: Array Operations and Data Validation
Demonstrates array manipulation and data integrity checks
"""

import numpy as np
import tensorrt as trt

def main():
    print("=== Array Operations and Data Validation ===\n")
    
    # Create host data
    size = 1000
    host_data = np.arange(size, dtype=np.float32)
    print(f"Created host array with {size} elements")
    print(f"Host data (first 10): {host_data[:10]}")
    print(f"Host data (last 10): {host_data[-10:]}")
    
    # Create a copy for device data (simulating GPU processing)
    print("\nSimulating data transfer between host and device...")
    device_data = host_data.copy()
    
    # Perform operations
    print("\nApplying transformations...")
    device_data = device_data * 2.0  # Scale
    device_data = device_data + 100.0  # Offset
    
    print(f"Transformed data (first 10): {device_data[:10]}")
    print(f"Transformed data (last 10): {device_data[-10:]}")
    
    # Verify data integrity
    expected = host_data * 2.0 + 100.0
    if np.allclose(device_data, expected):
        print("\n✓ Data transfer and transformation successful!")
        print(f"  Min: {device_data.min():.2f}")
        print(f"  Max: {device_data.max():.2f}")
        print(f"  Mean: {device_data.mean():.2f}")
    else:
        print("\n✗ Data mismatch!")

if __name__ == "__main__":
    main()
