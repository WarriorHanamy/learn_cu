#!/usr/bin/env python3
"""
Example 1: Display CUDA and TensorRT Information
Shows system information and installed packages
"""

import subprocess
import sys

def main():
    print("=== CUDA and TensorRT Information ===\n")
    
    # Python version
    print(f"Python Version: {sys.version}")
    print()
    
    # Installed packages
    print("Installed GPU-related Packages:")
    packages = ["tensorrt", "cuda-python", "cuda-bindings", "numpy"]
    
    for pkg in packages:
        try:
            result = subprocess.run([sys.executable, "-m", "pip", "show", pkg], 
                                  capture_output=True, text=True, timeout=5)
            if result.returncode == 0:
                for line in result.stdout.split('\n'):
                    if line.startswith('Name:') or line.startswith('Version:'):
                        print(f"  {line}")
        except Exception as e:
            print(f"  {pkg}: Error - {e}")
    
    print()
    
    # Try to import and check versions
    print("Module Versions:")
    try:
        import tensorrt as trt
        print(f"  TensorRT: {trt.__version__}")
    except ImportError as e:
        print(f"  TensorRT: Not installed - {e}")
    
    try:
        import numpy as np
        print(f"  NumPy: {np.__version__}")
    except ImportError as e:
        print(f"  NumPy: Not installed - {e}")
    
    print()
    print("✓ Information gathered successfully!")

if __name__ == "__main__":
    main()
