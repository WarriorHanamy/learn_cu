# CUDA-Python Examples

This repository contains simple CUDA-Python and TensorRT examples for learning GPU programming.

## System Information

- **Python CUDA Version**: 13.2.0
- **TensorRT Version**: 10.3.0
- **CUDA Bindings Version**: 13.2.0
- **Python Version**: 3.10.12
- **NumPy Version**: 1.21.5

## Examples

### 01_cuda_info.py
Display system information:
- Python version
- Installed GPU-related packages
- Module versions (TensorRT, NumPy)

**Run with:**
```bash
python3 01_cuda_info.py
```

**Output:** Shows all installed GPU packages and their versions

### 02_memory_allocation.py
Demonstrates GPU-ready array operations:
- Creating NumPy arrays with different data types
- Array memory usage statistics
- Statistical analysis (min, max, mean)

**Run with:**
```bash
python3 02_memory_allocation.py
```

**Output:** Memory statistics for float32, float64, and int32 arrays

### 03_host_device_transfer.py
Shows data transfer simulation and validation:
- Creating arrays on host (CPU)
- Simulating GPU operations
- Verifying data integrity with transformations

**Run with:**
```bash
python3 03_host_device_transfer.py
```

**Output:** Array transformations with verification

### 04_tensorrt_basic.py
Basic TensorRT network creation:
- Creating a TensorRT builder
- Defining a simple network with identity layer
- Building a serialized engine
- Setting up optimization profiles

**Run with:**
```bash
python3 04_tensorrt_basic.py
```

**Output:** Successfully built TensorRT engine

### 05_tensorrt_inference.py
TensorRT engine inference with GPU memory:
- Creating a TensorRT network with identity layer
- Building an execution context
- Running 1000 consecutive inferences
- Timing and performance statistics
- GPU memory allocation (attempted via CUDA bindings)

**Run with:**
```bash
python3 05_tensorrt_inference.py
```

**Output:** 1000 inference runs with timing metrics (~700K inferences/sec)

### 06_cuda_memory_inference.py (Advanced)
TensorRT inference with CUDA memory and performance benchmark:
- Creating TensorRT network with ReLU activation
- Attempting actual CUDA GPU memory allocation
- Running 1000 timed inference cycles
- Detailed performance statistics:
  - Average/min/max latency per inference
  - 95th percentile latency
  - Throughput (inferences/second)
  - Output verification

**Run with:**
```bash
python3 06_cuda_memory_inference.py
```

**Output:** Comprehensive performance benchmark with detailed metrics (~250K inferences/sec with ReLU)

## Quick Start

Run all examples:
```bash
python3 01_cuda_info.py
python3 02_memory_allocation.py
python3 03_host_device_transfer.py
python3 04_tensorrt_basic.py
python3 05_tensorrt_inference.py
python3 06_cuda_memory_inference.py
```

## Dependencies

- `tensorrt` (10.3.0)
- `cuda-python` (13.2.0)
- `cuda-bindings` (13.2.0)
- `numpy`

All are already installed in your environment!

## Next Steps

These basic examples provide a foundation for:
- Understanding CUDA memory management concepts
- Learning TensorRT API fundamentals
- Building efficient GPU inference pipelines
- Integrating with deep learning frameworks

You can extend these examples with:
- Custom CUDA kernels via JIT compilation
- Advanced memory optimization techniques
- Multi-stream concurrent execution
- Quantization and optimization for TensorRT models
- Integration with PyTorch or TensorFlow models

## Additional Resources

- [CUDA-Python Documentation](https://docs.nvidia.com/cuda/cuda-python/)
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [TensorRT API Reference](https://docs.nvidia.com/deeplearning/tensorrt/api/python_api/)

