#!/usr/bin/env python3
"""
Example 6: TensorRT Inference with Real CUDA Memory Allocation
Demonstrates actual GPU memory allocation using CUDA driver API
"""

import tensorrt as trt
import numpy as np
import time
import ctypes

def main():
    print("=== TensorRT Inference with CUDA GPU Memory ===\n")
    
    logger = trt.Logger(trt.Logger.WARNING)
    
    # Build network
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    
    # Define input: shape (batch_size, 10)
    input_tensor = network.add_input("input", trt.float32, (1, 10))
    print("Created input layer: shape (1, 10)")
    
    # Add activation layer for more realistic operation
    activation = network.add_activation(input_tensor, trt.ActivationType.RELU)
    print("Added ReLU activation layer")
    
    # Mark output
    output = activation.get_output(0)
    output.name = "output"
    network.mark_output(output)
    
    # Build configuration
    config = builder.create_builder_config()
    profile = builder.create_optimization_profile()
    profile.set_shape("input", (1, 10), (1, 10), (1, 10))
    config.add_optimization_profile(profile)
    
    print("\nBuilding TensorRT engine...")
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine:
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(serialized_engine)
        return engine
    else:
        raise RuntimeError("Failed to build engine")


def main():
    print("=== TensorRT Inference with CUDA Memory Management ===\n")
    
    # Build engine with ReLU activation
    engine = build_engine()
    print("✓ Engine built successfully!")
    
    # Create execution context
    context = engine.create_execution_context()
    print("✓ Execution context created")
    
    # Allocate pinned host and GPU device memory
    print("\n=== CUDA Memory Allocation ===")
    inputs, outputs, bindings, stream = allocate_buffers(engine)
    print(f"✓ Allocated memory: {len(inputs)} input(s), {len(outputs)} output(s)")
    print(f"  Input buffer:  {inputs[0].nbytes} bytes (pinned host + GPU device)")
    print(f"  Output buffer: {outputs[0].nbytes} bytes (pinned host + GPU device)")
    
    # Prepare test data with mix of positive and negative values
    input_data = np.array([[-2.0, 1.5, -0.5, 3.0, -1.0, 2.0, -3.0, 0.5, 1.0, -0.1]], dtype=np.float32)
    print(f"\n=== Input Data (ReLU test) ===")
    print(f"Input: {input_data[0]}")
    
    # Copy data to pinned host memory
    np.copyto(inputs[0].host, input_data.flat)
    print("✓ Data copied to pinned host buffer")
    
    # Transfer to GPU
    print("\n=== GPU Data Transfer ===")
    memcpy_host_to_device(inputs[0].device, inputs[0].host)
    print("✓ Data transferred to GPU memory (HtoD)")
    
    # Timing inference runs with CUDA stream
    print(f"\n=== Running Inference 1000 Times ===")
    num_runs = 1000
    inference_times = []
    
    print("Starting benchmark with CUDA stream synchronization...")
    start_total = time.perf_counter()
    
    for i in range(num_runs):
        run_start = time.perf_counter()
        
        # Run inference with proper CUDA stream management
        # Includes memory transfers and kernel execution
        do_inference(context, engine, bindings, inputs, outputs, stream)
        
        run_time = (time.perf_counter() - run_start) * 1000  # ms
        inference_times.append(run_time)
        
        if (i + 1) % 250 == 0:
            print(f"  Completed {i + 1}/{num_runs} runs ({(i+1)/num_runs*100:.1f}%)")
    
    total_time = time.perf_counter() - start_total
    inference_times = np.array(inference_times)
    
    # Performance analysis
    print(f"\n=== Inference Performance Statistics ===")
    print(f"Total inference runs: {num_runs}")
    print(f"Total execution time: {total_time:.6f} seconds")
    
    print(f"\nLatency per inference:")
    print(f"  Average: {inference_times.mean():.6f} ms")
    print(f"  Median: {np.median(inference_times):.6f} ms")
    print(f"  Min: {inference_times.min():.6f} ms")
    print(f"  Max: {inference_times.max():.6f} ms")
    print(f"  Std Dev: {inference_times.std():.6f} ms")
    print(f"  95th percentile: {np.percentile(inference_times, 95):.6f} ms")
    print(f"  99th percentile: {np.percentile(inference_times, 99):.6f} ms")
    
    print(f"\nThroughput:")
    print(f"  Inferences/second: {num_runs / total_time:.2f}")
    print(f"  Inferences/millisecond: {num_runs / (total_time * 1000):.2f}")
    
    # Transfer output back from GPU
    print(f"\n=== GPU to Host Transfer ===")
    memcpy_device_to_host(outputs[0].host, outputs[0].device)
    output_data = outputs[0].host.reshape(1, 10)
    print("✓ Output transferred from GPU memory (DtoH)")
    
    # Verify ReLU output
    expected_output = np.maximum(input_data, 0)
    
    print(f"\n=== Output Verification ===")
    print(f"Input:    {input_data[0]}")
    print(f"Output:   {output_data[0]}")
    print(f"Expected: {expected_output[0]}")
    
    if np.allclose(output_data, expected_output):
        print("\n✓ ReLU activation verified correctly")
    else:
        print("\n✗ ReLU activation mismatch")
    
    # Memory cleanup
    print(f"\n=== Memory Cleanup ===")
    free_buffers(inputs, outputs, stream)
    print("✓ GPU device memory freed")
    print("✓ Pinned host memory freed")
    print("✓ CUDA stream destroyed")
    
    print("\n✓ CUDA memory inference benchmark complete!")


if __name__ == "__main__":
    main()
