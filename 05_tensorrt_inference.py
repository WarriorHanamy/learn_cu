#!/usr/bin/env python3
"""
Example 5: TensorRT Engine Inference with GPU Memory
Demonstrates GPU memory allocation and timed inference runs
"""

import tensorrt as trt
import numpy as np
import time

from common_runtime import allocate_buffers, do_inference, free_buffers


def build_engine(logger: trt.Logger) -> trt.ICudaEngine | None:
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))

    input_tensor = network.add_input("input", trt.float32, (1, 10))
    print("Created input layer: shape (1, 10)")

    identity = network.add_identity(input_tensor)
    print("Added identity layer")

    output = identity.get_output(0)
    output.name = "output"
    network.mark_output(output)

    config = builder.create_builder_config()
    profile = builder.create_optimization_profile()
    profile.set_shape("input", (1, 10), (1, 10), (1, 10))
    config.add_optimization_profile(profile)

    serialized_engine = builder.build_serialized_network(network, config)
    if not serialized_engine:
        return None

    runtime = trt.Runtime(logger)
    return runtime.deserialize_cuda_engine(serialized_engine)

def main():
    print("=== TensorRT Engine Inference with GPU Memory ===\n")
    
    logger = trt.Logger(trt.Logger.WARNING)

    print("\nBuilding TensorRT engine...")
    engine = build_engine(logger)

    if not engine:
        print("✗ Failed to build engine")
        return

    print("✓ Engine built successfully!")

    context = engine.create_execution_context()
    print("✓ Execution context created")

    input_data = np.random.randn(1, 10).astype(np.float32)
    input_size = input_data.nbytes

    print("\n=== GPU Memory Allocation ===")
    inputs, outputs, bindings, stream = allocate_buffers(engine)
    print(f"✓ Allocated {len(inputs)} input(s), {len(outputs)} output(s)")
    print(f"  Input buffer: {inputs[0].nbytes} bytes (pinned host + GPU device)")
    print(f"  Output buffer: {outputs[0].nbytes} bytes (pinned host + GPU device)")

    np.copyto(inputs[0].host, input_data.ravel())
    if hasattr(context, "set_input_shape"):
        context.set_input_shape("input", input_data.shape)

    print(f"\nInput data size: {input_size} bytes")
    print(f"Output data size: {outputs[0].nbytes} bytes")
    print(f"Input data (first 5): {input_data[0, :5]}")

    num_runs = 100000
    print(f"\n=== Running Inference {num_runs} Times ===")
    print("Warm-up run...")
    do_inference(context, engine, bindings, inputs, outputs, stream)
    inference_times = []

    start_total = time.time()

    for i in range(num_runs):
        run_start = time.time()
        do_inference(context, engine, bindings, inputs, outputs, stream)

        run_time = (time.time() - run_start) * 1000
        inference_times.append(run_time)

        if (i + 1) % 200 == 0:
            print(f"  Completed {i + 1}/{num_runs} runs")

    total_time = time.time() - start_total

    inference_times = np.array(inference_times)

    print("\n=== Inference Performance Statistics ===")
    print(f"Total runs: {num_runs}")
    print(f"Total time: {total_time:.4f} seconds")
    print(f"Average time per inference: {inference_times.mean():.6f} ms")
    print(f"Min time: {inference_times.min():.6f} ms")
    print(f"Max time: {inference_times.max():.6f} ms")
    print(f"Std deviation: {inference_times.std():.6f} ms")
    print(f"Throughput: {num_runs / total_time:.2f} inferences/second")

    output_data = outputs[0].host.reshape(input_data.shape).copy()
    print(f"\nFinal output (first 5): {output_data[0, :5]}")

    free_buffers(inputs, outputs, stream)
    print("\n✓ GPU memory inference pipeline complete!")

if __name__ == "__main__":
    main()
