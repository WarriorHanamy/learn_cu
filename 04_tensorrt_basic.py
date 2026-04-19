#!/usr/bin/env python3
"""
Example 4: Basic TensorRT Network Creation
Demonstrates how to create a simple TensorRT network
"""

import tensorrt as trt
import numpy as np

def main():
    print("=== TensorRT Basic Network Creation ===\n")
    print(f"TensorRT Version: {trt.__version__}\n")
    
    # Create logger
    logger = trt.Logger(trt.Logger.WARNING)
    
    # Create builder
    builder = trt.Builder(logger)
    print("Created TensorRT builder")
    
    # Create network
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    print("Created network with explicit batch")
    
    # Add input tensor (batch_size=1, channels=3, height=224, width=224)
    input_tensor = network.add_input("input", trt.float32, (-1, 3, 224, 224))
    print(f"Added input tensor: {input_tensor.name}")
    
    # Add a simple layer - identity for demonstration
    identity = network.add_identity(input_tensor)
    print(f"Added identity layer")
    
    # Mark output
    output = identity.get_output(0)
    output.name = "output"
    network.mark_output(output)
    print(f"Marked output: {output.name}")
    
    # Create engine config
    config = builder.create_builder_config()
    print("\nCreated builder config")
    
    # Add optimization profile (required for dynamic shapes)
    profile = builder.create_optimization_profile()
    profile.set_shape("input", (1, 3, 224, 224), (1, 3, 224, 224), (1, 3, 224, 224))
    config.add_optimization_profile(profile)
    print("Added optimization profile")
    
    # Build serialized network
    print("\nBuilding engine...")
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine:
        print("✓ Engine built successfully!")
        print(f"Serialized engine size: {serialized_engine.nbytes / 1e6:.2f} MB")
    else:
        print("✗ Failed to build engine")
    
    print("\nBasic TensorRT example complete!")

if __name__ == "__main__":
    main()
