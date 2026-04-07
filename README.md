# auria-tensor

Tensor operations for AURIA Runtime Core.

## Overview

`auria-tensor` provides efficient implementations of common machine learning operations including matrix multiplication, activation functions, normalization, and attention mechanisms. Designed for the AURIA decentralized LLM system.

## Features

- **FP16/FP32/BF16 Conversion** - Accurate floating point conversions
- **Matrix Multiplication** - Naive and tiled implementations
- **Activation Functions** - ReLU, GELU, SiLU, Softmax, Sigmoid, Tanh
- **Normalization** - LayerNorm, RMSNorm, GroupNorm, InstanceNorm
- **Attention** - Multi-head attention, causal masking, RoPE embeddings

## Installation

```toml
[dependencies]
auria-tensor = "0.1.0"
```

## Quick Start

```rust
use auria_tensor::{create_tensor, matmul, relu, softmax};

// Create a tensor
let tensor = create_tensor(&[2, 3], 0.0);

// Matrix multiplication
let a = vec![1.0, 2.0, 3.0, 4.0]; // 2x2
let b = vec![5.0, 6.0, 7.0, 8.0]; // 2x2
let c = matmul(&a, 2, 2, &b, 2);

// Activation functions
let data = vec![-1.0, 0.0, 1.0, 2.0];
let result = relu(&data);

// Softmax
let logits = vec![1.0, 2.0, 3.0];
let probabilities = softmax(&logits);
```

## Modules

### convert

Floating point conversion utilities:

```rust
use auria_tensor::{convert_fp32_to_fp16, convert_fp16_to_fp32, convert_fp32_to_bf16, convert_bf16_to_fp32};

// FP32 to FP16
let f32_data = vec![1.0, 2.0, 3.0];
let f16_data = convert_fp32_to_fp16(&f32_data)?;

// FP16 back to FP32
let converted = convert_fp16_to_fp32(&f16_data)?;

// FP32 to BF16
let bf16_data = convert_fp32_to_bf16(&f32_data);
```

### matmul

Matrix multiplication operations:

```rust
use auria_tensor::{matmul, matmul_tiled};

// Standard matmul (A @ B)
// a: &[f32] - matrix A flattened row-major
// rows_a: usize - rows in A
// cols_a: usize - columns in A  
// b: &[f32] - matrix B flattened row-major
// cols_b: usize - columns in B (rows = cols_a)
let a = vec![1.0, 2.0, 3.0, 4.0]; // 2x2
let b = vec![5.0, 6.0, 7.0, 8.0]; // 2x2
let c = matmul(&a, 2, 2, &b, 2);
assert_eq!(c.len(), 4);

// Tiled matmul for larger matrices
let result = matmul_tiled(&a, 2, 2, &b, 2, 64);
```

### activation

Activation functions:

```rust
use auria_tensor::{
    relu, gelu, silu, softmax, sigmoid, tanh
};

// ReLU - Rectified Linear Unit
let x = vec![-2.0, -1.0, 0.0, 1.0, 2.0];
let y = relu(&x);
// Result: [0.0, 0.0, 0.0, 1.0, 2.0]

// GELU - Gaussian Error Linear Unit
let y = gelu(&x);

// SiLU - Sigmoid Linear Unit (Swish)
let y = silu(&x);

// Softmax (stable)
let logits = vec![1.0, 2.0, 3.0];
let probs = softmax(&logits);
// Result sums to 1.0

// Sigmoid
let y = sigmoid(&x);

// Tanh
let y = tanh(&x);
```

### normalization

Normalization layers:

```rust
use auria_tensor::{
    layer_norm, rms_norm, group_norm, instance_norm
};

// Layer Normalization
let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2x3
let normalized = layer_norm(&data, 3, 1e-5)?;

// RMSNorm (Root Mean Square)
let normalized = rms_norm(&data, 3, 1e-5)?;

// Group Normalization
let batch = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]; // 2x4
let normalized = group_norm(&batch, 2, 2, 2, 1e-5)?;

// Instance Normalization
let normalized = instance_norm(&batch, 2, 4, 1, 1e-5)?;
```

### attention

Multi-head attention and positional embeddings:

```rust
use auria_tensor::{
    multi_head_attention, causal_mask, rotary_position_embedding
};

// Multi-head attention
let q = vec![0.1; 128]; // Query
let k = vec![0.1; 128]; // Key
let v = vec![0.1; 128]; // Value
let output = multi_head_attention(&q, &k, &v, 4, 8, 32, 0.0)?;

// Create causal mask
let mask = causal_mask(10, 5); // seq_len=10, device=5

// Rotary Position Embedding (RoPE)
let (cos, sin) = rotary_position_embedding(4, 8, 10000.0);
```

## Usage with AURIA Core

```rust
use auria_tensor::{create_tensor, tensor_to_vec};
use auria_core::{Tensor, TensorDType};

// Create tensor for AURIA
let shape = &[2, 3];
let data = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
let tensor = create_tensor_from_vec(shape, data);

// Convert back to Vec<f32>
let recovered = tensor_to_vec(&tensor)?;
```

## Testing

```bash
# Run all tests
cargo test --package auria-tensor

# Run specific module tests
cargo test --package auria-tensor matmul
cargo test --package auria-tensor activation
```

Example test output:
```
running 7 tests
test attention::tests::test_causal_mask ... ok
test attention::tests::test_rotary_embedding ... ok
test tests::test_create_tensor ... ok
test tests::test_fp16_conversion ... ok
test tests::test_relu ... ok
test tests::test_matmul ... ok
test tests::test_softmax ... ok

test result: ok. 7 passed; 0 failed
```

## Performance Notes

- **Matrix Multiplication**: The naive implementation is O(n³). For production use, consider integrating with BLAS libraries (OpenBLAS, cuBLAS) via `auria-backend-cpu` or `auria-backend-gpu`.

- **FP16 Conversion**: Uses IEEE 754 half-precision format for maximum compatibility.

- **Softmax**: Implemented with numerical stability (subtracts max before exponentiation).

## Architecture

```
auria-tensor
├── convert.rs     # FP16/FP32/BF16 conversions
├── matmul.rs      # Matrix multiplication
├── activation.rs # Activation functions  
├── normalization.rs # Layer/RMS/Group/InstanceNorm
├── attention.rs   # Multi-head attention + RoPE
└── lib.rs        # Main entry point
```

## Dependencies

- `auria-core` - Core types (Tensor, Shard, etc.)

## License

Apache-2.0
