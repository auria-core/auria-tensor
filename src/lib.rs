// File: lib.rs - This file is part of AURIA
// Copyright (c) 2026 AURIA Developers and Contributors
// Description:
//     Tensor operations for AURIA Runtime Core.
//     Provides efficient implementations of common ML operations including
//     matrix multiplication, activation functions, normalization, and attention.
//
use auria_core::{AuriaError, AuriaResult, Tensor, TensorDType};

pub mod activation;
pub mod attention;
pub mod convert;
pub mod matmul;
pub mod normalization;

pub use activation::*;
pub use attention::*;
pub use convert::*;
pub use matmul::*;
pub use normalization::*;

pub fn create_tensor(shape: &[u32], fill_value: f32) -> Tensor {
    let total_size: usize = shape.iter().map(|&d| d as usize).product();
    let data: Vec<u8> = (0..total_size)
        .flat_map(|_| fill_value.to_le_bytes())
        .collect();

    Tensor {
        data,
        shape: shape.to_vec(),
        dtype: TensorDType::FP16,
    }
}

pub fn create_tensor_from_vec(shape: &[u32], data: Vec<f32>) -> Tensor {
    let bytes: Vec<u8> = data.iter().flat_map(|&f| f.to_le_bytes()).collect();

    Tensor {
        data: bytes,
        shape: shape.to_vec(),
        dtype: TensorDType::FP16,
    }
}

pub fn tensor_to_vec(tensor: &Tensor) -> AuriaResult<Vec<f32>> {
    match tensor.dtype {
        TensorDType::FP16 => convert_fp16_to_fp32(&tensor.data),
        _ => Err(AuriaError::ExecutionError(
            "Unsupported dtype for conversion".to_string(),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn test_create_tensor() {
        let tensor = create_tensor(&[2, 3], 0.0);
        assert_eq!(tensor.shape, vec![2, 3]);
        assert_eq!(tensor.data.len(), 24); // 2 * 3 * 4 bytes
    }

    #[test]
    fn test_fp16_conversion() {
        let f32_data = vec![1.0, 2.0, 3.0, 4.0];
        let f16_data = convert_fp32_to_fp16(&f32_data);
        let converted = convert_fp16_to_fp32(&f16_data);

        assert!(converted.is_ok());
        let result = converted.unwrap();
        assert!((result[0] - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_matmul() {
        let a = vec![1.0, 2.0, 3.0, 4.0]; // 2x2
        let b = vec![5.0, 6.0, 7.0, 8.0]; // 2x2
        let c = matmul(&a, 2, 2, &b, 2);

        assert_eq!(c.len(), 4);
        assert!((c[0] - 19.0).abs() < 0.01); // 1*5 + 2*7 = 19
        assert!((c[1] - 22.0).abs() < 0.01); // 1*6 + 2*8 = 22
        assert!((c[2] - 43.0).abs() < 0.01); // 3*5 + 4*7 = 43
        assert!((c[3] - 50.0).abs() < 0.01); // 3*6 + 4*8 = 50
    }

    #[test]
    fn test_relu() {
        let data = vec![-1.0, 0.0, 1.0, 2.0];
        let result = relu(&data);

        assert_eq!(result[0], 0.0);
        assert_eq!(result[1], 0.0);
        assert_eq!(result[2], 1.0);
        assert_eq!(result[3], 2.0);
    }

    #[test]
    fn test_softmax() {
        let data = vec![1.0, 2.0, 3.0];
        let result = softmax(&data);

        let sum: f32 = result.iter().sum();
        assert!((sum - 1.0).abs() < 0.01);
    }

    proptest! {
        #[test]
        fn test_relu_always_non_negative(ref data in proptest::collection::vec(-100.0f32..100.0, 1..100)) {
            let result = relu(data);
            for &val in &result {
                prop_assert!(val >= 0.0, "ReLU output should be non-negative");
            }
        }

        #[test]
        fn test_softmax_sum_equals_one(ref data in proptest::collection::vec(-10.0f32..10.0, 1..50)) {
            let result = softmax(data);
            let sum: f32 = result.iter().sum();
            prop_assert!((sum - 1.0).abs() < 0.001, "Softmax sum should equal 1");
        }

        #[test]
        fn test_softmax_all_positive(ref data in proptest::collection::vec(-10.0f32..10.0, 1..50)) {
            let result = softmax(data);
            for &val in &result {
                prop_assert!(val > 0.0, "Softmax output should be positive");
                prop_assert!(val <= 1.0, "Softmax output should be <= 1");
            }
        }

        #[test]
        fn test_matmul_result_size(rows_a in 1..10usize, cols_a in 1..10usize, cols_b in 1..10usize) {
            let total_a = rows_a * cols_a;
            let total_b = cols_a * cols_b;
            let a: Vec<f32> = (0..total_a).map(|i| i as f32).collect();
            let b: Vec<f32> = (0..total_b).map(|i| i as f32).collect();

            let c = matmul(&a, rows_a, cols_a, &b, cols_b);

            prop_assert_eq!(c.len(), rows_a * cols_b);
        }

        #[test]
        fn test_matmul_with_zero_matrix(ref data in proptest::collection::vec(-10.0f32..10.0, 1..50)) {
            let len = data.len();
            let sqrt = (len as f32).sqrt() as usize;
            if sqrt * sqrt == len {
                let zeros = vec![0.0; len];
                let result = matmul(&data, sqrt, sqrt, &zeros, sqrt);
                for &val in &result {
                    prop_assert!(val.abs() < 0.001, "Matrix * zero matrix should be zero");
                }
            }
        }
    }
}
