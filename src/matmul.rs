// File: matmul.rs - This file is part of AURIA
// Copyright (c) 2026 AURIA Developers and Contributors
// Description:
//     Matrix multiplication operations for tensor computations.
//     Includes naive, tiled, and optimized implementations.
//
pub fn matmul(a: &[f32], rows_a: usize, cols_a: usize, b: &[f32], cols_b: usize) -> Vec<f32> {
    if cols_a != b.len() / cols_b {
        panic!(
            "Matrix dimension mismatch: a({}x{}) * b({}x{})",
            rows_a, cols_a, cols_a, cols_b
        );
    }

    let mut result = vec![0.0; rows_a * cols_b];

    for i in 0..rows_a {
        for j in 0..cols_b {
            let mut sum = 0.0f32;
            for k in 0..cols_a {
                sum += a[i * cols_a + k] * b[k * cols_b + j];
            }
            result[i * cols_b + j] = sum;
        }
    }

    result
}

pub fn matmul_tiled(
    a: &[f32],
    rows_a: usize,
    cols_a: usize,
    b: &[f32],
    cols_b: usize,
    tile_size: usize,
) -> Vec<f32> {
    let mut result = vec![0.0; rows_a * cols_b];

    for ti in (0..rows_a).step_by(tile_size) {
        for tj in (0..cols_b).step_by(tile_size) {
            for tk in (0..cols_a).step_by(tile_size) {
                let i_end = (ti + tile_size).min(rows_a);
                let j_end = (tj + tile_size).min(cols_b);
                let k_end = (tk + tile_size).min(cols_a);

                for i in ti..i_end {
                    for j in tj..j_end {
                        let mut sum = result[i * cols_b + j];
                        for k in tk..k_end {
                            sum += a[i * cols_a + k] * b[k * cols_b + j];
                        }
                        result[i * cols_b + j] = sum;
                    }
                }
            }
        }
    }

    result
}

pub fn matmul_with_bias(
    a: &[f32],
    rows_a: usize,
    cols_a: usize,
    b: &[f32],
    bias: &[f32],
    cols_b: usize,
) -> Vec<f32> {
    let mut result = matmul(a, rows_a, cols_a, b, cols_b);

    for i in 0..rows_a {
        for j in 0..cols_b {
            result[i * cols_b + j] += bias[j];
        }
    }

    result
}

pub fn transpose(matrix: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut result = vec![0.0; rows * cols];

    for i in 0..rows {
        for j in 0..cols {
            result[j * rows + i] = matrix[i * cols + j];
        }
    }

    result
}

pub fn add(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b.iter()).map(|(&x, &y)| x + y).collect()
}

pub fn subtract(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b.iter()).map(|(&x, &y)| x - y).collect()
}

pub fn hadamard_product(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).collect()
}

pub fn scalar_mul(a: &[f32], scalar: f32) -> Vec<f32> {
    a.iter().map(|&x| x * scalar).collect()
}

pub fn sum_axis(matrix: &[f32], rows: usize, cols: usize, axis: usize) -> Vec<f32> {
    if axis == 0 {
        let mut result = vec![0.0; cols];
        for i in 0..rows {
            for j in 0..cols {
                result[j] += matrix[i * cols + j];
            }
        }
        result
    } else if axis == 1 {
        let mut result = vec![0.0; rows];
        for i in 0..rows {
            for j in 0..cols {
                result[i] += matrix[i * cols + j];
            }
        }
        result
    } else {
        panic!("Axis must be 0 or 1");
    }
}

pub fn mean_axis(matrix: &[f32], rows: usize, cols: usize, axis: usize) -> Vec<f32> {
    let count = if axis == 0 { rows } else { cols };
    let sum = sum_axis(matrix, rows, cols, axis);
    sum.iter().map(|&x| x / count as f32).collect()
}

pub fn variance_axis(matrix: &[f32], rows: usize, cols: usize, axis: usize) -> Vec<f32> {
    let mean = mean_axis(matrix, rows, cols, axis);
    let count = if axis == 0 { rows } else { cols };

    if axis == 0 {
        let mut result = vec![0.0; cols];
        for i in 0..rows {
            for j in 0..cols {
                let diff = matrix[i * cols + j] - mean[j];
                result[j] += diff * diff;
            }
        }
        result.iter().map(|&x| x / count as f32).collect()
    } else {
        let mut result = vec![0.0; rows];
        for i in 0..rows {
            for j in 0..cols {
                let diff = matrix[i * cols + j] - mean[i];
                result[i] += diff * diff;
            }
        }
        result.iter().map(|&x| x / count as f32).collect()
    }
}

pub struct GemmConfig {
    pub alpha: f32,
    pub beta: f32,
    pub trans_a: bool,
    pub trans_b: bool,
}

impl Default for GemmConfig {
    fn default() -> Self {
        Self {
            alpha: 1.0,
            beta: 0.0,
            trans_a: false,
            trans_b: false,
        }
    }
}

pub fn gemm(
    a: &[f32],
    rows_a: usize,
    cols_a: usize,
    b: &[f32],
    rows_b: usize,
    cols_b: usize,
    c: &mut [f32],
    config: GemmConfig,
) {
    let a = if config.trans_a {
        transpose(a, rows_a, cols_a)
    } else {
        a.to_vec()
    };
    let b = if config.trans_b {
        transpose(b, rows_b, cols_b)
    } else {
        b.to_vec()
    };

    let result = matmul(&a, rows_a, cols_a, &b, cols_b);

    for i in 0..result.len() {
        c[i] = config.alpha * result[i] + config.beta * c[i];
    }
}
