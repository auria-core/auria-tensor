// File: activation.rs - This file is part of AURIA
// Copyright (c) 2026 AURIA Developers and Contributors
// Description:
//     Activation functions for neural network layers.
//     Includes ReLU, GELU, SiLU, Swish, Softmax, Sigmoid, Tanh, and variants.
//
use std::f32::consts::{PI, SQRT_2};

const GELU_SCALING_FACTOR: f32 = 0.044715;
const GELU_APPROX_COEF: f32 = 0.7978845608;

pub fn relu(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| v.max(0.0)).collect()
}

pub fn relu_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = v.max(0.0);
    }
}

pub fn leaky_relu(x: &[f32], alpha: f32) -> Vec<f32> {
    x.iter()
        .map(|&v| if v > 0.0 { v } else { v * alpha })
        .collect()
}

pub fn prelu(x: &[f32], alpha: &[f32]) -> Vec<f32> {
    x.iter()
        .zip(alpha.iter().cycle())
        .map(|(&v, &a)| if v > 0.0 { v } else { v * a })
        .collect()
}

pub fn elu(x: &[f32], alpha: f32) -> Vec<f32> {
    x.iter()
        .map(|&v| if v > 0.0 { v } else { alpha * (v.exp() - 1.0) })
        .collect()
}

pub fn selu(x: &[f32]) -> Vec<f32> {
    const ALPHA: f32 = 1.6732632423543772848170429916717;
    const SCALE: f32 = 1.0507009873554804934193349852946;

    x.iter()
        .map(|&v| {
            if v > 0.0 {
                SCALE * v
            } else {
                SCALE * ALPHA * (v.exp() - 1.0)
            }
        })
        .collect()
}

pub fn softplus(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| (v.exp() + 1.0).ln()).collect()
}

pub fn mish(x: &[f32]) -> Vec<f32> {
    x.iter()
        .map(|&v| {
            let softplus = (v.exp() + 1.0).ln();
            v * (softplus.tanh())
        })
        .collect()
}

pub fn silu(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| v / (1.0 + (-v).exp())).collect()
}

pub fn swish(x: &[f32]) -> Vec<f32> {
    silu(x)
}

pub fn gelu(x: &[f32]) -> Vec<f32> {
    x.iter()
        .map(|&v| {
            let x3 = v * v * v;
            let tanh_arg = GELU_SCALING_FACTOR * x3 + 0.7978845608 * v;
            0.5 * v * (1.0 + tanh_arg.tanh())
        })
        .collect()
}

pub fn gelu_fast(x: &[f32]) -> Vec<f32> {
    x.iter()
        .map(|&v| {
            let cdf = 0.5 * (1.0 + (SQRT_2 * PI * v).tanh());
            v * cdf
        })
        .collect()
}

pub fn gelu_approx(x: &[f32]) -> Vec<f32> {
    x.iter()
        .map(|&v| {
            let x3 = v * v * v;
            let x_cube = 0.044715 * x3;
            let tanh_input = (0.7978845608 + x_cube) * v;
            0.5 * v * (1.0 + tanh_input.tanh())
        })
        .collect()
}

pub fn tanh(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| v.tanh()).collect()
}

pub fn sigmoid(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect()
}

pub fn softmax(x: &[f32]) -> Vec<f32> {
    let max_val = x.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));

    let exps: Vec<f32> = x.iter().map(|&v| (v - max_val).exp()).collect();
    let sum: f32 = exps.iter().sum();

    exps.iter().map(|&v| v / sum).collect()
}

pub fn softmax_stable(x: &[f32]) -> Vec<f32> {
    softmax(x)
}

pub fn log_softmax(x: &[f32]) -> Vec<f32> {
    let max_val = x.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let sum: f32 = x.iter().map(|&v| (v - max_val).exp()).sum::<f32>();
    let log_sum = sum.ln();

    x.iter().map(|&v| v - max_val - log_sum).collect()
}

pub fn swish_gradient(x: &[f32]) -> Vec<f32> {
    x.iter()
        .map(|&v| {
            let sigmoid = 1.0 / (1.0 + (-v).exp());
            sigmoid * (1.0 + v * (1.0 - sigmoid))
        })
        .collect()
}

pub fn gelu_gradient(x: &[f32]) -> Vec<f32> {
    x.iter()
        .map(|&v| {
            let x3 = v * v * v;
            let tanh_arg = 0.044715 * x3 + 0.7978845608 * v;
            let tanh_val = tanh_arg.tanh();
            let sech_sq = 1.0 - tanh_val * tanh_val;

            0.5 * (1.0 + tanh_val) + 0.5 * v * sech_sq * (3.0 * 0.044715 * v * v + 0.7978845608)
        })
        .collect()
}

pub fn relu_gradient(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| if v > 0.0 { 1.0 } else { 0.0 }).collect()
}

pub fn sigmoid_gradient(x: &[f32]) -> Vec<f32> {
    x.iter()
        .map(|&v| {
            let s = 1.0 / (1.0 + (-v).exp());
            s * (1.0 - s)
        })
        .collect()
}

pub fn tanh_gradient(x: &[f32]) -> Vec<f32> {
    x.iter()
        .map(|&v| {
            let t = v.tanh();
            1.0 - t * t
        })
        .collect()
}

pub fn hard_sigmoid(x: &[f32]) -> Vec<f32> {
    x.iter()
        .map(|&v| {
            let clamped = (v * 0.2 + 0.5).clamp(0.0, 1.0);
            clamped
        })
        .collect()
}

pub fn hard_swish(x: &[f32]) -> Vec<f32> {
    x.iter()
        .map(|&v| {
            if v <= -3.0 {
                0.0
            } else if v >= 3.0 {
                v
            } else {
                v * (v + 3.0) / 6.0
            }
        })
        .collect()
}

pub fn hard_tanh(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| v.clamp(-1.0, 1.0)).collect()
}
