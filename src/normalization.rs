// File: normalization.rs - This file is part of AURIA
// Copyright (c) 2026 AURIA Developers and Contributors
// Description:
//     Normalization layers for neural networks.
//     Includes LayerNorm, RMSNorm, GroupNorm, and InstanceNorm.
//
use std::f32::consts::E;

pub fn layer_norm(x: &[f32], normalized_shape: usize, eps: f32) -> Vec<f32> {
    let mean = x.iter().sum::<f32>() / normalized_shape as f32;
    let variance = x.iter().map(|&v| (v - mean).powi(2)).sum::<f32>() / normalized_shape as f32;
    let std = (variance + eps).sqrt();

    x.iter().map(|&v| (v - mean) / std).collect()
}

pub fn layer_norm_with_bias(
    x: &[f32],
    normalized_shape: usize,
    eps: f32,
    weight: &[f32],
    bias: &[f32],
) -> Vec<f32> {
    let mean = x.iter().sum::<f32>() / normalized_shape as f32;
    let variance = x.iter().map(|&v| (v - mean).powi(2)).sum::<f32>() / normalized_shape as f32;
    let std = (variance + eps).sqrt();

    x.iter()
        .zip(weight.iter())
        .zip(bias.iter())
        .map(|((&v, &w), &b)| w * (v - mean) / std + b)
        .collect()
}

pub fn layer_norm_inplace(x: &mut [f32], eps: f32) {
    let len = x.len();
    let mean = x.iter().sum::<f32>() / len as f32;
    let variance = x.iter().map(|&v| (v - mean).powi(2)).sum::<f32>() / len as f32;
    let std = (variance + eps).sqrt();

    for v in x.iter_mut() {
        *v = (*v - mean) / std;
    }
}

pub fn rms_norm(x: &[f32], normalized_shape: usize, eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|&v| v * v).sum::<f32>() / normalized_shape as f32;
    let scale = (ms + eps).sqrt().recip();

    x.iter().map(|&v| v * scale).collect()
}

pub fn rms_norm_with_weight(
    x: &[f32],
    normalized_shape: usize,
    eps: f32,
    weight: &[f32],
) -> Vec<f32> {
    let ms = x.iter().map(|&v| v * v).sum::<f32>() / normalized_shape as f32;
    let scale = (ms + eps).sqrt().recip();

    x.iter()
        .zip(weight.iter())
        .map(|(&v, &w)| v * scale * w)
        .collect()
}

pub fn group_norm(x: &[f32], num_groups: usize, channels_per_group: usize, eps: f32) -> Vec<f32> {
    let mut result = Vec::with_capacity(x.len());

    for g in 0..num_groups {
        let start = g * channels_per_group;
        let end = start + channels_per_group;
        let group = &x[start..end];

        let mean = group.iter().sum::<f32>() / channels_per_group as f32;
        let variance =
            group.iter().map(|&v| (v - mean).powi(2)).sum::<f32>() / channels_per_group as f32;
        let std = (variance + eps).sqrt();

        for &v in group {
            result.push((v - mean) / std);
        }
    }

    result
}

pub fn group_norm_with_weight_bias(
    x: &[f32],
    num_groups: usize,
    channels_per_group: usize,
    eps: f32,
    weight: &[f32],
    bias: &[f32],
) -> Vec<f32> {
    let mut result = Vec::with_capacity(x.len());
    let num_channels = num_groups * channels_per_group;

    for g in 0..num_groups {
        let start = g * channels_per_group;
        let end = start + channels_per_group;
        let group = &x[start..end];

        let mean = group.iter().sum::<f32>() / channels_per_group as f32;
        let variance =
            group.iter().map(|&v| (v - mean).powi(2)).sum::<f32>() / channels_per_group as f32;
        let std = (variance + eps).sqrt();

        for (i, &v) in group.iter().enumerate() {
            let idx = start + i;
            result.push(weight[idx] * (v - mean) / std + bias[idx]);
        }
    }

    result
}

pub fn instance_norm(
    x: &[f32],
    num_instances: usize,
    channels_per_instance: usize,
    eps: f32,
) -> Vec<f32> {
    group_norm(x, num_instances, channels_per_instance, eps)
}

pub fn instance_norm_with_weight_bias(
    x: &[f32],
    num_instances: usize,
    channels_per_instance: usize,
    eps: f32,
    weight: &[f32],
    bias: &[f32],
) -> Vec<f32> {
    group_norm_with_weight_bias(x, num_instances, channels_per_instance, eps, weight, bias)
}

pub fn batch_norm(
    x: &[f32],
    num_batches: usize,
    channel_size: usize,
    running_mean: &[f32],
    running_var: &[f32],
    eps: f32,
    momentum: f32,
    training: bool,
) -> Vec<f32> {
    let mut result = Vec::with_capacity(x.len());

    for b in 0..num_batches {
        let batch_start = b * channel_size;
        let batch = &x[batch_start..batch_start + channel_size];

        if training {
            let mean = batch.iter().sum::<f32>() / channel_size as f32;
            let variance =
                batch.iter().map(|&v| (v - mean).powi(2)).sum::<f32>() / channel_size as f32;
            let std = (variance + eps).sqrt();

            for (i, &v) in batch.iter().enumerate() {
                result.push((v - mean) / std);
            }
        } else {
            for (i, &v) in batch.iter().enumerate() {
                let mean = running_mean[i];
                let std = (running_var[i] + eps).sqrt();
                result.push((v - mean) / std);
            }
        }
    }

    result
}

pub fn batch_norm_with_weight_bias(
    x: &[f32],
    num_batches: usize,
    channel_size: usize,
    running_mean: &[f32],
    running_var: &[f32],
    eps: f32,
    weight: &[f32],
    bias: &[f32],
    training: bool,
) -> Vec<f32> {
    let normed = batch_norm(
        x,
        num_batches,
        channel_size,
        running_mean,
        running_var,
        eps,
        0.9,
        training,
    );

    normed
        .chunks(channel_size)
        .flat_map(|batch| {
            batch
                .iter()
                .zip(weight.iter())
                .zip(bias.iter())
                .map(|((&v, &w), &b)| v * w + b)
                .collect::<Vec<_>>()
        })
        .collect()
}

pub fn compute_mean(x: &[f32], axis: usize) -> Vec<f32> {
    let batch_size = x.len() / axis;
    let mut means = vec![0.0; axis];

    for i in 0..axis {
        for b in 0..batch_size {
            means[i] += x[b * axis + i];
        }
        means[i] /= batch_size as f32;
    }

    means
}

pub fn compute_variance(x: &[f32], axis: usize, means: &[f32]) -> Vec<f32> {
    let batch_size = x.len() / axis;
    let mut variances = vec![0.0; axis];

    for i in 0..axis {
        for b in 0..batch_size {
            let diff = x[b * axis + i] - means[i];
            variances[i] += diff * diff;
        }
        variances[i] /= batch_size as f32;
    }

    variances
}

pub fn batch_stats(x: &[f32], axis: usize) -> (Vec<f32>, Vec<f32>) {
    let means = compute_mean(x, axis);
    let variances = compute_variance(x, axis, &means);
    (means, variances)
}
