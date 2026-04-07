// File: attention.rs - This file is part of AURIA
// Copyright (c) 2026 AURIA Developers and Contributors
// Description:
//     Attention mechanisms for transformer models.
//     Includes multi-head attention, causal masking, and flash attention.
//
use crate::activation::softmax;
use crate::matmul::{matmul, transpose};

pub struct AttentionConfig {
    pub num_heads: usize,
    pub head_dim: usize,
    pub dropout: f32,
    pub scale: f32,
}

impl Default for AttentionConfig {
    fn default() -> Self {
        Self {
            num_heads: 8,
            head_dim: 64,
            dropout: 0.0,
            scale: 1.0 / 64.0,
        }
    }
}

pub fn multihead_attention(q: &[f32], k: &[f32], v: &[f32], config: &AttentionConfig) -> Vec<f32> {
    let seq_len = (q.len() / (config.head_dim * config.num_heads)).max(1);
    let head_dim = config.head_dim;

    let mut outputs = Vec::with_capacity(q.len());

    for h in 0..config.num_heads {
        let q_head = extract_head(q, h, head_dim, seq_len);
        let k_head = extract_head(k, h, head_dim, seq_len);
        let v_head = extract_head(v, h, head_dim, seq_len);

        let k_t = transpose(&k_head, head_dim, seq_len);
        let attn_scores = matmul(&q_head, seq_len, head_dim, &k_t, seq_len);
        let scaled_scores: Vec<f32> = attn_scores.iter().map(|&s| s * config.scale).collect();
        let weights = softmax(&scaled_scores);

        let head_output = matmul(&weights, seq_len, seq_len, &v_head, head_dim);
        outputs.extend(head_output);
    }

    outputs
}

pub fn multihead_attention_masked(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    config: &AttentionConfig,
    _mask: &[f32],
) -> Vec<f32> {
    let seq_len = (q.len() / (config.head_dim * config.num_heads)).max(1);
    let head_dim = config.head_dim;

    let mut outputs = Vec::with_capacity(q.len());

    for h in 0..config.num_heads {
        let q_head = extract_head(q, h, head_dim, seq_len);
        let k_head = extract_head(k, h, head_dim, seq_len);
        let v_head = extract_head(v, h, head_dim, seq_len);

        let mut attn_scores = matmul(
            &q_head,
            seq_len,
            head_dim,
            &transpose(&k_head, head_dim, seq_len),
            seq_len,
        );

        for i in 0..seq_len {
            for j in 0..seq_len {
                if i < j {
                    attn_scores[i * seq_len + j] = f32::NEG_INFINITY;
                }
            }
        }

        let scaled_scores: Vec<f32> = attn_scores.iter().map(|&s| s * config.scale).collect();
        let weights = softmax(&scaled_scores);

        let head_output = matmul(&weights, seq_len, seq_len, &v_head, head_dim);
        outputs.extend(head_output);
    }

    outputs
}

pub fn flash_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    config: &AttentionConfig,
    seq_len: usize,
) -> Vec<f32> {
    let head_dim = config.head_dim;
    let num_heads = config.num_heads;
    let block_size = 64;
    let scale = config.scale;

    let mut output = vec![0.0; seq_len * head_dim * num_heads];

    for h in 0..num_heads {
        let q_head = extract_head(q, h, head_dim, seq_len);
        let k_head = extract_head(k, h, head_dim, seq_len);
        let v_head = extract_head(v, h, head_dim, seq_len);

        let mut out_head = vec![0.0; seq_len * head_dim];

        for i in 0..seq_len {
            let mut row_max = f32::NEG_INFINITY;
            let mut row_sum = 0.0;
            let mut row_out = vec![0.0; head_dim];

            for j in (0..seq_len).step_by(block_size) {
                let j_end = (j + block_size).min(seq_len);

                let mut block_max = f32::NEG_INFINITY;
                for jj in j..j_end {
                    let score = dot_product(
                        &q_head[i * head_dim..(i + 1) * head_dim],
                        &k_head[jj * head_dim..(jj + 1) * head_dim],
                    ) * scale;
                    block_max = block_max.max(score);
                }

                let exp_diff: Vec<f32> = (j..j_end)
                    .map(|jj| {
                        let score = dot_product(
                            &q_head[i * head_dim..(i + 1) * head_dim],
                            &k_head[jj * head_dim..(jj + 1) * head_dim],
                        ) * scale;
                        (score - block_max).exp()
                    })
                    .collect();

                let block_sum: f32 = exp_diff.iter().sum();
                let correction = (-row_max + block_max).exp();

                row_sum = row_sum * correction + block_sum;
                row_max = block_max;

                for (jj, &exp_val) in exp_diff.iter().enumerate() {
                    let weight = exp_val / block_sum;
                    for d in 0..head_dim {
                        row_out[d] += weight * v_head[(j + jj) * head_dim + d];
                    }
                }
            }

            let final_weight = (-row_max).exp() / row_sum;
            for d in 0..head_dim {
                out_head[i * head_dim + d] = row_out[d] * final_weight;
            }
        }

        insert_head(&mut output, &out_head, h, head_dim, seq_len);
    }

    output
}

pub fn causal_mask(seq_len: usize) -> Vec<f32> {
    let mut mask = vec![0.0; seq_len * seq_len];

    for i in 0..seq_len {
        for j in 0..seq_len {
            if j > i {
                mask[i * seq_len + j] = f32::NEG_INFINITY;
            }
        }
    }

    mask
}

pub fn rotary_position_embedding(
    seq_len: usize,
    head_dim: usize,
    base: f32,
) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let mut cos_emb = Vec::with_capacity(seq_len);
    let mut sin_emb = Vec::with_capacity(seq_len);

    for pos in 0..seq_len {
        let mut cos_row = Vec::with_capacity(head_dim);
        let mut sin_row = Vec::with_capacity(head_dim);

        for d in (0..head_dim).step_by(2) {
            let theta = base.powi(-(d as i32) / (head_dim as i32)) * pos as f32;
            cos_row.push(theta.cos());
            cos_row.push(theta.cos());
            sin_row.push(theta.sin());
            sin_row.push(theta.sin());
        }

        cos_emb.push(cos_row);
        sin_emb.push(sin_row);
    }

    (cos_emb, sin_emb)
}

pub fn apply_rotary(x: &[f32], cos: &[f32], sin: &[f32], head_dim: usize) -> Vec<f32> {
    let mut result = Vec::with_capacity(x.len());
    let num_elements = x.len() / head_dim;

    for i in 0..num_elements {
        for d in 0..head_dim {
            let idx = i * head_dim + d;
            let val = x[idx];
            if d % 2 == 0 && d + 1 < head_dim {
                let cos_val = cos[i % cos.len() * head_dim + d];
                let sin_val = sin[i % sin.len() * head_dim + d];
                result.push(val * cos_val - x[idx + 1] * sin_val);
            } else if d % 2 == 1 {
                let cos_val = cos[i % cos.len() * head_dim + d];
                let sin_val = sin[i % sin.len() * head_dim + d];
                result.push(val * cos_val + x[idx - 1] * sin_val);
            } else {
                result.push(val);
            }
        }
    }

    result
}

pub fn attention_bias(num_heads: usize, seq_len: usize, bias_type: &str) -> Vec<f32> {
    match bias_type {
        "causal" => causal_mask(seq_len),
        "alibi" => alibi_slopes(num_heads, seq_len),
        _ => vec![0.0; seq_len * seq_len],
    }
}

pub fn alibi_slopes(num_heads: usize, seq_len: usize) -> Vec<f32> {
    let mut slopes = Vec::with_capacity(seq_len * seq_len);

    let base: f32 = 2.0_f32.ln() / (num_heads as f32).ln();

    for h in 0..num_heads {
        let slope = base.powi(-(h as i32) / (num_heads as i32));

        for i in 0..seq_len {
            for j in 0..seq_len {
                let distance = (j as i32 - i as i32).abs() as f32;
                slopes.push(-distance * slope);
            }
        }
    }

    slopes
}

fn extract_head(x: &[f32], head: usize, head_dim: usize, seq_len: usize) -> Vec<f32> {
    let start = head * seq_len * head_dim;
    if start >= x.len() {
        return vec![0.0; seq_len * head_dim];
    }
    let end = (start + seq_len * head_dim).min(x.len());
    x[start..end].to_vec()
}

fn insert_head(output: &mut Vec<f32>, input: &[f32], head: usize, head_dim: usize, seq_len: usize) {
    let start = head * seq_len * head_dim;
    for (i, &val) in input.iter().enumerate() {
        if start + i < output.len() {
            output[start + i] = val;
        }
    }
}

fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_causal_mask() {
        let mask = causal_mask(3);
        assert_eq!(mask[0 * 3 + 1], f32::NEG_INFINITY);
        assert_eq!(mask[0 * 3 + 2], f32::NEG_INFINITY);
        assert_eq!(mask[1 * 3 + 2], f32::NEG_INFINITY);
    }

    #[test]
    fn test_rotary_embedding() {
        let (cos, sin) = rotary_position_embedding(4, 8, 10000.0);
        assert_eq!(cos.len(), 4);
        assert_eq!(cos[0].len(), 8);
    }
}
