// File: convert.rs - This file is part of AURIA
// Copyright (c) 2026 AURIA Developers and Contributors
// Description:
//     FP16/FP32/BF16 conversion utilities for tensor operations.
//     Provides accurate conversions between floating point formats.
//
use auria_core::AuriaResult;

pub fn convert_fp16_to_fp32(data: &[u8]) -> AuriaResult<Vec<f32>> {
    if data.len() % 2 != 0 {
        return Err(auria_core::AuriaError::SerializationError(
            "FP16 data must be even length".to_string(),
        ));
    }

    let mut result = Vec::with_capacity(data.len() / 2);

    for chunk in data.chunks_exact(2) {
        let f16_bits = u16::from_le_bytes([chunk[0], chunk[1]]);
        let f32 = fp16_to_fp32(f16_bits);
        result.push(f32);
    }

    Ok(result)
}

pub fn convert_fp32_to_fp16(data: &[f32]) -> Vec<u8> {
    let mut result = Vec::with_capacity(data.len() * 2);

    for &f in data {
        let f16 = fp32_to_fp16(f);
        result.extend_from_slice(&f16.to_le_bytes());
    }

    result
}

pub fn convert_bf16_to_fp32(data: &[u8]) -> AuriaResult<Vec<f32>> {
    if data.len() % 2 != 0 {
        return Err(auria_core::AuriaError::SerializationError(
            "BF16 data must be even length".to_string(),
        ));
    }

    let mut result = Vec::with_capacity(data.len() / 2);

    for chunk in data.chunks_exact(2) {
        let bf16_bits = u16::from_le_bytes([chunk[0], chunk[1]]);
        let f32 = bf16_to_fp32(bf16_bits);
        result.push(f32);
    }

    Ok(result)
}

pub fn convert_fp32_to_bf16(data: &[f32]) -> Vec<u8> {
    let mut result = Vec::with_capacity(data.len() * 2);

    for &f in data {
        let bf16 = fp32_to_bf16(f);
        result.extend_from_slice(&bf16.to_le_bytes());
    }

    result
}

fn fp16_to_fp32(f16: u16) -> f32 {
    let sign = (f16 >> 15) as u32;
    let exp = (f16 >> 10) & 0x1F;
    let mant = f16 & 0x3FF;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign << 31);
        }
        let mut e: i32 = -1;
        let mut m = mant as u32;
        loop {
            e += 1;
            m <<= 1;
            if m & 0x400 != 0 {
                break;
            }
        }
        let f32_exp = 127 - 15 - e;
        let f32_mant = m & 0x3FF;
        f32::from_bits((sign << 31) | ((f32_exp as u32) << 23) | (f32_mant << 13))
    } else if exp == 0x1F {
        let f32_exp: u32 = 255;
        let f32_mant: u32 = if mant != 0 { 0x200000 } else { 0 };
        f32::from_bits((sign << 31) | (f32_exp << 23) | f32_mant)
    } else {
        let f32_exp = (exp as u32) + 127 - 15;
        let f32_mant: u32 = (mant << 13) as u32;
        f32::from_bits((sign << 31) | (f32_exp << 23) | f32_mant)
    }
}

fn fp32_to_fp16(f: f32) -> u16 {
    let bits = f.to_bits();
    let sign = ((bits >> 16) as u16) & 0x8000;
    let exp = ((bits >> 23) & 0xFF) as u16;
    let mant = ((bits >> 13) as u16) & 0x3FF;

    if exp == 0 {
        sign
    } else if exp >= 142 {
        sign | 0x7C00
    } else if exp >= 113 {
        sign | ((exp - 112) << 10) | mant
    } else if exp >= 100 {
        let shift = 113 - exp;
        let mant_rounded = (mant | 0x400) >> shift;
        sign | mant_rounded
    } else {
        sign
    }
}

fn bf16_to_fp32(bf16: u16) -> f32 {
    let bits = (bf16 as u32) << 16;
    f32::from_bits(bits)
}

fn fp32_to_bf16(f: f32) -> u16 {
    let bits = f.to_bits();
    ((bits >> 16) & 0xFFFF) as u16
}

pub fn quantize_int8(data: &[f32], scale: f32) -> Vec<i8> {
    data.iter()
        .map(|&x| ((x / scale).round().clamp(-128.0, 127.0)) as i8)
        .collect()
}

pub fn dequantize_int8(data: &[i8], scale: f32) -> Vec<f32> {
    data.iter().map(|&x| (x as f32) * scale).collect()
}

pub fn quantize_int4(data: &[f32], scale: f32) -> Vec<u8> {
    let mut result = Vec::with_capacity((data.len() + 1) / 2);

    for chunk in data.chunks(2) {
        let lo = ((chunk[0] / scale).round().clamp(-8.0, 7.0) + 8.0) as u8;
        let hi = if chunk.len() > 1 {
            ((chunk[1] / scale).round().clamp(-8.0, 7.0) + 8.0) as u8
        } else {
            0
        };
        result.push(lo | (hi << 4));
    }

    result
}

pub fn dequantize_int4(data: &[u8], scale: f32) -> Vec<f32> {
    let mut result = Vec::with_capacity(data.len() * 2);

    for &byte in data {
        let lo = ((byte & 0x0F) as f32 - 8.0) * scale;
        let hi = ((byte >> 4) as f32 - 8.0) * scale;
        result.push(lo);
        result.push(hi);
    }

    result
}
