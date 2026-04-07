use auria_tensor::*;
use criterion::{criterion_group, criterion_main, Criterion};

fn bench_matmul(c: &mut Criterion) {
    c.bench_function("matmul_32x32", |b| {
        let a: Vec<f32> = (0..1024).map(|i| i as f32).collect();
        let b_data: Vec<f32> = (0..1024).map(|i| i as f32).collect();
        b.iter(|| {
            let result = matmul(&a, 32, 32, &b_data, 32);
            result.len()
        })
    });
}

fn bench_matmul_small(c: &mut Criterion) {
    c.bench_function("matmul_4x4", |b| {
        let a: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let b_data: Vec<f32> = (0..16).map(|i| i as f32).collect();
        b.iter(|| {
            let result = matmul(&a, 4, 4, &b_data, 4);
            result.len()
        })
    });
}

fn bench_activation_relu(c: &mut Criterion) {
    c.bench_function("relu_1024", |b| {
        let data: Vec<f32> = (0..1024).map(|i| (i as f32) - 512.0).collect();
        b.iter(|| {
            let result = relu(&data);
            result.len()
        })
    });
}

fn bench_activation_gelu(c: &mut Criterion) {
    c.bench_function("gelu_1024", |b| {
        let data: Vec<f32> = (0..1024).map(|i| (i as f32) / 100.0).collect();
        b.iter(|| {
            let result = gelu(&data);
            result.len()
        })
    });
}

fn bench_softmax(c: &mut Criterion) {
    c.bench_function("softmax_512", |b| {
        let data: Vec<f32> = (0..512).map(|i| (i as f32) / 50.0).collect();
        b.iter(|| {
            let result = softmax(&data);
            result.len()
        })
    });
}

fn bench_normalization_rms(c: &mut Criterion) {
    c.bench_function("rms_norm_512", |b| {
        let data: Vec<f32> = (0..512).map(|i| i as f32).collect();
        b.iter(|| {
            let result = rms_norm(&data, 512, 1e-5);
            result.len()
        })
    });
}

fn bench_normalization_layer(c: &mut Criterion) {
    c.bench_function("layer_norm_512", |b| {
        let data: Vec<f32> = (0..512).map(|i| i as f32).collect();
        b.iter(|| {
            let result = layer_norm(&data, 512, 1e-5);
            result.len()
        })
    });
}

fn bench_fp16_conversion(c: &mut Criterion) {
    c.bench_function("fp32_to_fp16_1024", |b| {
        let f32_data: Vec<f32> = (0..1024).map(|i| i as f32).collect();
        b.iter(|| {
            let result = convert_fp32_to_fp16(&f32_data);
            result.len()
        })
    });

    c.bench_function("fp16_to_fp32_1024", |b| {
        let f32_data: Vec<f32> = (0..1024).map(|i| i as f32).collect();
        let f16_data = convert_fp32_to_fp16(&f32_data);
        b.iter(|| {
            let result = convert_fp16_to_fp32(&f16_data);
            result.map(|v| v.len()).unwrap_or(0)
        })
    });
}

criterion_group!(
    benches,
    bench_matmul,
    bench_matmul_small,
    bench_activation_relu,
    bench_activation_gelu,
    bench_softmax,
    bench_normalization_rms,
    bench_normalization_layer,
    bench_fp16_conversion
);
criterion_main!(benches);
