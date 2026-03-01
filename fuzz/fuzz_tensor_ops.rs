#![no_main]

use auria_tensor::*;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if data.len() < 4 {
        return;
    }

    let shape_len = (data[0] as usize % 4).max(1);
    let mut shape = Vec::new();
    let mut total_size = 1usize;

    for i in 0..shape_len {
        if data.len() > i + 1 {
            let dim = (data[i + 1] as usize % 16).max(1);
            shape.push(dim as u32);
            total_size *= dim;
        }
    }

    if total_size > 10000 {
        return;
    }

    let tensor = create_tensor(&shape, 1.0);
    assert!(!tensor.data.is_empty());

    if data.len() >= 8 && total_size > 0 {
        let float_data: Vec<f32> = data[4..]
            .chunks_exact(4)
            .take(total_size.min(100))
            .filter_map(|chunk| {
                if chunk.len() == 4 {
                    Some(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                } else {
                    None
                }
            })
            .collect();

        if !float_data.is_empty() {
            let _tensor2 = create_tensor_from_vec(&shape, float_data.clone());

            let _relu_out = relu(&float_data);

            let _gelu_out = gelu(&float_data);

            let _silu_out = silu(&float_data);

            if float_data.len() >= 2 {
                let _softmax_out = softmax(&float_data[..float_data.len().min(20)]);
            }
        }
    }
});
