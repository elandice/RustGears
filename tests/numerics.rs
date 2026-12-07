//! 수치 정확성 회귀 테스트: 브로드캐스팅 기울기, 손실 함수, softmax 계열, 학습률 스케줄러.

use rustgears::tensor::shape::{broadcast_index_map, broadcast_shape};
use rustgears::prelude::*;
use std::panic::{catch_unwind, AssertUnwindSafe};

mod common;
use common::{check_gradient, close};

/// 실행마다 같은 값을 내는 결정론적 텐서 (전역 난수기를 쓰지 않음)
fn wave(shape: &[usize], phase: f32, offset: f32, scale: f32) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::from_vec((0..n).map(|i| offset + scale * (i as f32 * 0.7 + phase).sin()).collect(), shape)
}

fn rejects(f: impl FnOnce()) {
    assert!(catch_unwind(AssertUnwindSafe(f)).is_err());
}

#[test]
fn broadcast_values_and_gradients_match_reference_for_every_pattern() {
    type Op = (fn(&Tensor, &Tensor) -> Tensor, fn(f32, f32) -> f32);
    let ops: [Op; 4] =
        [(Tensor::add, |a, b| a + b), (Tensor::sub, |a, b| a - b), (Tensor::mul, |a, b| a * b), (Tensor::div, |a, b| a / b)];
    // 같은 형상, 마지막 차원, 채널, keepdim, 접미(마스크), 원소 1개, 양쪽 확장(일반), b가 더 큰 경우(일반)
    let shapes: [(&[usize], &[usize]); 8] = [
        (&[2, 3], &[2, 3]),
        (&[2, 3], &[3]),
        (&[2, 3, 2, 2], &[1, 3, 1, 1]),
        (&[2, 3, 4], &[2, 3, 1]),
        (&[2, 3, 4], &[3, 4]),
        (&[2, 3], &[1]),
        (&[3, 1], &[1, 4]),
        (&[3], &[2, 3]),
    ];
    for (a_shape, b_shape) in shapes {
        let out_shape = broadcast_shape(a_shape, b_shape).unwrap();
        let (ma, mb) = (broadcast_index_map(a_shape, &out_shape), broadcast_index_map(b_shape, &out_shape));
        let weights = wave(&out_shape, 0.3, 0.0, 1.0);
        for (op, scalar) in ops {
            let a = wave(a_shape, 1.0, 0.0, 1.0).requires_grad_(true);
            let b = wave(b_shape, 2.0, 1.0, 0.4).requires_grad_(true); // 나눗셈을 위해 0에서 떨어뜨림
            let (ad, bd) = (a.to_vec(), b.to_vec());
            let expected: Vec<f32> = ma.iter().zip(&mb).map(|(&i, &j)| scalar(ad[i], bd[j])).collect();
            let out = op(&a, &b);
            assert_eq!(out.shape(), &out_shape[..]);
            close(&out.to_vec(), &expected, 1e-6);
            let forward = || op(&a, &b).mul(&weights).sum();
            forward().backward();
            check_gradient(&a, forward);
            check_gradient(&b, forward);
        }
    }
}

#[test]
fn log_softmax_is_exact_for_large_logit_gaps_and_matches_cross_entropy() {
    let wide = Tensor::from_slice(&[0.0, 100.0], &[1, 2]);
    close(&wide.log_softmax(-1).to_vec(), &[-100.0, 0.0], 1e-4);
    let target = Tensor::from_slice(&[0.0], &[1]);
    close(&[nll_loss(&wide.log_softmax(-1), &target).item()], &[cross_entropy(&wide, &target).item()], 1e-4);

    let x = wave(&[3, 4], 0.5, 0.0, 2.0).requires_grad_(true);
    let targets = Tensor::from_slice(&[1.0, 3.0, 0.0], &[3]);
    close(&[nll_loss(&x.log_softmax(-1), &targets).item()], &[cross_entropy(&x, &targets).item()], 1e-5);
    let forward = || nll_loss(&x.log_softmax(-1), &targets);
    forward().backward();
    check_gradient(&x, forward);

    let weights = wave(&[3, 4], 1.5, 0.0, 1.0);
    let x = wave(&[3, 4], 0.5, 0.0, 2.0).requires_grad_(true);
    let forward = || x.softmax(-1).mul(&weights).sum();
    forward().backward();
    check_gradient(&x, forward);
}

#[test]
fn losses_match_hand_computed_values_and_gradients() {
    let pair = |p: &[f32], t: &[f32]| (Tensor::from_slice(p, &[p.len()]).requires_grad_(true), Tensor::from_slice(t, &[t.len()]));

    let (p, t) = pair(&[1.0, 2.0], &[0.0, 0.0]);
    close(&[mse_loss(&p, &t).item(), l1_loss(&p, &t).item()], &[2.5, 1.5], 1e-6);

    // 오차 [-0.5, 3], delta 1: (0.5 * 0.25 + 1 * (3 - 0.5)) / 2
    let (p, t) = pair(&[0.0, 3.0], &[0.5, 0.0]);
    close(&[huber_loss(&p, &t, 1.0).item()], &[1.3125], 1e-6);
    let forward = || huber_loss(&p, &t, 1.0);
    forward().backward();
    check_gradient(&p, forward);

    // (ln 2 + (2 + ln(1 + e^-2))) / 2
    let (p, t) = pair(&[0.0, 2.0], &[1.0, 0.0]);
    close(&[bce_with_logits(&p, &t).item()], &[1.410_038], 1e-5);
    let forward = || bce_with_logits(&p, &t);
    forward().backward();
    check_gradient(&p, forward);

    let log_probs = Tensor::from_slice(&[-1.0, -2.0, -3.0, -4.0, -5.0, -6.0], &[2, 3]);
    close(&[nll_loss(&log_probs, &Tensor::from_slice(&[2.0, 0.0], &[2])).item()], &[3.5], 1e-6);
    rejects(|| drop(nll_loss(&log_probs, &Tensor::from_slice(&[5.0, 0.0], &[2]))));
    rejects(|| drop(nll_loss(&log_probs, &Tensor::from_slice(&[0.0], &[1]))));

    // 균일한 로짓에서는 스무딩과 무관하게 ln(클래스 수)
    let targets = Tensor::from_slice(&[0.0, 2.0], &[2]);
    close(&[cross_entropy_smooth(&Tensor::zeros(&[2, 3]), &targets, 0.1).item()], &[3.0f32.ln()], 1e-6);
    let x = wave(&[2, 3], 0.2, 0.0, 1.5).requires_grad_(true);
    let forward = || cross_entropy_smooth(&x, &targets, 0.1);
    forward().backward();
    check_gradient(&x, forward);
}

#[test]
fn schedulers_follow_their_curves_and_reject_invalid_settings() {
    let lrs = |scheduler: &mut dyn LrScheduler, steps: usize| -> Vec<f32> {
        let mut opt = Sgd::new(vec![], 1.0);
        (0..steps)
            .map(|_| {
                scheduler.step(&mut opt);
                assert_eq!(opt.lr(), scheduler.current_lr());
                opt.lr()
            })
            .collect()
    };
    close(&lrs(&mut StepLr::new(1.0, 2, 0.5), 4), &[1.0, 0.5, 0.5, 0.25], 1e-6);
    close(&lrs(&mut ExponentialLr::new(1.0, 0.5), 3), &[0.5, 0.25, 0.125], 1e-6);
    close(&lrs(&mut CosineAnnealingLr::new(1.0, 4, 0.0), 5), &[0.853_553, 0.5, 0.146_447, 0.0, 0.0], 1e-5);

    let mut warmup = WarmupCosineLr::new(1.0, 4, 8);
    close(&[warmup.current_lr()], &[0.25], 1e-6);
    close(&lrs(&mut warmup, 9), &[0.5, 0.75, 1.0, 1.0, 0.853_553, 0.5, 0.146_447, 0.0, 0.0], 1e-5);

    rejects(|| {
        StepLr::new(1.0, 0, 0.5);
    });
    rejects(|| {
        CosineAnnealingLr::new(1.0, 0, 0.0);
    });
    rejects(|| {
        WarmupCosineLr::new(1.0, 10, 5);
    });
}

#[test]
fn clip_grad_norm_returns_the_old_norm_and_rescales_every_gradient() {
    let a = Tensor::from_vec(vec![0.0, 0.0], &[2]).requires_grad_(true);
    let b = Tensor::from_vec(vec![0.0], &[1]).requires_grad_(true);
    let without_grad = Tensor::from_vec(vec![0.0], &[1]).requires_grad_(true);
    a.set_grad(Some(vec![3.0, 0.0]));
    b.set_grad(Some(vec![4.0]));
    let params = [a.clone(), b.clone(), without_grad];

    assert!((clip_grad_norm(&params, 10.0) - 5.0).abs() < 1e-6);
    close(&a.grad_vec().unwrap(), &[3.0, 0.0], 0.0);

    assert!((clip_grad_norm(&params, 1.0) - 5.0).abs() < 1e-6);
    close(&a.grad_vec().unwrap(), &[0.6, 0.0], 1e-5);
    close(&b.grad_vec().unwrap(), &[0.8], 1e-5);
}

#[test]
fn layer_norm_matches_the_composed_formula_and_finite_differences() {
    // 19 = 8개 묶음 두 번 + 나머지 3개: 묶음 합산과 나머지 처리를 모두 지남
    for d in [6, 19] {
        let layer = LayerNorm::new(d);
        layer.gamma.copy_from_slice(&wave(&[d], 0.9, 0.6, 1.2).to_vec());
        layer.beta.copy_from_slice(&wave(&[d], 2.0, 0.0, 0.4).to_vec());
        let x = wave(&[2, 3, d], 0.3, 0.2, 1.5).requires_grad_(true);
        let weights = wave(&[2, 3, d], 1.1, 0.0, 0.3);
        let parameters = [&x, &layer.gamma, &layer.beta];

        // 같은 식을 기본 연산으로 엮은 것과 값·기울기가 일치
        let composed = || {
            let centered = x.sub(&x.mean_dim(-1, true));
            let std = x.var_dim(-1, true).add_scalar(layer.eps).sqrt();
            centered.div(&std).mul(&layer.gamma).add(&layer.beta)
        };
        close(&layer.forward(&x).to_vec(), &composed().to_vec(), 1e-5);
        composed().mul(&weights).sum().backward();
        let expected: Vec<Vec<f32>> = parameters.iter().map(|t| t.grad_vec().unwrap()).collect();
        parameters.iter().for_each(|t| t.zero_grad());

        let forward = || layer.forward(&x).mul(&weights).sum();
        forward().backward();
        for (tensor, expected) in parameters.iter().zip(&expected) {
            close(&tensor.grad_vec().unwrap(), expected, 1e-5);
            // 유한 차분은 손실이 작은 쪽에서만 (항이 많으면 f32 반올림 잡음이 허용 오차를 넘음)
            if d == 6 {
                check_gradient(tensor, forward);
            }
        }
    }
}

#[test]
fn fast_paths_match_the_generic_definitions() {
    // 전치: 타일 경계를 넘는 크기에서 out[c][r] == in[r][c]
    let (rows, cols) = (37, 70);
    let data: Vec<f32> = (0..rows * cols).map(|i| i as f32).collect();
    let transposed = rustgears::tensor::shape::transpose2d(&data, rows, cols);
    for r in 0..rows {
        for c in 0..cols {
            assert_eq!(transposed[c * rows + r], data[r * cols + c]);
        }
    }

    // permute: 마지막 축이 유지되는 경우와 바뀌는 경우 모두 인덱스 정의와 일치
    let shape = [2, 3, 4, 5];
    let x = wave(&shape, 0.0, 0.0, 1.0);
    for perm in [[0, 2, 1, 3], [3, 1, 0, 2], [0, 1, 3, 2]] {
        let y = x.permute(&perm);
        let (xd, yd) = (x.to_vec(), y.to_vec());
        let out_shape = y.shape().to_vec();
        let mut flat = 0;
        for a in 0..out_shape[0] {
            for b in 0..out_shape[1] {
                for c in 0..out_shape[2] {
                    for d in 0..out_shape[3] {
                        let mut source = [0; 4];
                        for (axis, &index) in [a, b, c, d].iter().enumerate() {
                            source[perm[axis]] = index;
                        }
                        let source_flat = ((source[0] * shape[1] + source[1]) * shape[2] + source[2]) * shape[3] + source[3];
                        assert_eq!(yd[flat], xd[source_flat]);
                        flat += 1;
                    }
                }
            }
        }
    }

    // N차원 @ 2차원 행렬 곱: 펼쳐서 곱한 결과와 같고 기울기도 맞음
    let a = wave(&[2, 3, 4], 0.2, 0.0, 1.0).requires_grad_(true);
    let w = wave(&[4, 5], 0.9, 0.1, 0.5).requires_grad_(true);
    let product = a.matmul(&w);
    assert_eq!(product.shape(), &[2, 3, 5]);
    close(&product.to_vec(), &a.reshape(&[6, 4]).matmul(&w).to_vec(), 0.0);
    let scale = wave(&[2, 3, 5], 0.4, 0.0, 0.3);
    let forward = || a.matmul(&w).mul(&scale).sum();
    forward().backward();
    check_gradient(&a, forward);
    check_gradient(&w, forward);

    // 마지막 축 합계와 그 기울기
    let v = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).requires_grad_(true);
    let sums = v.sum_dim(-1, false);
    close(&sums.to_vec(), &[6.0, 15.0], 0.0);
    sums.mul(&Tensor::from_vec(vec![2.0, -1.0], &[2])).sum().backward();
    close(&v.grad_vec().unwrap(), &[2.0, 2.0, 2.0, -1.0, -1.0, -1.0], 0.0);

    // 병렬 경로를 타는 큰 소프트맥스가 행 단위 계산과 일치
    let big = wave(&[600, 64], 0.5, 0.0, 3.0);
    let probabilities = big.softmax(-1).to_vec();
    let values = big.to_vec();
    for row in [0, 311, 599] {
        let slice = &values[row * 64..(row + 1) * 64];
        let expected = Tensor::from_vec(slice.to_vec(), &[1, 64]).softmax(-1).to_vec();
        close(&probabilities[row * 64..(row + 1) * 64], &expected, 0.0);
    }
}

#[test]
fn batched_matmul_agrees_between_the_parallel_and_single_item_paths() {
    // 작은 배치: 기울기를 유한 차분과 비교
    let a = wave(&[2, 3, 4], 0.2, 0.0, 1.0).requires_grad_(true);
    let b = wave(&[2, 4, 5], 0.8, 0.1, 0.7).requires_grad_(true);
    let scale = wave(&[2, 3, 5], 0.4, 0.0, 0.3);
    let forward = || a.bmm(&b).mul(&scale).sum();
    forward().backward();
    check_gradient(&a, forward);
    check_gradient(&b, forward);

    // 병렬 경로를 타는 큰 배치: 항목 하나만 따로 계산한 값·기울기와 완전히 같아야 함
    let (bs, m, k, n) = (40, 24, 24, 24);
    let a = wave(&[bs, m, k], 0.1, 0.0, 1.0).requires_grad_(true);
    let b = wave(&[bs, k, n], 0.5, 0.0, 1.0).requires_grad_(true);
    let weights = wave(&[bs, m, n], 0.9, 0.0, 1.0);
    let out = a.bmm(&b);
    out.mul(&weights).sum().backward();
    let (out, ga, gb) = (out.to_vec(), a.grad_vec().unwrap(), b.grad_vec().unwrap());
    let (av, bv, wv) = (a.to_vec(), b.to_vec(), weights.to_vec());
    for item in [0, 17, 39] {
        let one_a = Tensor::from_vec(av[item * m * k..(item + 1) * m * k].to_vec(), &[1, m, k]).requires_grad_(true);
        let one_b = Tensor::from_vec(bv[item * k * n..(item + 1) * k * n].to_vec(), &[1, k, n]).requires_grad_(true);
        let one_w = Tensor::from_vec(wv[item * m * n..(item + 1) * m * n].to_vec(), &[1, m, n]);
        let one_out = one_a.bmm(&one_b);
        one_out.mul(&one_w).sum().backward();
        close(&out[item * m * n..(item + 1) * m * n], &one_out.to_vec(), 0.0);
        close(&ga[item * m * k..(item + 1) * m * k], &one_a.grad_vec().unwrap(), 0.0);
        close(&gb[item * k * n..(item + 1) * k * n], &one_b.grad_vec().unwrap(), 0.0);
    }
}

#[test]
fn weight_gradient_kernel_and_gelu_match_their_reference_formulas() {
    use rustgears::device::cpu::{cpu_matmul, cpu_matmul_tn};
    use rustgears::tensor::shape::transpose2d;
    // (600, 20, 50)은 구간 분할 경로, (10, 3, 4)는 전치 후 일반 곱 경로
    for (m, k, n) in [(600, 20, 50), (10, 3, 4)] {
        let a = wave(&[m, k], 0.3, 0.0, 1.0).to_vec();
        let g = wave(&[m, n], 1.7, 0.0, 1.0).to_vec();
        let reference = cpu_matmul(&transpose2d(&a, m, k), &g, k, m, n);
        close(&cpu_matmul_tn(&a, &g, m, k, n), &reference, 2e-3);
    }

    // GELU는 내부에서 빠른 tanh 근사를 쓰므로 정확한 tanh 식과 비교
    let x = Tensor::from_vec((0..241).map(|i| -6.0 + i as f32 * 0.05).collect(), &[241]).requires_grad_(true);
    let y = x.gelu();
    y.sum().backward();
    let c = (2.0f32 / std::f32::consts::PI).sqrt();
    let (mut value, mut slope) = (Vec::new(), Vec::new());
    for &v in &x.to_vec() {
        let t = (c * (v + 0.044715 * v * v * v)).tanh();
        value.push(0.5 * v * (1.0 + t));
        slope.push(0.5 * (1.0 + t) + 0.5 * v * (1.0 - t * t) * c * (1.0 + 3.0 * 0.044715 * v * v));
    }
    close(&y.to_vec(), &value, 5e-6);
    close(&x.grad_vec().unwrap(), &slope, 5e-6);
}

#[test]
fn matmul_kernel_matches_a_naive_product_on_every_code_path() {
    use rustgears::device::cpu::{cpu_matmul, cpu_matmul_serial};
    // (35, 300, 1037): B 띠를 모으는 경로 + p 블록 2개 + 남는 행 3개 + 16열 미만의 좁은 띠(13열)
    // (7, 20, 37), (5, 9, 29), (9, 6, 10): 띠를 모으지 않는 경로의 남는 행/좁은 띠 조합
    // (1, 7, 13), (2, 6, 40), (3, 300, 21): 4행 블록 없이 남는 행만 있는 경로 (k가 4의 배수인 경우와 아닌 경우)
    for (m, k, n) in [(35, 300, 1037), (7, 20, 37), (5, 9, 29), (9, 6, 10), (1, 7, 13), (2, 6, 40), (3, 300, 21)] {
        let a = wave(&[m, k], 0.3, 0.0, 1.0).to_vec();
        let b = wave(&[k, n], 1.1, 0.0, 1.0).to_vec();
        let mut naive = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                naive[i * n + j] = (0..k).map(|p| a[i * k + p] as f64 * b[p * n + j] as f64).sum::<f64>() as f32;
            }
        }
        close(&cpu_matmul_serial(&a, &b, m, k, n), &naive, 2e-4);
        // 병렬 경로는 행을 조각으로 나눌 뿐이므로 같은 값이어야 함 (조각 크기에 따라 합산 순서가 달라 오차만 허용)
        close(&cpu_matmul(&a, &b, m, k, n), &naive, 2e-4);
    }
}

#[test]
fn adam_and_adamw_follow_the_update_formula_across_parallel_chunks() {
    // 70_000개: 병렬 청크(32K) 두 개와 나머지에 걸침
    let n = 70_000;
    let coefficient = wave(&[n], 0.4, 0.0, 2.0);
    for decoupled in [false, true] {
        let w = wave(&[n], 1.3, 0.5, 1.0).requires_grad_(true);
        let (lr, wd, b1, b2, eps) = (0.01f32, 0.1f32, 0.9f32, 0.999f32, 1e-8f32);
        let mut opt = if decoupled { AdamW::new(vec![w.clone()], lr, wd) } else { Adam::new(vec![w.clone()], lr).weight_decay(wd) };
        let g = coefficient.to_vec();
        let mut expected = w.to_vec();
        let (mut m, mut v) = (vec![0.0f32; n], vec![0.0f32; n]);
        for t in 1..=3 {
            opt.zero_grad();
            w.mul(&coefficient).sum().backward();
            opt.step();
            for j in 0..n {
                let mut gj = g[j];
                if decoupled {
                    expected[j] -= lr * wd * expected[j];
                } else {
                    gj += wd * expected[j];
                }
                m[j] = b1 * m[j] + (1.0 - b1) * gj;
                v[j] = b2 * v[j] + (1.0 - b2) * gj * gj;
                expected[j] -= lr * (m[j] / (1.0 - b1.powi(t))) / ((v[j] / (1.0 - b2.powi(t))).sqrt() + eps);
            }
        }
        close(&w.to_vec(), &expected, 1e-6);
    }
}
