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
    let base = Sgd::new(vec![], 1.0);
    close(&lrs(&mut StepLr::new(&base, 2, 0.5), 4), &[1.0, 0.5, 0.5, 0.25], 1e-6);
    close(&lrs(&mut ExponentialLr::new(&base, 0.5), 3), &[0.5, 0.25, 0.125], 1e-6);
    close(&lrs(&mut CosineAnnealingLr::new(&base, 4, 0.0), 5), &[0.853_553, 0.5, 0.146_447, 0.0, 0.0], 1e-5);

    let mut warmup = WarmupCosineLr::new(&base, 4, 8);
    close(&[warmup.current_lr()], &[0.25], 1e-6);
    close(&lrs(&mut warmup, 9), &[0.5, 0.75, 1.0, 1.0, 0.853_553, 0.5, 0.146_447, 0.0, 0.0], 1e-5);

    rejects(|| {
        StepLr::new(&base, 0, 0.5);
    });
    rejects(|| {
        CosineAnnealingLr::new(&base, 0, 0.0);
    });
    rejects(|| {
        WarmupCosineLr::new(&base, 10, 5);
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
    // 19 = 8개 묶음 두 번 + 나머지 3개: 묶음 합산과 나머지 처리를 모두 지남.
    // [40, 20, 64]는 행 묶음 여러 개로 나뉘어 병렬 경로를 지남 (기울기 합이 커서 허용 오차를 넓힘)
    for (d, lead, tolerance) in [(6, [2, 3], 1e-5), (19, [2, 3], 1e-5), (64, [40, 20], 2e-3)] {
        let shape = [lead[0], lead[1], d];
        let layer = LayerNorm::new(d);
        layer.gamma.copy_from_slice(&wave(&[d], 0.9, 0.6, 1.2).to_vec());
        layer.beta.copy_from_slice(&wave(&[d], 2.0, 0.0, 0.4).to_vec());
        let x = wave(&shape, 0.3, 0.2, 1.5).requires_grad_(true);
        let weights = wave(&shape, 1.1, 0.0, 0.3);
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
            close(&tensor.grad_vec().unwrap(), expected, tolerance);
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
    // (600, 20, 50)은 구간 분할 경로, (10, 3, 4)는 전치 후 일반 곱 경로, (64, 300, 3)은 좁은 출력 경로
    for (m, k, n) in [(600, 20, 50), (10, 3, 4), (64, 300, 3)] {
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
    // (141, 128, 2070): 병렬 경로의 행·열 구역 분할 (128행 + 12행 구역, 64열 구역 32개 + 22열 구역) + 남는 행 1개
    // (7, 20, 37), (5, 9, 29), (9, 6, 10): 띠를 모으지 않는 경로의 남는 행/좁은 띠 조합
    // (1, 7, 13), (2, 6, 40), (3, 300, 21): 4행 블록 없이 남는 행만 있는 경로 (k가 4의 배수인 경우와 아닌 경우)
    for (m, k, n) in [(35, 300, 1037), (141, 128, 2070), (7, 20, 37), (5, 9, 29), (9, 6, 10), (1, 7, 13), (2, 6, 40), (3, 300, 21)] {
        let a = wave(&[m, k], 0.3, 0.0, 1.0).to_vec();
        let b = wave(&[k, n], 1.1, 0.0, 1.0).to_vec();
        let mut naive = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                naive[i * n + j] = (0..k).map(|p| a[i * k + p] as f64 * b[p * n + j] as f64).sum::<f64>() as f32;
            }
        }
        close(&cpu_matmul_serial(&a, &b, m, k, n), &naive, 2e-4);
        // 병렬 경로는 출력을 조각이나 구역으로 나눌 뿐이므로 같은 값이어야 함 (합산 순서가 달라 오차만 허용)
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
        let mut opt: Box<dyn Optimizer> =
            if decoupled { Box::new(AdamW::new(vec![w.clone()], lr, wd)) } else { Box::new(Adam::new(vec![w.clone()], lr).weight_decay(wd)) };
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

#[test]
fn fast_exp_matches_the_standard_exp_and_its_edge_cases() {
    // 40_000개: 병렬 조각 경로(32K 이상)를 지남. 범위는 결과가 정규 범위에 드는 [-87, 88]
    let n = 40_000;
    let x = Tensor::from_vec((0..n).map(|i| -87.0 + 175.0 * i as f32 / n as f32).collect(), &[n]);
    for (&got, &v) in x.exp().to_vec().iter().zip(&x.to_vec()) {
        let want = (v as f64).exp();
        assert!(((got as f64 - want) / want).abs() <= 2e-7, "exp({v}) = {got}, expected {want}");
    }
    let edge = Tensor::from_vec(vec![0.0, 1000.0, -1000.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 88.7], &[7]);
    let e = edge.exp().to_vec();
    assert_eq!((e[0], e[1], e[2], e[4], e[5]), (1.0, f32::INFINITY, 0.0, f32::INFINITY, 0.0));
    assert!(e[3].is_nan() && e[6].is_finite());
    // 지수 함수를 쓰는 연산의 포화 구간
    close(&edge.sigmoid().to_vec()[..3], &[0.5, 1.0, 0.0], 0.0);
}

#[test]
fn large_elementwise_and_broadcast_results_match_the_small_path() {
    // 조각 경계(16K 원소)를 넘는 크기에서도 원소별 정의와 같아야 함
    let n = 150_001;
    let (a, b) = (wave(&[n], 0.2, 0.0, 3.0), wave(&[n], 1.9, 2.5, 1.0));
    let (av, bv) = (a.to_vec(), b.to_vec());
    let expect = |f: fn(f32, f32) -> f32| av.iter().zip(&bv).map(|(&x, &y)| f(x, y)).collect::<Vec<f32>>();
    close(&a.add(&b).to_vec(), &expect(|x, y| x + y), 0.0);
    close(&a.sub(&b).to_vec(), &expect(|x, y| x - y), 0.0);
    close(&a.mul(&b).to_vec(), &expect(|x, y| x * y), 0.0);
    close(&a.div(&b).to_vec(), &expect(|x, y| x / y), 0.0);
    close(&a.relu().to_vec(), &av.iter().map(|v| v.max(0.0)).collect::<Vec<f32>>(), 0.0);

    // 단항 연산의 기울기: 큰 입력(조각 여러 개)의 결과가 같은 값을 1만 개씩 나눠 계산한 것과 같아야 함
    // (log와 sqrt는 양수인 `b` 값으로)
    type Unary = fn(&Tensor) -> Tensor;
    let ops: [(Unary, bool); 9] = [
        (|t| t.neg(), false),
        (|t| t.exp(), false),
        (|t| t.log(), true),
        (|t| t.relu(), false),
        (|t| t.sigmoid(), false),
        (|t| t.tanh(), false),
        (|t| t.sqrt(), true),
        (|t| t.gelu(), false),
        (|t| t.abs(), false),
    ];
    for (op, positive) in ops {
        let values = if positive { &bv } else { &av };
        let grad = |piece: &[f32]| {
            let t = Tensor::from_vec(piece.to_vec(), &[piece.len()]).requires_grad_(true);
            op(&t).sum().backward();
            t.grad_vec().unwrap()
        };
        close(&grad(values), &values.chunks(10_000).flat_map(grad).collect::<Vec<f32>>(), 0.0);
    }

    // 소프트맥스: 행 길이 21(8개 묶음 두 번 + 나머지 5개)이고 조각이 여러 개인 크기
    let logits = wave(&[200, 10, 21], 0.7, 0.0, 4.0).requires_grad_(true);
    let weights = wave(&[200, 10, 21], 1.3, 0.0, 1.0);
    let probs = logits.softmax(-1);
    probs.mul(&weights).sum().backward();
    let (mut expect_probs, mut expect_grad) = (Vec::new(), Vec::new());
    for (row, wr) in logits.to_vec().chunks(21).zip(weights.to_vec().chunks(21)) {
        let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let total: f32 = row.iter().map(|v| (v - top).exp()).sum();
        let y: Vec<f32> = row.iter().map(|v| (v - top).exp() / total).collect();
        let dot: f32 = y.iter().zip(wr).map(|(y, w)| y * w).sum();
        expect_grad.extend(y.iter().zip(wr).map(|(y, w)| y * (w - dot)));
        expect_probs.extend(y);
    }
    close(&probs.to_vec(), &expect_probs, 1e-6);
    close(&logits.grad_vec().unwrap(), &expect_grad, 1e-6);

    // [70, 1024] + [1024]: 행 단위 브로드캐스트, [40, 3, 700] * [3, 1]: 블록 단위 브로드캐스트 (둘 다 조각 2개 이상)
    let (m, bias) = (wave(&[70, 1024], 0.5, 0.0, 1.0), wave(&[1024], 0.9, 0.0, 1.0).requires_grad_(true));
    let (mv, biasv) = (m.to_vec(), bias.to_vec());
    let sum = m.add(&bias);
    close(&sum.to_vec(), &(0..70 * 1024).map(|i| mv[i] + biasv[i % 1024]).collect::<Vec<f32>>(), 0.0);
    sum.sum().backward();
    close(&bias.grad_vec().unwrap(), &[70.0; 1024], 0.0);

    let (t, scale) = (wave(&[40, 3, 700], 0.1, 0.0, 1.0), wave(&[3, 1], 0.6, 2.0, 1.0).requires_grad_(true));
    let (tv, sv) = (t.to_vec(), scale.to_vec());
    let prod = t.mul(&scale);
    close(&prod.to_vec(), &(0..40 * 3 * 700).map(|i| tv[i] * sv[(i / 700) % 3]).collect::<Vec<f32>>(), 0.0);
    let shifted = t.add(&scale);
    shifted.sum().backward();
    close(&scale.grad_vec().unwrap(), &[40.0 * 700.0; 3], 0.0);
}

#[test]
fn two_by_two_max_pool_matches_the_general_definition() {
    // (5, 7): 홀수 크기(마지막 행/열 버림)와 짧은 행. (6, 33): 8개씩 묶어 처리하는 구간을 지나고,
    // 값이 11칸 주기라 모든 창에서 위·아래 줄이 같은 값(첫 위치 선택)이 됨. NaN이 둘인 창은 마지막 NaN을 고름.
    for (h, w) in [(5, 7), (6, 33)] {
        let (oh, ow) = (h / 2, w / 2);
        let mut values: Vec<f32> = (0..2 * 3 * h * w).map(|i| ((i * 37 % 11) as f32) - 5.0).collect();
        (values[9], values[w + 8]) = (f32::NAN, f32::NAN);
        (values[w + 20], values[3 * w + 11]) = (100.0, 100.0);
        let x = Tensor::from_vec(values.clone(), &[2, 3, h, w]).requires_grad_(true);
        let y = x.max_pool2d(2, 2);
        assert_eq!(y.shape(), &[2, 3, oh, ow]);
        let (mut expected, mut picks) = (Vec::new(), Vec::new());
        for plane in 0..6 {
            for oy in 0..oh {
                for ox in 0..ow {
                    let (mut best, mut at) = (f32::NEG_INFINITY, 0);
                    for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                        let i = plane * h * w + (2 * oy + dy) * w + 2 * ox + dx;
                        if values[i] > best || values[i].is_nan() {
                            (best, at) = (values[i], i);
                        }
                    }
                    expected.push(best);
                    picks.push(at);
                }
            }
        }
        for (got, want) in y.to_vec().iter().zip(&expected) {
            assert!(got == want || (got.is_nan() && want.is_nan()), "{got} != {want}");
        }
        y.sum().backward();
        let mut grad = vec![0.0f32; values.len()];
        picks.iter().for_each(|&i| grad[i] += 1.0);
        close(&x.grad_vec().unwrap(), &grad, 0.0);
    }
}

#[test]
fn fast_tanh_matches_the_standard_tanh_and_its_edge_cases() {
    // 40_000개: 병렬 조각 경로를 지남. [-12, 12]는 다항식 구간(|x| < 0.625)과 지수 구간, 포화 구간을 모두 포함
    let n = 40_000;
    let mut values: Vec<f32> = (0..n).map(|i| -12.0 + 24.0 * (i as f32 + 0.5) / n as f32).collect();
    // 0 근처: 지수 식만 쓰면 상대 오차가 커지는 구간
    values.extend([1e-3, -1e-3, 1e-6, 3e-10, -1e-20, 1e-38, 0.6249, 0.625, -0.6251]);
    let x = Tensor::from_vec(values.clone(), &[values.len()]);
    let y = x.tanh().to_vec();
    for (&got, &v) in y.iter().zip(&values) {
        let want = (v as f64).tanh();
        assert!(((got as f64 - want) / want).abs() <= 5e-7, "tanh({v}) = {got}, expected {want}");
    }
    // 홀함수: 부호만 바꾼 입력은 부호만 바뀐 같은 값
    let mirrored = Tensor::from_vec(values.iter().map(|v| -v).collect(), &[values.len()]).tanh().to_vec();
    close(&mirrored, &y.iter().map(|v| -v).collect::<Vec<f32>>(), 0.0);

    let edge = Tensor::from_vec(vec![0.0, -0.0, 100.0, -100.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN], &[7]).tanh().to_vec();
    assert_eq!(&edge[..6], &[0.0, 0.0, 1.0, -1.0, 1.0, -1.0]);
    assert!(edge[1].is_sign_negative() && edge[6].is_nan());
}

#[test]
fn conv_layer_bias_and_large_pool_gradients_match_their_unfused_definitions() {
    let leaf = |t: &Tensor| Tensor::from_vec(t.to_vec(), t.shape()).requires_grad_(true);
    // 레이어 쪽(값 `y`, 입력 `x`, 가중치, 편향)과 편향을 따로 더한 쪽의 값·기울기가 같은지 확인
    let same = |fused: [&Tensor; 4], unfused: [&Tensor; 4]| {
        fused[0].square().mean().backward();
        unfused[0].square().mean().backward();
        close(&fused[0].to_vec(), &unfused[0].to_vec(), 0.0);
        for (a, b) in fused[1..].iter().zip(&unfused[1..]) {
            close(&a.grad_vec().unwrap(), &b.grad_vec().unwrap(), 1e-6);
        }
    };
    // Conv2d 레이어는 편향을 합성곱 안에서 더함 (n=3은 병렬, n=1은 순차 경로)
    for n in [3, 1] {
        let layer = Conv2d::new(2, 4, 3).padding(1);
        let x = wave(&[n, 2, 20, 20], 0.4, 0.0, 1.0).requires_grad_(true);
        let (x2, w2, b2) = (leaf(&x), leaf(&layer.weight), leaf(&layer.bias));
        let y2 = x2.conv2d(&w2, 1, 1).add(&b2.reshape(&[1, 4, 1, 1]));
        same([&layer.forward(&x), &x, &layer.weight, &layer.bias], [&y2, &x2, &w2, &b2]);
    }
    // 이미지가 크면 순전파를 (이미지, 출력 행 띠) 단위로 나눔: 한 장씩(순차 경로) 계산한 것과 같아야 함
    // [2, 3, 50, 53] 보폭 1: 16행 띠 3개 + 2행 띠 (16열에 못 미치는 좁은 띠 포함)
    // [2, 4, 90, 96] 보폭 2: 4행 띠 11개 + 1행 띠
    for (shape, stride) in [([2, 3, 50, 53], 1), ([2, 4, 90, 96], 2)] {
        let layer = Conv2d::new(shape[1], 5, 3).stride(stride).padding(1);
        let x = wave(&shape, 0.6, 0.0, 1.0);
        let image = |data: &[f32]| layer.forward(&Tensor::from_vec(data.to_vec(), &[1, shape[1], shape[2], shape[3]])).to_vec();
        let per_image: Vec<f32> = x.to_vec().chunks(shape[1] * shape[2] * shape[3]).flat_map(image).collect();
        close(&layer.forward(&x).to_vec(), &per_image, 1e-5);
    }
    // Linear 레이어도 편향을 행렬 곱 연산 안에서 더함 ([70, 500] -> 600은 병렬 덧셈, [4, 30, 16] -> 5는 순차 덧셈)
    for (shape, out) in [(vec![70, 500], 600), (vec![4, 30, 16], 5)] {
        let layer = Linear::new(*shape.last().unwrap(), out);
        let x = wave(&shape, 0.4, 0.0, 1.0).requires_grad_(true);
        let bias = layer.bias.as_ref().unwrap();
        let (x2, w2, b2) = (leaf(&x), leaf(&layer.weight), leaf(bias));
        let y2 = x2.matmul(&w2).add(&b2);
        same([&layer.forward(&x), &x, &layer.weight, bias], [&y2, &x2, &w2, &b2]);
    }
    // ConvTranspose2d 레이어도 같음
    let layer = ConvTranspose2d::new(3, 2, 3).stride(2).padding(1).output_padding(1);
    let x = wave(&[2, 3, 5, 6], 0.4, 0.0, 1.0).requires_grad_(true);
    let (x2, w2, b2) = (leaf(&x), leaf(&layer.weight), leaf(&layer.bias));
    let y2 = x2.conv_transpose2d(&w2, 2, 1, 1).add(&b2.reshape(&[1, 2, 1, 1]));
    same([&layer.forward(&x), &x, &layer.weight, &layer.bias], [&y2, &x2, &w2, &b2]);

    // 전치 합성곱은 배치를 이미지 단위로 병렬 처리: 이미지를 한 장씩(순차 경로) 계산해 모은 것과 같아야 함
    let x = wave(&[3, 3, 10, 12], 0.2, 0.0, 1.0).requires_grad_(true);
    let weight = wave(&[3, 2, 3, 3], 1.1, 0.0, 0.5).requires_grad_(true);
    let y = x.conv_transpose2d(&weight, 2, 1, 1);
    y.square().sum().backward();
    let (mut values, mut gx, mut gw) = (Vec::new(), Vec::new(), vec![0.0f32; weight.numel()]);
    for image in x.to_vec().chunks(3 * 10 * 12) {
        let (xi, wi) = (Tensor::from_vec(image.to_vec(), &[1, 3, 10, 12]).requires_grad_(true), leaf(&weight));
        let yi = xi.conv_transpose2d(&wi, 2, 1, 1);
        yi.square().sum().backward();
        values.extend(yi.to_vec());
        gx.extend(xi.grad_vec().unwrap());
        gw.iter_mut().zip(wi.grad_vec().unwrap()).for_each(|(a, v)| *a += v);
    }
    close(&y.to_vec(), &values, 1e-5);
    close(&x.grad_vec().unwrap(), &gx, 1e-4);
    close(&weight.grad_vec().unwrap(), &gw, 1e-3);

    // 풀링 역전파는 큰 입력을 평면 묶음으로 나눠 병렬로 흩뿌림: 창이 겹쳐도(k=3, stride=2) 순차 정의와 같아야 함
    let (n, c, h, w) = (2, 6, 80, 80);
    let x = wave(&[n, c, h, w], 0.9, 0.0, 1.0).requires_grad_(true);
    let y = x.max_pool2d(3, 2);
    let weights = wave(y.shape(), 2.3, 1.5, 1.0);
    y.mul(&weights).sum().backward();
    let (values, picks) = rustgears::kernels::max_pool2d(&x.to_vec(), n, c, h, w, 3, 2);
    assert_eq!(y.to_vec(), values);
    let mut grad = vec![0.0f32; n * c * h * w];
    picks.iter().zip(weights.to_vec()).for_each(|(&i, g)| grad[i] += g);
    close(&x.grad_vec().unwrap(), &grad, 0.0);
}

/// `im2col`의 빠른 경로(보폭 1, 출력 크기 = 입력 크기)가 정의와 같은 값을 냅니다.
#[test]
fn im2col_matches_its_definition_when_the_output_keeps_the_input_size() {
    // 뒤의 셋은 평면이 커널보다 작아, 밀어낸 복사가 평면을 통째로 벗어나는 경우
    for (c, h, w, k) in [(3, 5, 7, 3), (2, 6, 4, 5), (1, 4, 4, 1), (2, 1, 1, 3), (1, 1, 3, 5), (1, 2, 1, 5)] {
        let pad = k / 2;
        let x = Tensor::randn(&[c * h * w]).to_vec();
        // 버퍼를 재사용하는 호출자처럼 이전 값이 남아 있는 상태에서 시작
        let mut cols = vec![7.0f32; c * k * k * h * w];
        rustgears::kernels::im2col_into(&x, c, h, w, k, 1, pad, h, w, &mut cols);
        for (i, &v) in cols.iter().enumerate() {
            let (row, pos) = (i / (h * w), i % (h * w));
            let iy = (pos / w + row / k % k) as isize - pad as isize;
            let ix = (pos % w + row % k) as isize - pad as isize;
            let inside = iy >= 0 && iy < h as isize && ix >= 0 && ix < w as isize;
            let expected = if inside { x[(row / (k * k) * h + iy as usize) * w + ix as usize] } else { 0.0 };
            assert_eq!(v, expected, "[{c}, {h}, {w}] k {k}: row {row}, position {pos}");
        }
    }
}

#[test]
fn shape_and_selection_ops_match_reference_values_and_gradients() {
    let a = Tensor::arange(6).reshape(&[2, 3]).detach().requires_grad_(true);
    let b = wave(&[2, 2], 0.4, 0.0, 1.0).requires_grad_(true);

    // cat / stack
    let joined = Tensor::cat(&[&a, &b], 1);
    assert_eq!(joined.shape(), [2, 5]);
    close(&joined.to_vec()[..3], &[0.0, 1.0, 2.0], 0.0);
    close(&joined.to_vec()[5..8], &[3.0, 4.0, 5.0], 0.0);
    assert_eq!(Tensor::cat(&[&a, &a], 0).to_vec(), [a.to_vec(), a.to_vec()].concat());
    let stacked = Tensor::stack(&[&a, &a], 0);
    assert_eq!((stacked.shape(), stacked.at(&[1, 1, 2])), (&[2, 2, 3][..], 5.0));
    let weights = wave(&[2, 5], 0.9, 0.0, 1.0);
    let forward = || Tensor::cat(&[&a, &b], 1).mul(&weights).sum();
    forward().backward();
    check_gradient(&a, forward);
    check_gradient(&b, forward);
    rejects(|| drop(Tensor::cat(&[&a, &b], 0)));
    rejects(|| drop(Tensor::cat(&[], 0)));

    // narrow / squeeze / view
    let x = wave(&[2, 3, 4], 0.1, 0.0, 1.0).requires_grad_(true);
    let middle = x.narrow(1, 1, 2);
    assert_eq!(middle.shape(), [2, 2, 4]);
    assert_eq!(middle.at(&[1, 0, 3]), x.at(&[1, 1, 3]));
    assert_eq!(x.narrow(-1, 3, 1).squeeze(2).shape(), [2, 3]);
    assert_eq!(x.view(&[-1, 4]).shape(), [6, 4]);
    assert_eq!(x.view(&[2, -1]).shape(), [2, 12]);
    let weights = wave(&[2, 2, 4], 1.7, 0.0, 1.0);
    let forward = || x.narrow(1, 1, 2).mul(&weights).sum();
    x.zero_grad();
    forward().backward();
    check_gradient(&x, forward);
    rejects(|| drop(x.narrow(1, 2, 2)));
    rejects(|| drop(x.squeeze(0)));
    rejects(|| drop(x.view(&[-1, -1])));
    rejects(|| drop(x.view(&[5, -1])));

    // max / min
    let m = Tensor::from_slice(&[1.0, 5.0, 2.0, 7.0, 0.0, 3.0], &[2, 3]).requires_grad_(true);
    assert_eq!(m.max_dim(1, false).to_vec(), [5.0, 7.0]);
    assert_eq!(m.max_dim(0, true).shape(), [1, 3]);
    assert_eq!(m.min_dim(-1, false).to_vec(), [1.0, 0.0]);
    assert_eq!((m.max().item(), m.min().item()), (7.0, 0.0));
    m.max_dim(1, false).sum().backward();
    assert_eq!(m.grad_vec().unwrap(), [0.0, 1.0, 0.0, 1.0, 0.0, 0.0]);

    // masked_fill (마스크는 마지막 차원으로 브로드캐스트)
    let mask = Tensor::from_slice(&[0.0, 1.0, 0.0], &[3]);
    let filled = m.masked_fill(&mask, f32::NEG_INFINITY);
    assert_eq!(filled.to_vec(), [1.0, f32::NEG_INFINITY, 2.0, 7.0, f32::NEG_INFINITY, 3.0]);
    m.zero_grad();
    m.masked_fill(&mask, 0.0).sum().backward();
    assert_eq!(m.grad_vec().unwrap(), [1.0, 0.0, 1.0, 1.0, 0.0, 1.0]);
    rejects(|| drop(m.masked_fill(&Tensor::zeros(&[2]), 0.0)));
}

#[test]
fn display_shows_nested_structure_and_truncates_long_axes() {
    let small = Tensor::arange(6).reshape(&[2, 3]).detach();
    assert_eq!(
        small.to_string(),
        "tensor([[0.0000, 1.0000, 2.0000],\n        [3.0000, 4.0000, 5.0000]], shape=[2, 3], device=cpu)"
    );
    assert_eq!(Tensor::scalar(1.5).to_string(), "tensor(1.5000, shape=[], device=cpu)");
    assert_eq!(Tensor::zeros(&[0]).to_string(), "tensor([], shape=[0], device=cpu)");
    let long = Tensor::arange(100).to_string();
    assert_eq!(long, "tensor([0.0000, 1.0000, 2.0000, ..., 97.0000, 98.0000, 99.0000], shape=[100], device=cpu)");
}

#[test]
fn adamw_is_its_own_type_and_schedulers_read_the_optimizer_lr() {
    let w = Tensor::ones(&[2]).requires_grad_(true);
    let mut opt: AdamW = AdamW::new(vec![w.clone()], 0.5, 0.0).betas(0.9, 0.99).eps(1e-6);
    let mut scheduler = StepLr::new(&opt, 1, 0.5);
    assert_eq!(scheduler.current_lr(), 0.5);
    w.sum().backward();
    opt.step();
    scheduler.step(&mut opt);
    assert_eq!(opt.lr(), 0.25);
    assert!(w.to_vec().iter().all(|&v| v < 1.0));
    assert_eq!(ReduceLROnPlateau::new(&opt).current_lr(), 0.25);
}
