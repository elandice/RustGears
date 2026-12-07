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
