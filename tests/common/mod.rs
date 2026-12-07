//! 통합 테스트 공용 헬퍼.

use rustgears::prelude::*;

pub fn close(a: &[f32], b: &[f32], tolerance: f32) {
    assert_eq!(a.len(), b.len());
    for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
        assert!((a - b).abs() <= tolerance, "index {i}: {a} != {b}");
    }
}

/// `backward()`로 구한 `tensor`의 기울기를 중심 차분과 비교합니다 (`forward`는 스칼라 손실을 반환).
pub fn check_gradient(tensor: &Tensor, forward: impl Fn() -> Tensor) {
    let gradient = tensor.grad_vec().unwrap();
    let original = tensor.to_vec();
    let mut values = original.clone();
    let epsilon = 1e-3;
    for i in 0..values.len() {
        values[i] = original[i] + epsilon;
        tensor.copy_from_slice(&values);
        let plus = no_grad(|| forward().item());
        values[i] = original[i] - epsilon;
        tensor.copy_from_slice(&values);
        let minus = no_grad(|| forward().item());
        values[i] = original[i];
        close(&[gradient[i]], &[(plus - minus) / (2.0 * epsilon)], 2e-3);
    }
    tensor.copy_from_slice(&original);
}
