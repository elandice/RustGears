//! 자동 미분(Autograd)을 지원하는 다차원 텐서 연산자 모듈.

use super::{shape, Tensor};
use crate::autograd;
use crate::device::cpu::{build_with, fill_uninit, cpu_matmul_add_into, cpu_matmul_into, cpu_matmul_serial, cpu_matmul_tn, map2, MATMUL_PAR_THRESHOLD};
use crate::device::backend::exp_fast;
use crate::device::{BinaryOp, Device, UnaryOp};
use crate::kernels;
use rayon::prelude::*;
use std::ops::{Add, Div, Mul, Neg, Sub};

/// 두 텐서가 동일한 디바이스(CPU/GPU)에 위치하는지 검증합니다.
fn assert_same_device(a: &Tensor, b: &Tensor, op: &str) {
    assert_eq!(
        a.device(),
        b.device(),
        "{op}: expected all tensors to be on the same device, found {} and {}",
        a.device(),
        b.device()
    );
}

/// 동일 텐서인지 확인하여 데드락 없이 두 텐서의 데이터 버퍼 잠금을 안전하게 획득합니다.
fn with_pair<R>(a: &Tensor, b: &Tensor, f: impl FnOnce(&[f32], &[f32]) -> R) -> R {
    if a.id() == b.id() {
        let d = a.data();
        f(&d, &d)
    } else {
        let da = a.data();
        let db = b.data();
        f(&da, &db)
    }
}

/// 단항 연산자별 역전파 연산자 이름을 반환합니다.
fn unary_name(op: UnaryOp) -> &'static str {
    match op {
        UnaryOp::Neg => "NegBackward",
        UnaryOp::Exp => "ExpBackward",
        UnaryOp::Log => "LogBackward",
        UnaryOp::Relu => "ReluBackward",
        UnaryOp::Sigmoid => "SigmoidBackward",
        UnaryOp::Tanh => "TanhBackward",
        UnaryOp::Sqrt => "SqrtBackward",
        UnaryOp::Gelu => "GeluBackward",
        UnaryOp::Abs => "AbsBackward",
    }
}

/// 이항 연산에서 `b`가 `a` 위로 브로드캐스트되는 방식
enum BroadcastKind {
    /// 출력 형상이 `a`와 같고, `a`의 평탄 인덱스 `i`가 `b[(i / inner) % d]`와 짝이 되는 연속 블록 패턴.
    /// 같은 형상, `[D]` 편향, `[1, C, 1, 1]` 채널, `[T, K]` 마스크, `[.., 1]` keepdim, 원소 1개짜리 텐서가 모두 해당합니다.
    Block { d: usize, inner: usize },
    /// 사전 계산된 인덱스 맵을 사용하는 일반 NumPy 브로드캐스팅 폴백.
    General(Vec<usize>, Vec<usize>),
}

/// `b`가 `a` 위로 연속 블록 패턴으로 브로드캐스트되면 `(d, inner)`를 반환합니다 ([`BroadcastKind::Block`] 참조).
fn block_pattern(a: &[usize], b: &[usize]) -> Option<(usize, usize)> {
    let off = a.len().checked_sub(b.len())?;
    let bp = |i: usize| if i < off { 1 } else { b[i - off] };
    // b에서 크기가 1이 아닌 차원들이 차지하는 구간 [s, e): 그 안에서는 a와 차원이 같아야 함
    let s = (0..a.len()).find(|&i| bp(i) != 1).unwrap_or(a.len());
    let e = (0..a.len()).rfind(|&i| bp(i) != 1).map_or(s, |i| i + 1);
    if !(s..e).all(|i| bp(i) == a[i]) {
        return None;
    }
    let d: usize = a[s..e].iter().product();
    // 원소 1개짜리 b는 a 전체를 블록 하나로 취급 (원소 단위 행 루프를 피함)
    let inner = if d == 1 { a.iter().product() } else { a[e..].iter().product() };
    Some((d, inner))
}

/// `x`(a 형상)의 각 원소를 블록 패턴으로 짝지어진 `b` 원소와 함께 `f`에 적용합니다.
fn block_map(x: &[f32], b: &[f32], inner: usize, f: impl Fn(f32, f32) -> f32 + Sync) -> Vec<f32> {
    if x.is_empty() {
        return Vec::new();
    }
    // 조각 경계를 `b` 한 바퀴(inner == 1) 또는 한 블록(inner > 1)에 맞춤
    let unit = if inner == 1 { b.len() } else { inner };
    // SAFETY: 출력 조각과 같은 범위의 `x` 조각을 같은 크기로 나눠 짝지으므로 모든 원소가 쓰임
    unsafe {
        build_with(x.len(), unit, |start, out| {
            let xs = &x[start..start + out.len()];
            if inner == 1 {
                for (ro, rx) in out.chunks_mut(b.len()).zip(xs.chunks(b.len())) {
                    for ((o, &xv), &bv) in ro.iter_mut().zip(rx).zip(b) {
                        o.write(f(xv, bv));
                    }
                }
            } else {
                for (j, (ro, rx)) in out.chunks_mut(inner).zip(xs.chunks(inner)).enumerate() {
                    let bv = b[(start / inner + j) % b.len()];
                    for (o, &xv) in ro.iter_mut().zip(rx) {
                        o.write(f(xv, bv));
                    }
                }
            }
        })
    }
}

/// `f(x)`의 합계를 8개 누적기로 나눠 구합니다 (순차 합산과 달리 SIMD로 벡터화됨).
pub(crate) fn lane_sum(xs: &[f32], f: impl Fn(f32) -> f32) -> f32 {
    let mut acc = [0.0f32; 8];
    let (chunks, rest) = xs.as_chunks::<8>();
    for chunk in chunks {
        for (a, &v) in acc.iter_mut().zip(chunk) {
            *a += f(v);
        }
    }
    acc.iter().sum::<f32>() + rest.iter().map(|&v| f(v)).sum::<f32>()
}

/// 블록 패턴의 역방향: `g`(a 형상)를 `b`의 각 원소 위치로 합산합니다. `a`가 주어지면 `g * a`를 합산합니다.
fn block_reduce(g: &[f32], a: Option<&[f32]>, d: usize, inner: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; d];
    if g.is_empty() {
        return out;
    }
    if inner == 1 {
        for (r, rg) in g.chunks(d).enumerate() {
            match a {
                Some(a) => out.iter_mut().zip(rg).zip(&a[r * d..(r + 1) * d]).for_each(|((o, &gv), &av)| *o += gv * av),
                None => out.iter_mut().zip(rg).for_each(|(o, &gv)| *o += gv),
            }
        }
    } else if a.is_none() && g.len() >= 32 * 1024 {
        // 큰 입력: `b` 한 바퀴(d개 블록)씩 병렬로 합산한 뒤 순서대로 더함 (아래 순차 경로와 덧셈 순서가 같음)
        let rounds: Vec<Vec<f32>> = g.par_chunks(d * inner).map(|round| round.chunks(inner).map(|rg| lane_sum(rg, |v| v)).collect()).collect();
        for round in rounds {
            out.iter_mut().zip(round).for_each(|(o, s)| *o += s);
        }
    } else {
        for (j, rg) in g.chunks(inner).enumerate() {
            out[j % d] += match a {
                Some(a) => rg.iter().zip(&a[j * inner..(j + 1) * inner]).map(|(&gv, &av)| gv * av).sum::<f32>(),
                None => lane_sum(rg, |v| v),
            };
        }
    }
    out
}

impl Tensor {
    // ------------------------------------------------------------------
    // 요소별 이항 연산 (고속 경로 브로드캐스팅 지원)
    // ------------------------------------------------------------------

    /// 브로드캐스팅과 역전파 계산 그래프 기록을 지원하는 기본 이항 연산자
    fn binary(&self, other: &Tensor, op: BinaryOp) -> Tensor {
        assert_same_device(self, other, &format!("{op:?}"));
        let a_shape = self.shape().to_vec();
        let b_shape = other.shape().to_vec();
        let out_shape = shape::broadcast_shape(&a_shape, &b_shape).unwrap_or_else(|e| panic!("{op:?}: {e}"));
        let (an, bn) = (self.numel(), other.numel());

        let (data, bkind) = if a_shape == b_shape {
            // 같은 형상은 디바이스 백엔드(병렬 CPU / GPU 오프로드)로 보냄
            let backend = self.backend();
            (with_pair(self, other, |a, b| backend.binary(op, a, b)), BroadcastKind::Block { d: an, inner: 1 })
        } else if let Some((d, inner)) = block_pattern(&a_shape, &b_shape) {
            let out = with_pair(self, other, |a, b| block_map(a, b, inner, |x, y| op.apply(x, y)));
            (out, BroadcastKind::Block { d, inner })
        } else {
            let ma = shape::broadcast_index_map(&a_shape, &out_shape);
            let mb = shape::broadcast_index_map(&b_shape, &out_shape);
            let d = with_pair(self, other, |a, b| ma.iter().zip(&mb).map(|(&i, &j)| op.apply(a[i], b[j])).collect());
            (d, BroadcastKind::General(ma, mb))
        };

        let (a, b) = (self.clone(), other.clone());
        let name = match op {
            BinaryOp::Add => "AddBackward",
            BinaryOp::Sub => "SubBackward",
            BinaryOp::Mul => "MulBackward",
            BinaryOp::Div => "DivBackward",
        };
        Tensor::from_op(
            data,
            out_shape,
            self.device(),
            vec![self.clone(), other.clone()],
            name,
            Box::new(move |g| match &bkind {
                &BroadcastKind::Block { d, inner } => {
                    let ga = a.requires_grad().then(|| match op {
                        BinaryOp::Add | BinaryOp::Sub => g.to_vec(),
                        BinaryOp::Mul => block_map(g, &b.data(), inner, |gv, bv| gv * bv),
                        BinaryOp::Div => block_map(g, &b.data(), inner, |gv, bv| gv / bv),
                    });
                    let gb = b.requires_grad().then(|| {
                        // d(a op b)/db: Add = Σg, Sub = -Σg, Mul = Σ(g·a), Div = -Σ(g·a) / b²
                        let mut sum = match op {
                            BinaryOp::Add | BinaryOp::Sub => block_reduce(g, None, d, inner),
                            BinaryOp::Mul | BinaryOp::Div => block_reduce(g, Some(&a.data()), d, inner),
                        };
                        match op {
                            BinaryOp::Add | BinaryOp::Mul => {}
                            BinaryOp::Sub => sum.iter_mut().for_each(|v| *v = -*v),
                            BinaryOp::Div => sum.iter_mut().zip(b.data().iter()).for_each(|(v, &bv)| *v = -*v / (bv * bv)),
                        }
                        sum
                    });
                    vec![ga, gb]
                }
                BroadcastKind::General(ma, mb) => {
                    let n = g.len();
                    let need_vals = matches!(op, BinaryOp::Mul | BinaryOp::Div);
                    let ad = if need_vals { a.to_vec() } else { Vec::new() };
                    let bd = if need_vals { b.to_vec() } else { Vec::new() };
                    let ga = a.requires_grad().then(|| -> Vec<f32> {
                        match op {
                            BinaryOp::Add | BinaryOp::Sub => g.to_vec(),
                            BinaryOp::Mul => (0..n).map(|i| g[i] * bd[mb[i]]).collect(),
                            BinaryOp::Div => (0..n).map(|i| g[i] / bd[mb[i]]).collect(),
                        }
                    });
                    let gb = b.requires_grad().then(|| -> Vec<f32> {
                        match op {
                            BinaryOp::Add => g.to_vec(),
                            BinaryOp::Sub => g.iter().map(|v| -v).collect(),
                            BinaryOp::Mul => (0..n).map(|i| g[i] * ad[ma[i]]).collect(),
                            BinaryOp::Div => (0..n)
                                .map(|i| {
                                    let bv = bd[mb[i]];
                                    -g[i] * ad[ma[i]] / (bv * bv)
                                })
                                .collect(),
                        }
                    });
                    vec![
                        ga.map(|v| shape::reduce_by_map(&v, ma, an)),
                        gb.map(|v| shape::reduce_by_map(&v, mb, bn)),
                    ]
                }
            }),
        )
    }

    /// 두 텐서의 요소별 덧셈 (`+`, 브로드캐스팅 지원)
    pub fn add(&self, other: &Tensor) -> Tensor {
        self.binary(other, BinaryOp::Add)
    }
    /// 두 텐서의 요소별 뺄셈 (`-`, 브로드캐스팅 지원)
    pub fn sub(&self, other: &Tensor) -> Tensor {
        self.binary(other, BinaryOp::Sub)
    }
    /// 두 텐서의 요소별 곱셈 (`*`, 아다마르 곱, 브로드캐스팅 지원)
    pub fn mul(&self, other: &Tensor) -> Tensor {
        self.binary(other, BinaryOp::Mul)
    }
    /// 두 텐서의 요소별 나눗셈 (`/`, 브로드캐스팅 지원)
    pub fn div(&self, other: &Tensor) -> Tensor {
        self.binary(other, BinaryOp::Div)
    }

    // ------------------------------------------------------------------
    // 스칼라 연산 (Scalar ops)
    // ------------------------------------------------------------------

    /// 함수 `f`와 도함수 `df`를 적용하여 텐서의 각 원소를 변환하는 헬퍼 함수
    fn scalar_map(&self, name: &'static str, f: impl Fn(f32) -> f32, df: impl Fn(f32) -> f32 + Send + Sync + 'static) -> Tensor {
        let data: Vec<f32> = self.data().iter().map(|&x| f(x)).collect();
        let x = self.clone();
        Tensor::from_op(
            data,
            self.shape().to_vec(),
            self.device(),
            vec![self.clone()],
            name,
            Box::new(move |g| {
                let xd = x.data();
                vec![Some(g.iter().zip(xd.iter()).map(|(gv, &xv)| gv * df(xv)).collect())]
            }),
        )
    }

    /// 모든 원소에 스칼라 `s`를 더합니다.
    pub fn add_scalar(&self, s: f32) -> Tensor {
        self.scalar_map("AddScalarBackward", move |x| x + s, |_| 1.0)
    }

    /// 모든 원소에 스칼라 `s`를 곱합니다.
    pub fn mul_scalar(&self, s: f32) -> Tensor {
        self.scalar_map("MulScalarBackward", move |x| x * s, move |_| s)
    }

    /// 모든 원소를 스칼라 `s`로 나눕니다.
    pub fn div_scalar(&self, s: f32) -> Tensor {
        self.mul_scalar(1.0 / s)
    }

    /// 모든 원소에 스칼라 `p` 거듭제곱을 취합니다 (`x^p`).
    pub fn pow_scalar(&self, p: f32) -> Tensor {
        self.scalar_map("PowBackward", move |x| x.powf(p), move |x| p * x.powf(p - 1.0))
    }

    /// 모든 원소를 제곱합니다 (`x^2`).
    pub fn square(&self) -> Tensor {
        self.scalar_map("SquareBackward", |x| x * x, |x| 2.0 * x)
    }

    /// Leaky ReLU 활성화 함수를 적용합니다 (`x > 0 ? x : slope * x`).
    pub fn leaky_relu(&self, slope: f32) -> Tensor {
        self.scalar_map(
            "LeakyReluBackward",
            move |x| if x > 0.0 { x } else { slope * x },
            move |x| if x > 0.0 { 1.0 } else { slope },
        )
    }

    /// 모든 원소 값을 `[lo, hi]` 범위 내로 제한(클램핑)합니다.
    pub fn clamp(&self, lo: f32, hi: f32) -> Tensor {
        self.scalar_map("ClampBackward", move |x| x.clamp(lo, hi), move |x| if x >= lo && x <= hi { 1.0 } else { 0.0 })
    }

    // ------------------------------------------------------------------
    // 단항 연산 (디바이스 백엔드로 디스패치)
    // ------------------------------------------------------------------

    /// 단항 연산자를 백엔드 커널로 실행하고 미분 노드를 등록합니다.
    fn unary(&self, op: UnaryOp) -> Tensor {
        let y = self.backend().unary(op, &self.data());
        let needs_grad = autograd::is_grad_enabled() && self.requires_grad();
        let needs_y = matches!(op, UnaryOp::Exp | UnaryOp::Sigmoid | UnaryOp::Tanh | UnaryOp::Sqrt);
        let yc = if needs_grad && needs_y { y.clone() } else { Vec::new() };
        let x = self.clone();
        Tensor::from_op(
            y,
            self.shape().to_vec(),
            self.device(),
            vec![self.clone()],
            unary_name(op),
            Box::new(move |g| {
                let xd = x.data();
                // 도함수는 연산마다 입력 x나 출력 y 중 하나만 쓰므로 그쪽만 넘김
                let v: &[f32] = if needs_y { &yc } else { &xd };
                // 연산자를 루프 밖에서 고름: 루프 안에서 원소마다 match하면 벡터화되지 않음
                let grad = match op {
                    UnaryOp::Relu => map2(g, v, |gv, v| if v > 0.0 { gv } else { 0.0 }),
                    UnaryOp::Neg => map2(g, v, |gv, v| gv * UnaryOp::Neg.derivative(v, v)),
                    UnaryOp::Exp => map2(g, v, |gv, v| gv * UnaryOp::Exp.derivative(v, v)),
                    UnaryOp::Log => map2(g, v, |gv, v| gv * UnaryOp::Log.derivative(v, v)),
                    UnaryOp::Sigmoid => map2(g, v, |gv, v| gv * UnaryOp::Sigmoid.derivative(v, v)),
                    UnaryOp::Tanh => map2(g, v, |gv, v| gv * UnaryOp::Tanh.derivative(v, v)),
                    UnaryOp::Sqrt => map2(g, v, |gv, v| gv * UnaryOp::Sqrt.derivative(v, v)),
                    UnaryOp::Gelu => map2(g, v, |gv, v| gv * UnaryOp::Gelu.derivative(v, v)),
                    UnaryOp::Abs => map2(g, v, |gv, v| gv * UnaryOp::Abs.derivative(v, v)),
                };
                vec![Some(grad)]
            }),
        )
    }

    /// 부호 반전 (`-x`)
    pub fn neg(&self) -> Tensor {
        self.unary(UnaryOp::Neg)
    }
    /// 밑이 e인 지수 함수 (`e^x`)
    pub fn exp(&self) -> Tensor {
        self.unary(UnaryOp::Exp)
    }
    /// 자연로그 (`ln(x)`)
    pub fn log(&self) -> Tensor {
        self.unary(UnaryOp::Log)
    }
    /// 정류 선형 유닛 활성화 함수 (ReLU, `max(0, x)`)
    pub fn relu(&self) -> Tensor {
        self.unary(UnaryOp::Relu)
    }
    /// 로지스틱 시그모이드 활성화 함수 (`1 / (1 + e^-x)`)
    pub fn sigmoid(&self) -> Tensor {
        self.unary(UnaryOp::Sigmoid)
    }
    /// 하이퍼볼릭 탄젠트 활성화 함수 (`tanh(x)`)
    pub fn tanh(&self) -> Tensor {
        self.unary(UnaryOp::Tanh)
    }
    /// 제곱근 (`sqrt(x)`)
    pub fn sqrt(&self) -> Tensor {
        self.unary(UnaryOp::Sqrt)
    }
    /// 가우스 오차 선형 유닛 활성화 함수 (GELU)
    pub fn gelu(&self) -> Tensor {
        self.unary(UnaryOp::Gelu)
    }
    /// 절댓값 (`|x|`)
    pub fn abs(&self) -> Tensor {
        self.unary(UnaryOp::Abs)
    }

    // ------------------------------------------------------------------
    // 선형대수 연산 (Linear algebra)
    // ------------------------------------------------------------------

    /// 행렬 곱셈 연산:
    /// `[..., k] @ [k, n]`, `[b, m, k] @ [b, k, n]`, `[k] @ [k, n]`을 지원합니다.
    pub fn matmul(&self, other: &Tensor) -> Tensor {
        match (self.ndim(), other.ndim()) {
            (a, 2) if a >= 2 => self.mm(other, None),
            (1, 2) => {
                let k = self.shape()[0];
                let n = other.shape()[1];
                self.reshape(&[1, k]).mm(other, None).reshape(&[n])
            }
            (3, 3) => self.bmm(other),
            (a, b) => panic!("matmul: unsupported ranks {a} and {b} (shapes {:?}, {:?})", self.shape(), other.shape()),
        }
    }

    /// `[..., k] @ [k, n] + bias[n]` (`Linear` 레이어용). 편향을 별도의 덧셈 연산으로 두면 역전파에서
    /// 기울기 전체를 한 번 더 복사하게 됩니다.
    pub(crate) fn linear(&self, weight: &Tensor, bias: Option<&Tensor>) -> Tensor {
        assert!(self.ndim() >= 2 && weight.ndim() == 2, "linear: expected [..., in] input and [in, out] weight");
        self.mm(weight, bias)
    }

    /// `[..., k] @ [k, n] -> [..., n]`: 앞쪽 차원들은 복사 없이 행으로 펼쳐 한 번의 행렬 곱으로 처리합니다.
    /// `bias`(`[n]`)가 있으면 각 행에 더합니다.
    fn mm(&self, other: &Tensor, bias: Option<&Tensor>) -> Tensor {
        assert_same_device(self, other, "matmul");
        let lead = &self.shape()[..self.ndim() - 1];
        let (m, k) = (lead.iter().product::<usize>(), self.shape()[self.ndim() - 1]);
        let (k2, n) = (other.shape()[0], other.shape()[1]);
        let mut out_shape = lead.to_vec();
        out_shape.push(n);
        assert_eq!(k, k2, "matmul: shape mismatch {:?} @ {:?}", self.shape(), other.shape());
        let be = self.backend();
        let mut out = with_pair(self, other, |a, b| be.matmul(a, b, m, k, n));
        if let Some(bias) = bias {
            assert_same_device(self, bias, "linear");
            assert_eq!(bias.shape(), [n], "linear: bias must be [out_features]");
            let bd = bias.data();
            let bd: &[f32] = &bd;
            let add = |rows: &mut [f32]| {
                for row in rows.chunks_exact_mut(n.max(1)) {
                    row.iter_mut().zip(bd).for_each(|(v, &b)| *v += b);
                }
            };
            if out.len() >= 32 * 1024 {
                out.par_chunks_mut(n * (16 * 1024usize).div_ceil(n)).for_each(add);
            } else {
                add(&mut out);
            }
        }
        let (a, b) = (self.clone(), other.clone());
        let need_gbias = bias.is_some_and(|b| b.requires_grad());
        Tensor::from_op(
            out,
            out_shape,
            self.device(),
            [self, other].into_iter().chain(bias).cloned().collect(),
            "MmBackward",
            Box::new(move |g| {
                let ga = a.requires_grad().then(|| {
                    let bt = shape::transpose2d(&b.data(), k, n);
                    be.matmul(g, &bt, m, n, k)
                });
                let gb = b.requires_grad().then(|| {
                    if a.device() == Device::Cpu {
                        cpu_matmul_tn(&a.data(), g, m, k, n)
                    } else {
                        let at = shape::transpose2d(&a.data(), m, k);
                        be.matmul(&at, g, k, m, n)
                    }
                });
                // 편향 기울기: 열별 합
                let gbias = need_gbias.then(|| block_reduce(g, None, n, 1));
                vec![ga, gb, gbias]
            }),
        )
    }

    /// 배치 행렬 곱셈: `[b, m, k] @ [b, k, n] -> [b, m, n]`
    pub fn bmm(&self, other: &Tensor) -> Tensor {
        assert_same_device(self, other, "bmm");
        assert!(self.ndim() == 3 && other.ndim() == 3, "bmm expects 3-D tensors");
        let (bs, m, k) = (self.shape()[0], self.shape()[1], self.shape()[2]);
        let (bs2, k2, n) = (other.shape()[0], other.shape()[1], other.shape()[2]);
        assert!(bs == bs2 && k == k2, "bmm: shape mismatch {:?} @ {:?}", self.shape(), other.shape());
        let be = self.backend();
        // CPU에서는 배치 항목을 결과 버퍼에 직접 쓰고, 전체 연산량이 크면 항목 단위로 병렬 처리
        let on_cpu = self.device() == Device::Cpu;
        let parallel = bs > 1 && bs * m * k * n >= MATMUL_PAR_THRESHOLD;
        let out = with_pair(self, other, |a, b| {
            if on_cpu {
                let mut out = vec![0.0; bs * m * n];
                for_each_batch(&mut out, m * n, parallel, || (), |_, i, c| {
                    cpu_matmul_into(&a[i * m * k..(i + 1) * m * k], &b[i * k * n..(i + 1) * k * n], c, m, k, n);
                });
                return out;
            }
            let mut out = Vec::with_capacity(bs * m * n);
            for i in 0..bs {
                out.extend(be.matmul(&a[i * m * k..(i + 1) * m * k], &b[i * k * n..(i + 1) * k * n], m, k, n));
            }
            out
        });
        let (a, b) = (self.clone(), other.clone());
        Tensor::from_op(
            out,
            vec![bs, m, n],
            self.device(),
            vec![self.clone(), other.clone()],
            "BmmBackward",
            Box::new(move |g| {
                let ad = a.data();
                let bd = b.data();
                if on_cpu {
                    // dA = G @ B^T, dB = A^T @ G: 전치는 스레드별 재사용 버퍼에, 결과는 출력 버퍼에 직접 씀
                    let (ad, bd): (&[f32], &[f32]) = (&ad, &bd);
                    let ga = a.requires_grad().then(|| {
                        let mut ga = vec![0.0; bs * m * k];
                        for_each_batch(&mut ga, m * k, parallel, || vec![0.0; k * n], |bt, i, out| {
                            shape::transpose2d_into(&bd[i * k * n..(i + 1) * k * n], k, n, bt);
                            cpu_matmul_into(&g[i * m * n..(i + 1) * m * n], bt, out, m, n, k);
                        });
                        ga
                    });
                    let gb = b.requires_grad().then(|| {
                        let mut gb = vec![0.0; bs * k * n];
                        for_each_batch(&mut gb, k * n, parallel, || vec![0.0; m * k], |at, i, out| {
                            shape::transpose2d_into(&ad[i * m * k..(i + 1) * m * k], m, k, at);
                            cpu_matmul_into(at, &g[i * m * n..(i + 1) * m * n], out, k, m, n);
                        });
                        gb
                    });
                    return vec![ga, gb];
                }
                let mut ga = a.requires_grad().then(|| Vec::with_capacity(bs * m * k));
                let mut gb = b.requires_grad().then(|| Vec::with_capacity(bs * k * n));
                for i in 0..bs {
                    let gi = &g[i * m * n..(i + 1) * m * n];
                    if let Some(ga) = ga.as_mut() {
                        let bt = shape::transpose2d(&bd[i * k * n..(i + 1) * k * n], k, n);
                        ga.extend(be.matmul(gi, &bt, m, n, k));
                    }
                    if let Some(gb) = gb.as_mut() {
                        let at = shape::transpose2d(&ad[i * m * k..(i + 1) * m * k], m, k);
                        gb.extend(be.matmul(&at, gi, k, m, n));
                    }
                }
                vec![ga, gb]
            }),
        )
    }

    // ------------------------------------------------------------------
    // 형상 조작 (Shape manipulation)
    // ------------------------------------------------------------------

    /// 텐서의 형태(Shape)를 변경합니다 (원소의 총 개수는 일치해야 함).
    pub fn reshape(&self, new_shape: &[usize]) -> Tensor {
        let n: usize = new_shape.iter().product();
        assert_eq!(n, self.numel(), "reshape: cannot reshape {:?} into {:?}", self.shape(), new_shape);
        Tensor::from_op(
            self.to_vec(),
            new_shape.to_vec(),
            self.device(),
            vec![self.clone()],
            "ReshapeBackward",
            Box::new(|g| vec![Some(g.to_vec())]),
        )
    }

    /// `start_dim`부터 마지막 차원까지를 단일 차원으로 평탄화합니다.
    pub fn flatten(&self, start_dim: usize) -> Tensor {
        assert!(start_dim <= self.ndim(), "flatten: start_dim {start_dim} out of range for shape {:?}", self.shape());
        let mut s: Vec<usize> = self.shape()[..start_dim].to_vec();
        s.push(self.shape()[start_dim..].iter().product());
        self.reshape(&s)
    }

    /// 지정된 `dim` 위치에 크기 1인 새로운 차원을 삽입합니다.
    pub fn unsqueeze(&self, dim: usize) -> Tensor {
        assert!(dim <= self.ndim(), "unsqueeze: dim {dim} out of range for shape {:?}", self.shape());
        let mut s = self.shape().to_vec();
        s.insert(dim, 1);
        self.reshape(&s)
    }

    /// 주어진 순열(`perm`)에 따라 차원 축들을 재배치합니다.
    pub fn permute(&self, perm: &[usize]) -> Tensor {
        let (data, out_shape) = shape::permute(&self.data(), self.shape(), perm);
        let in_shape = self.shape().to_vec();
        let mut inv = vec![0; perm.len()];
        for (i, &p) in perm.iter().enumerate() {
            inv[p] = i;
        }
        let os = out_shape.clone();
        Tensor::from_op(
            data,
            out_shape,
            self.device(),
            vec![self.clone()],
            "PermuteBackward",
            Box::new(move |g| {
                let (gi, s) = shape::permute(g, &os, &inv);
                debug_assert_eq!(s, in_shape);
                vec![Some(gi)]
            }),
        )
    }

    /// 두 차원 `d0`과 `d1`의 축을 맞바꿉니다.
    pub fn transpose(&self, d0: usize, d1: usize) -> Tensor {
        assert!(d0 < self.ndim() && d1 < self.ndim(), "transpose: dims ({d0}, {d1}) out of range for shape {:?}", self.shape());
        let mut perm: Vec<usize> = (0..self.ndim()).collect();
        perm.swap(d0, d1);
        self.permute(&perm)
    }

    /// 2차원 텐서의 행과 열을 전치(Transpose)합니다.
    pub fn t(&self) -> Tensor {
        assert_eq!(self.ndim(), 2, "t() expects a 2-D tensor");
        self.transpose(0, 1)
    }

    /// 크기가 1인 `dim` 차원을 제거합니다.
    pub fn squeeze(&self, dim: usize) -> Tensor {
        assert!(
            dim < self.ndim() && self.shape()[dim] == 1,
            "squeeze: dim {dim} is not a size-1 dimension of shape {:?}",
            self.shape()
        );
        let mut s = self.shape().to_vec();
        s.remove(dim);
        self.reshape(&s)
    }

    /// `-1`을 한 번 쓸 수 있는 [`reshape`](Self::reshape): 그 차원은 나머지 크기로부터 계산합니다 (예: `x.view(&[-1, 4])`).
    pub fn view(&self, shape: &[isize]) -> Tensor {
        assert!(
            shape.iter().all(|&d| d >= -1) && shape.iter().filter(|&&d| d < 0).count() <= 1,
            "view: dims must be >= 0 with at most one -1, got {shape:?}"
        );
        let known: usize = shape.iter().filter(|&&d| d >= 0).map(|&d| d as usize).product();
        let inferred = self.numel().checked_div(known).unwrap_or(0);
        let s: Vec<usize> = shape.iter().map(|&d| if d < 0 { inferred } else { d as usize }).collect();
        self.reshape(&s)
    }

    /// `dim` 차원에서 `[start, start + len)` 구간을 잘라냅니다 (미분 가능).
    pub fn narrow(&self, dim: isize, start: usize, len: usize) -> Tensor {
        let d = self.dim_index(dim);
        let (outer, size, inner) = shape::split_at_dim(self.shape(), d);
        assert!(
            start <= size && len <= size - start,
            "narrow: start {start} + len {len} exceeds dim {d} of shape {:?}",
            self.shape()
        );
        let x = self.data();
        let mut out = Vec::with_capacity(outer * len * inner);
        for o in 0..outer {
            out.extend_from_slice(&x[(o * size + start) * inner..(o * size + start + len) * inner]);
        }
        drop(x);
        let mut s = self.shape().to_vec();
        s[d] = len;
        Tensor::from_op(
            out,
            s,
            self.device(),
            vec![self.clone()],
            "NarrowBackward",
            Box::new(move |g| {
                let mut gx = vec![0.0; outer * size * inner];
                let block = len * inner;
                for o in 0..outer {
                    gx[(o * size + start) * inner..(o * size + start) * inner + block].copy_from_slice(&g[o * block..(o + 1) * block]);
                }
                vec![Some(gx)]
            }),
        )
    }

    /// 텐서들을 `dim` 차원으로 이어 붙입니다 (나머지 차원은 같아야 함, 미분 가능).
    pub fn cat(tensors: &[&Tensor], dim: isize) -> Tensor {
        let first = *tensors.first().expect("cat: needs at least one tensor");
        let d = first.dim_index(dim);
        let (outer, _, inner) = shape::split_at_dim(first.shape(), d);
        // sizes[i]: 바깥 블록 하나에서 i번째 텐서가 차지하는 원소 수
        let mut sizes = Vec::with_capacity(tensors.len());
        for t in tensors {
            assert_same_device(first, t, "cat");
            let matches = t.ndim() == first.ndim() && (0..t.ndim()).all(|i| i == d || t.shape()[i] == first.shape()[i]);
            assert!(matches, "cat: shape {:?} does not match {:?} outside dim {d}", t.shape(), first.shape());
            sizes.push(t.shape()[d] * inner);
        }
        let total: usize = sizes.iter().sum();
        let mut out = vec![0.0; outer * total];
        let mut offset = 0;
        // 같은 텐서가 두 번 들어와도 안전하도록 한 번에 하나씩만 잠근다
        for (t, &n) in tensors.iter().zip(&sizes) {
            let x = t.data();
            for o in 0..outer {
                out[o * total + offset..o * total + offset + n].copy_from_slice(&x[o * n..(o + 1) * n]);
            }
            offset += n;
        }
        let mut s = first.shape().to_vec();
        s[d] = tensors.iter().map(|t| t.shape()[d]).sum();
        Tensor::from_op(
            out,
            s,
            first.device(),
            tensors.iter().map(|&t| t.clone()).collect(),
            "CatBackward",
            Box::new(move |g| {
                let mut offset = 0;
                sizes
                    .iter()
                    .map(|&n| {
                        let gx = (0..outer).flat_map(|o| &g[o * total + offset..o * total + offset + n]).copied().collect();
                        offset += n;
                        Some(gx)
                    })
                    .collect()
            }),
        )
    }

    /// 같은 형상의 텐서들을 새 `dim` 차원으로 쌓습니다 (미분 가능).
    pub fn stack(tensors: &[&Tensor], dim: usize) -> Tensor {
        let expanded: Vec<Tensor> = tensors.iter().map(|t| t.unsqueeze(dim)).collect();
        Tensor::cat(&expanded.iter().collect::<Vec<_>>(), dim as isize)
    }

    /// `mask`가 0이 아닌 위치를 `value`로 채웁니다 (`mask`는 이 텐서의 형상으로 브로드캐스트 가능해야 함, 미분 가능).
    pub fn masked_fill(&self, mask: &Tensor, value: f32) -> Tensor {
        assert_same_device(self, mask, "masked_fill");
        let fits = shape::broadcast_shape(mask.shape(), self.shape()).is_ok_and(|s| s == self.shape());
        assert!(fits, "masked_fill: mask shape {:?} is not broadcastable to {:?}", mask.shape(), self.shape());
        let keep: Vec<bool> = {
            let m = mask.data();
            shape::broadcast_index_map(mask.shape(), self.shape()).iter().map(|&i| m[i] == 0.0).collect()
        };
        let out = self.data().iter().zip(&keep).map(|(&x, &k)| if k { x } else { value }).collect();
        Tensor::from_op(
            out,
            self.shape().to_vec(),
            self.device(),
            vec![self.clone()],
            "MaskedFillBackward",
            Box::new(move |g| vec![Some(g.iter().zip(&keep).map(|(&g, &k)| if k { g } else { 0.0 }).collect())]),
        )
    }

    /// 이 텐서를 `device`에 둔 **새 텐서**를 반환합니다 (원본은 그대로, 미분 이력 유지).
    /// 이미 그 디바이스에 있으면 같은 텐서를 돌려줍니다. `torch.Tensor.to`와 같은 의미입니다.
    pub fn to(&self, device: Device) -> Tensor {
        if device == self.device() {
            return self.clone();
        }
        Tensor::from_op(
            self.to_vec(),
            self.shape().to_vec(),
            device,
            vec![self.clone()],
            "ToDeviceBackward",
            Box::new(|g| vec![Some(g.to_vec())]),
        )
    }

    // ------------------------------------------------------------------
    // 집계 및 축소 연산 (Reductions)
    // ------------------------------------------------------------------

    /// 텐서의 모든 원소를 합산하여 스칼라 텐서로 반환합니다.
    pub fn sum(&self) -> Tensor {
        let s: f32 = self.data().iter().sum();
        let n = self.numel();
        Tensor::from_op(vec![s], vec![], self.device(), vec![self.clone()], "SumBackward", Box::new(move |g| vec![Some(vec![g[0]; n])]))
    }

    /// 텐서의 모든 원소에 대한 평균값을 계산하여 스칼라 텐서로 반환합니다.
    pub fn mean(&self) -> Tensor {
        let n = self.numel().max(1) as f32;
        self.sum().mul_scalar(1.0 / n)
    }

    /// 지정한 차원(`dim`)을 따라 합계를 계산합니다 (`keepdim`이 참이면 축소된 차원을 크기 1로 유지).
    pub fn sum_dim(&self, dim: isize, keepdim: bool) -> Tensor {
        let d = self.dim_index(dim);
        let (outer, size, inner) = shape::split_at_dim(self.shape(), d);
        let x = self.data();
        let mut out = vec![0.0; outer * inner];
        if inner == 1 && size > 0 {
            // 마지막 차원 축소: 행마다 연속 구간을 그대로 합산 (LayerNorm 등의 주 경로)
            for (dst, row) in out.iter_mut().zip(x.chunks_exact(size)) {
                *dst = row.iter().sum();
            }
        } else {
            for o in 0..outer {
                for j in 0..size {
                    let base = (o * size + j) * inner;
                    for i in 0..inner {
                        out[o * inner + i] += x[base + i];
                    }
                }
            }
        }
        drop(x);
        let mut s = self.shape().to_vec();
        if keepdim {
            s[d] = 1;
        } else {
            s.remove(d);
        }
        Tensor::from_op(
            out,
            s,
            self.device(),
            vec![self.clone()],
            "SumDimBackward",
            Box::new(move |g| {
                let mut gx = vec![0.0; outer * size * inner];
                if inner == 1 && size > 0 {
                    for (row, &gv) in gx.chunks_exact_mut(size).zip(g) {
                        row.fill(gv);
                    }
                } else {
                    for o in 0..outer {
                        for j in 0..size {
                            let base = (o * size + j) * inner;
                            gx[base..base + inner].copy_from_slice(&g[o * inner..(o + 1) * inner]);
                        }
                    }
                }
                vec![Some(gx)]
            }),
        )
    }

    /// `dim` 차원을 따라 최댓값을 구합니다 (기울기는 구간마다 첫 최댓값 위치로만 전달).
    pub fn max_dim(&self, dim: isize, keepdim: bool) -> Tensor {
        let d = self.dim_index(dim);
        let (outer, size, inner) = shape::split_at_dim(self.shape(), d);
        assert!(size > 0, "max_dim: dim {d} of shape {:?} is empty", self.shape());
        let x = self.data();
        let mut out = vec![0.0; outer * inner];
        // arg[k]: k번째 출력의 최댓값이 입력 버퍼에서 놓인 위치
        let mut arg = vec![0usize; outer * inner];
        for o in 0..outer {
            for j in 0..size {
                let base = (o * size + j) * inner;
                for i in 0..inner {
                    let k = o * inner + i;
                    if j == 0 || x[base + i] > out[k] {
                        out[k] = x[base + i];
                        arg[k] = base + i;
                    }
                }
            }
        }
        drop(x);
        let n = self.numel();
        let mut s = self.shape().to_vec();
        if keepdim {
            s[d] = 1;
        } else {
            s.remove(d);
        }
        Tensor::from_op(
            out,
            s,
            self.device(),
            vec![self.clone()],
            "MaxDimBackward",
            Box::new(move |g| {
                let mut gx = vec![0.0; n];
                for (&a, &gv) in arg.iter().zip(g) {
                    gx[a] += gv;
                }
                vec![Some(gx)]
            }),
        )
    }

    /// `dim` 차원을 따라 최솟값을 구합니다.
    pub fn min_dim(&self, dim: isize, keepdim: bool) -> Tensor {
        self.neg().max_dim(dim, keepdim).neg()
    }

    /// 모든 원소 중 최댓값을 스칼라 텐서로 반환합니다.
    pub fn max(&self) -> Tensor {
        self.reshape(&[self.numel()]).max_dim(0, false)
    }

    /// 모든 원소 중 최솟값을 스칼라 텐서로 반환합니다.
    pub fn min(&self) -> Tensor {
        self.reshape(&[self.numel()]).min_dim(0, false)
    }

    /// 지정한 차원(`dim`)을 따라 평균을 계산합니다.
    pub fn mean_dim(&self, dim: isize, keepdim: bool) -> Tensor {
        let n = self.size(dim) as f32;
        self.sum_dim(dim, keepdim).mul_scalar(1.0 / n)
    }

    /// 지정한 차원(`dim`)을 따라 편향 분산(Biased variance)을 계산합니다.
    pub fn var_dim(&self, dim: isize, keepdim: bool) -> Tensor {
        let mu = self.mean_dim(dim, true);
        let c = self.sub(&mu);
        c.square().mean_dim(dim, keepdim)
    }

    /// 지정한 축(`dim`)을 따라 수치적으로 안정적인 소프트맥스(Softmax)를 계산합니다.
    pub fn softmax(&self, dim: isize) -> Tensor {
        let d = self.dim_index(dim);
        let (outer, size, inner) = shape::split_at_dim(self.shape(), d);
        let y = softmax_raw(&self.data(), outer, size, inner);
        let yc = if autograd::is_grad_enabled() && self.requires_grad() { y.clone() } else { Vec::new() };
        Tensor::from_op(
            y,
            self.shape().to_vec(),
            self.device(),
            vec![self.clone()],
            "SoftmaxBackward",
            Box::new(move |g| {
                if inner == 1 && size > 0 {
                    let row = |((gxr, gr), yr): ((&mut [f32], &[f32]), &[f32])| {
                        // g·y를 먼저 출력 자리에 써서 8개 누적기로 합산 (순차 합산은 벡터화되지 않음)
                        gxr.iter_mut().zip(gr).zip(yr).for_each(|((dst, &gv), &yv)| *dst = gv * yv);
                        let dot = lane_sum(gxr, |v| v);
                        for ((dst, &gv), &yv) in gxr.iter_mut().zip(gr).zip(yr) {
                            *dst = yv * (gv - dot);
                        }
                    };
                    // SAFETY: `fill_uninit`이 조각의 모든 원소를 씀
                    let gx = unsafe {
                        build_with(g.len(), size, |start, piece| {
                            let range = start..start + piece.len();
                            let rows = g[range.clone()].chunks(size).zip(yc[range].chunks(size));
                            fill_uninit(piece, 0.0).chunks_mut(size).zip(rows).for_each(|(gxr, (gr, yr))| row(((gxr, gr), yr)));
                        })
                    };
                    return vec![Some(gx)];
                }
                let mut gx = vec![0.0; g.len()];
                for o in 0..outer {
                    for i in 0..inner {
                        let idx = |j: usize| (o * size + j) * inner + i;
                        let dot: f32 = (0..size).map(|j| g[idx(j)] * yc[idx(j)]).sum();
                        for j in 0..size {
                            gx[idx(j)] = yc[idx(j)] * (g[idx(j)] - dot);
                        }
                    }
                }
                vec![Some(gx)]
            }),
        )
    }

    /// 지정한 축(`dim`)을 따라 수치적으로 안정적인 로그 소프트맥스(Log-Softmax)를 계산합니다.
    pub fn log_softmax(&self, dim: isize) -> Tensor {
        let d = self.dim_index(dim);
        let (outer, size, inner) = shape::split_at_dim(self.shape(), d);
        // softmax를 거치지 않고 `x - logsumexp(x)`로 직접 계산: 확률이 0으로 언더플로해도 값이 잘리지 않음
        let x = self.data();
        let mut y = vec![0.0; x.len()];
        for o in 0..outer {
            for i in 0..inner {
                let idx = |j: usize| (o * size + j) * inner + i;
                let mx = (0..size).map(|j| x[idx(j)]).fold(f32::NEG_INFINITY, f32::max);
                let lse = mx + (0..size).map(|j| (x[idx(j)] - mx).exp()).sum::<f32>().ln();
                for j in 0..size {
                    y[idx(j)] = x[idx(j)] - lse;
                }
            }
        }
        drop(x);
        let yc = y.clone();
        Tensor::from_op(
            y,
            self.shape().to_vec(),
            self.device(),
            vec![self.clone()],
            "LogSoftmaxBackward",
            Box::new(move |g| {
                let mut gx = vec![0.0; g.len()];
                for o in 0..outer {
                    for i in 0..inner {
                        let idx = |j: usize| (o * size + j) * inner + i;
                        let gs: f32 = (0..size).map(|j| g[idx(j)]).sum();
                        for j in 0..size {
                            gx[idx(j)] = g[idx(j)] - yc[idx(j)].exp() * gs;
                        }
                    }
                }
                vec![Some(gx)]
            }),
        )
    }

    // ------------------------------------------------------------------
    // 합성곱 및 풀링 연산 (Convolution / Pooling)
    // ------------------------------------------------------------------

    /// 2차원 합성곱 연산: `self`: `[N, C, H, W]`, `weight`: `[O, C, k, k]` -> `[N, O, OH, OW]`
    pub fn conv2d(&self, weight: &Tensor, stride: usize, padding: usize) -> Tensor {
        self.conv2d_bias(weight, None, stride, padding)
    }

    /// [`Tensor::conv2d`]에 채널별 편향 `[O]` 덧셈을 합친 연산 (`Conv2d` 레이어용).
    /// 편향을 별도의 덧셈 연산으로 두면 순전파·역전파에서 출력 전체를 한 번씩 더 훑고 복사하게 됩니다.
    pub(crate) fn conv2d_bias(&self, weight: &Tensor, bias: Option<&Tensor>, stride: usize, padding: usize) -> Tensor {
        assert_same_device(self, weight, "conv2d");
        assert_eq!(self.ndim(), 4, "conv2d input must be [N,C,H,W], got {:?}", self.shape());
        assert_eq!(weight.ndim(), 4, "conv2d weight must be [O,C,k,k]");
        let (n, c, h, w) = (self.shape()[0], self.shape()[1], self.shape()[2], self.shape()[3]);
        let (o, wc, k, k2) = (weight.shape()[0], weight.shape()[1], weight.shape()[2], weight.shape()[3]);
        assert!(wc == c && k == k2, "conv2d: weight {:?} incompatible with input {:?}", weight.shape(), self.shape());
        let be = self.backend();
        let mm = |a: &[f32], b: &[f32], m: usize, kk: usize, nn: usize| be.matmul(a, b, m, kk, nn);
        if let Some(b) = bias {
            assert_same_device(self, b, "conv2d");
            assert_eq!(b.shape(), [o], "conv2d: bias must be [O]");
        }
        let (out, oh, ow) = {
            let bd = bias.map(|b| b.data());
            let bd = bd.as_ref().map(|d| &d[..]);
            with_pair(self, weight, |x, wt| kernels::conv2d_forward_bias(x, wt, bd, n, c, h, w, o, k, stride, padding, &mm))
        };
        let (x, wt) = (self.clone(), weight.clone());
        let need_gbias = bias.is_some_and(|b| b.requires_grad());
        Tensor::from_op(
            out,
            vec![n, o, oh, ow],
            self.device(),
            [self, weight].into_iter().chain(bias).cloned().collect(),
            "Conv2dBackward",
            Box::new(move |g| {
                let l = oh * ow;
                // 편향 기울기: 채널별 합
                let gbias = need_gbias.then(|| block_reduce(g, None, o, l));
                let ckk = c * k * k;
                let img_stride = c * h * w;
                let out_stride = o * l;
                let need_gw = wt.requires_grad();
                let need_gx = x.requires_grad();
                let xd = x.data();
                let wd = wt.data();
                let wt_t = if need_gx { shape::transpose2d(&wd, o, ckk) } else { Vec::new() };
                // 가중치 기울기는 전치된 형태 `gw^T[ckk, o] += cols[ckk, l] @ gb^T[l, o]`로 누적합니다
                // (4x16 블록 커널을 쓰기 위함; 작은 `gb`만 전치하면 됨).

                if n >= 2 && (need_gw || need_gx) {
                    // 병렬 조각마다 임시 버퍼(cols 등)를 새로 만들므로 조각을 스레드당 2개꼴로 묶음
                    // (측정: 이미지 1장씩 나누면 15% 느리고, 스레드당 1개로 묶으면 분배가 고르지 않아 더 느림)
                    let min_len = n.div_ceil(2 * rayon::current_num_threads());
                    let mut gx = need_gx.then(|| Vec::with_capacity(n * img_stride));
                    let gw = if let Some(gx_buf) = gx.as_mut() {
                        let gw_reduced = gx_buf.spare_capacity_mut()[..n * img_stride]
                            .par_chunks_mut(img_stride)
                            .enumerate()
                            .with_min_len(min_len)
                            .fold(
                                || {
                                    (
                                        vec![0.0f32; if need_gw { o * ckk } else { 0 }],
                                        vec![0.0f32; if need_gw { ckk * l } else { 0 }],
                                        vec![0.0f32; ckk * l],
                                        vec![0.0f32; if need_gw { o * l } else { 0 }],
                                    )
                                },
                                |(mut gw_acc, mut cols, mut dcols, mut gbt), (b, piece)| {
                                    // 0 채우기는 조각을 맡은 스레드가 직접 함 (`fill_uninit` 참조)
                                    let gx_b = fill_uninit(piece, 0.0);
                                    let gb = &g[b * out_stride..(b + 1) * out_stride];
                                    if need_gw {
                                        let img = &xd[b * img_stride..(b + 1) * img_stride];
                                        kernels::im2col_into(img, c, h, w, k, stride, padding, oh, ow, &mut cols);
                                        shape::transpose2d_into(gb, o, l, &mut gbt);
                                        cpu_matmul_add_into(&cols, &gbt, &mut gw_acc, ckk, l, o);
                                    }
                                    cpu_matmul_into(&wt_t, gb, &mut dcols, ckk, o, l);
                                    kernels::col2im(&dcols, c, h, w, k, stride, padding, gx_b);
                                    (gw_acc, cols, dcols, gbt)
                                },
                            )
                            .map(|(gw_acc, _, _, _)| gw_acc)
                            .reduce(
                                || vec![0.0f32; if need_gw { o * ckk } else { 0 }],
                                |mut a, b| {
                                    for (av, bv) in a.iter_mut().zip(b) {
                                        *av += bv;
                                    }
                                    a
                                },
                            );
                        // SAFETY: 위에서 모든 조각이 초기화됨
                        unsafe { gx_buf.set_len(n * img_stride) };
                        need_gw.then_some(gw_reduced)
                    } else if need_gw {
                        let gw_reduced = (0..n)
                            .into_par_iter()
                            .with_min_len(min_len)
                            .fold(
                                || (vec![0.0f32; o * ckk], vec![0.0f32; ckk * l], vec![0.0f32; o * l]),
                                |(mut gw_acc, mut cols, mut gbt), b| {
                                    let gb = &g[b * out_stride..(b + 1) * out_stride];
                                    let img = &xd[b * img_stride..(b + 1) * img_stride];
                                    kernels::im2col_into(img, c, h, w, k, stride, padding, oh, ow, &mut cols);
                                    shape::transpose2d_into(gb, o, l, &mut gbt);
                                    cpu_matmul_add_into(&cols, &gbt, &mut gw_acc, ckk, l, o);
                                    (gw_acc, cols, gbt)
                                },
                            )
                            .map(|(gw_acc, _, _)| gw_acc)
                            .reduce(
                                || vec![0.0f32; o * ckk],
                                |mut a, b| {
                                    for (av, bv) in a.iter_mut().zip(b) {
                                        *av += bv;
                                    }
                                    a
                                },
                            );
                        Some(gw_reduced)
                    } else {
                        None
                    };
                    // 누적값은 전치된 `[ckk, o]` 배치이므로 `[o, ckk]`로 되돌림
                    vec![gx, gw.map(|t| shape::transpose2d(&t, ckk, o)), gbias]
                } else {
                    let mut gw = vec![0.0f32; o * ckk];
                    let mut gx = need_gx.then(|| vec![0.0f32; n * img_stride]);
                    let mut cols = vec![0.0f32; ckk * l];
                    let mut gbt = vec![0.0f32; o * l];
                    for b in 0..n {
                        let gb = &g[b * out_stride..(b + 1) * out_stride];
                        if need_gw {
                            kernels::im2col_into(&xd[b * img_stride..(b + 1) * img_stride], c, h, w, k, stride, padding, oh, ow, &mut cols);
                            shape::transpose2d_into(gb, o, l, &mut gbt);
                            cpu_matmul_add_into(&cols, &gbt, &mut gw, ckk, l, o);
                        }
                        if let Some(gx) = gx.as_mut() {
                            let dcols = cpu_matmul_serial(&wt_t, gb, ckk, o, l);
                            kernels::col2im(&dcols, c, h, w, k, stride, padding, &mut gx[b * img_stride..(b + 1) * img_stride]);
                        }
                    }
                    vec![gx, need_gw.then(|| shape::transpose2d(&gw, ckk, o)), gbias]
                }
            }),
        )
    }

    /// `[N, C, H, W]` 입력과 `[C, O, k, k]` 가중치에 대한 2차원 전치 합성곱 (Transposed Convolution).
    /// 정사각형 커널, 팽창 계수(dilation) 1 및 단일 그룹을 지원합니다.
    pub fn conv_transpose2d(&self, weight: &Tensor, stride: usize, padding: usize, output_padding: usize) -> Tensor {
        self.conv_transpose2d_bias(weight, None, stride, padding, output_padding)
    }

    /// [`Tensor::conv_transpose2d`]에 채널별 편향 `[O]` 덧셈을 합친 연산 (`ConvTranspose2d` 레이어용; [`Tensor::conv2d_bias`]와 같은 이유).
    pub(crate) fn conv_transpose2d_bias(&self, weight: &Tensor, bias: Option<&Tensor>, stride: usize, padding: usize, output_padding: usize) -> Tensor {
        assert_same_device(self, weight, "conv_transpose2d");
        assert_eq!(self.ndim(), 4, "conv_transpose2d input must be [N,C,H,W]");
        assert_eq!(weight.ndim(), 4, "conv_transpose2d weight must be [C,O,k,k]");
        let (n, c, h, w) = (self.shape()[0], self.shape()[1], self.shape()[2], self.shape()[3]);
        let (wc, o, k, k2) = (weight.shape()[0], weight.shape()[1], weight.shape()[2], weight.shape()[3]);
        assert!(c > 0 && o > 0 && h > 0 && w > 0 && k > 0 && c == wc && k == k2, "conv_transpose2d: incompatible input/weight shapes");
        assert!(stride > 0 && output_padding < stride, "conv_transpose2d requires stride > 0 and output_padding < stride");
        let output_size = |s: usize| {
            (s - 1).checked_mul(stride)
                .and_then(|v| v.checked_add(k))
                .and_then(|v| v.checked_add(output_padding))
                .and_then(|v| padding.checked_mul(2).and_then(|p| v.checked_sub(p)))
                .filter(|&v| v > 0)
                .expect("conv_transpose2d: invalid or overflowing output size")
        };
        let (oh, ow) = (output_size(h), output_size(w));
        let (l, okk) = (h * w, o * k * k);
        if let Some(b) = bias {
            assert_same_device(self, b, "conv_transpose2d");
            assert_eq!(b.shape(), [o], "conv_transpose2d: bias must be [O]");
        }
        let be = self.backend();
        // 배치가 2 이상이고 연산량이 충분하면 이미지 단위로 병렬 처리 (`conv2d`와 같은 기준).
        // 그때는 이미지마다 단일 스레드 커널을 쓰고, 아니면 백엔드 행렬 곱(큰 이미지 한 장의 내부 병렬·GPU)을 씁니다.
        let parallel = n >= 2 && n * c * okk * l >= 16384;
        let mm = move |a: &[f32], b: &[f32], m: usize, kk: usize, nn: usize| {
            if parallel {
                cpu_matmul_serial(a, b, m, kk, nn)
            } else {
                be.matmul(a, b, m, kk, nn)
            }
        };
        let out = {
            let bd = bias.map(|b| b.data());
            let bd = bd.as_ref().map(|d| &d[..]);
            with_pair(self, weight, |x, wt| {
                let wt_t = shape::transpose2d(wt, c, okk);
                let mut out = vec![0.0; n * o * oh * ow];
                for_each_batch(&mut out, o * oh * ow, parallel, || (), |_, b, out_b| {
                    let cols = mm(&wt_t, &x[b * c * l..(b + 1) * c * l], okk, c, l);
                    kernels::col2im(&cols, o, oh, ow, k, stride, padding, out_b);
                    kernels::add_channel_bias(out_b, bd, oh * ow);
                });
                out
            })
        };
        let (x, wt) = (self.clone(), weight.clone());
        let need_gbias = bias.is_some_and(|b| b.requires_grad());
        let inputs = [self, weight].into_iter().chain(bias).cloned().collect();
        Tensor::from_op(out, vec![n, o, oh, ow], self.device(), inputs, "ConvTranspose2dBackward", Box::new(move |g| {
            let (need_gx, need_gw) = (x.requires_grad(), wt.requires_grad());
            let (xd, wd) = (x.data(), wt.data());
            let (xd, wd): (&[f32], &[f32]) = (&xd, &wd);
            // 이미지 한 장의 (입력 기울기, 가중치 기울기)
            let per_image = |b: usize| {
                let cols = kernels::im2col(&g[b * o * oh * ow..(b + 1) * o * oh * ow], o, oh, ow, k, stride, padding);
                let gx_b = need_gx.then(|| mm(wd, &cols, c, okk, l));
                let gw_b = need_gw.then(|| mm(&xd[b * c * l..(b + 1) * c * l], &shape::transpose2d(&cols, okk, l), c, l, okk));
                (gx_b, gw_b)
            };
            let parts: Vec<_> = if parallel { (0..n).into_par_iter().map(per_image).collect() } else { (0..n).map(per_image).collect() };
            // 이미지 순서대로 이어 붙이고 더하므로 결과는 순차 실행과 같음
            let mut gx = need_gx.then(|| Vec::with_capacity(n * c * l));
            let mut gw = need_gw.then(|| vec![0.0; c * okk]);
            for (gx_b, gw_b) in parts {
                if let (Some(gx), Some(part)) = (gx.as_mut(), gx_b) {
                    gx.extend(part);
                }
                if let (Some(gw), Some(part)) = (gw.as_mut(), gw_b) {
                    gw.iter_mut().zip(part).for_each(|(a, v)| *a += v);
                }
            }
            // 편향 기울기: 채널별 합
            let gbias = need_gbias.then(|| block_reduce(g, None, o, oh * ow));
            vec![gx, gw, gbias]
        }))
    }

    /// `[N, C, H, W]` 입력에 대해 고정된 `(height, width)` 크기로 2D 적응형 평균 풀링을 수행합니다.
    /// 나누어떨어지지 않는 입력 크기는 바닥(floor)/올림(ceil)을 적용한 오버랩 영역을 사용합니다.
    pub fn adaptive_avg_pool2d(&self, output_size: (usize, usize)) -> Tensor {
        assert_eq!(self.ndim(), 4, "adaptive_avg_pool2d input must be [N,C,H,W]");
        let (n, c, h, w) = (self.shape()[0], self.shape()[1], self.shape()[2], self.shape()[3]);
        let (oh, ow) = output_size;
        assert!(h > 0 && w > 0 && oh > 0 && ow > 0, "adaptive_avg_pool2d spatial sizes must be positive");
        let regions: Vec<_> = (0..oh).flat_map(|y| (0..ow).map(move |x| {
            (y * h / oh, ((y + 1) * h).div_ceil(oh), x * w / ow, ((x + 1) * w).div_ceil(ow))
        })).collect();
        let mut out = Vec::with_capacity(n * c * oh * ow);
        let d = self.data();
        for plane in 0..n * c {
            for &(y0, y1, x0, x1) in &regions {
                let mut sum = 0.0;
                for y in y0..y1 {
                    for x in x0..x1 {
                        sum += d[(plane * h + y) * w + x];
                    }
                }
                out.push(sum / ((y1 - y0) * (x1 - x0)) as f32);
            }
        }
        let numel = self.numel();
        Tensor::from_op(out, vec![n, c, oh, ow], self.device(), vec![self.clone()], "AdaptiveAvgPool2dBackward", Box::new(move |g| {
            let mut gx = vec![0.0; numel];
            for plane in 0..n * c {
                for (i, &(y0, y1, x0, x1)) in regions.iter().enumerate() {
                    let value = g[plane * oh * ow + i] / ((y1 - y0) * (x1 - x0)) as f32;
                    for y in y0..y1 {
                        for x in x0..x1 {
                            gx[(plane * h + y) * w + x] += value;
                        }
                    }
                }
            }
            vec![Some(gx)]
        }))
    }

    /// `[N, C, H, W]` 입력에 대한 2차원 최대 풀링 (Max Pooling).
    pub fn max_pool2d(&self, kernel: usize, stride: usize) -> Tensor {
        assert_eq!(self.ndim(), 4, "max_pool2d input must be [N,C,H,W]");
        let (n, c, h, w) = (self.shape()[0], self.shape()[1], self.shape()[2], self.shape()[3]);
        let (out, arg) = kernels::max_pool2d(&self.data(), n, c, h, w, kernel, stride);
        let oh = kernels::out_size(h, kernel, stride, 0);
        let ow = kernels::out_size(w, kernel, stride, 0);
        let numel = self.numel();
        Tensor::from_op(
            out,
            vec![n, c, oh, ow],
            self.device(),
            vec![self.clone()],
            "MaxPool2dBackward",
            Box::new(move |g| {
                let (plane, l) = (h * w, oh * ow);
                // 최댓값 위치는 항상 자기 평면 안이므로, 평면 묶음마다 0으로 채운 뒤 그 안에서만 흩뿌립니다
                // SAFETY: `fill_uninit`이 조각의 모든 원소를 씀
                let gx = unsafe {
                    build_with(numel, plane, |start, piece| {
                        let gx = fill_uninit(piece, 0.0);
                        let outputs = start / plane * l..(start + gx.len()) / plane * l;
                        for (gv, &i) in g[outputs.clone()].iter().zip(&arg[outputs]) {
                            gx[i - start] += gv;
                        }
                    })
                };
                vec![Some(gx)]
            }),
        )
    }
}

/// `out`을 `item` 크기 조각으로 나눠 `f(상태, 조각 번호, 조각)`을 실행합니다 (`parallel`이면 Rayon으로).
/// `init`은 스레드별 임시 상태(전치 버퍼 등)를 만듭니다.
fn for_each_batch<S>(
    out: &mut [f32],
    item: usize,
    parallel: bool,
    init: impl Fn() -> S + Sync + Send,
    f: impl Fn(&mut S, usize, &mut [f32]) + Sync + Send,
) {
    if parallel {
        out.par_chunks_mut(item.max(1)).enumerate().for_each_init(init, |state, (i, chunk)| f(state, i, chunk));
    } else {
        let mut state = init();
        for (i, chunk) in out.chunks_mut(item.max(1)).enumerate() {
            f(&mut state, i, chunk);
        }
    }
}

/// 최댓값을 감산하여 오버플로를 방지하는 수치적으로 안정적인 소프트맥스 원시 계산 함수
pub(crate) fn softmax_raw(x: &[f32], outer: usize, size: usize, inner: usize) -> Vec<f32> {
    if inner == 1 && size > 0 {
        // 마지막 차원 소프트맥스(어텐션, 분류기): 행 단위로 독립이라 큰 입력은 병렬 처리
        let row = |(yr, xr): (&mut [f32], &[f32])| {
            // 최댓값도 8개 누적기로 나눠 구함: 하나로 이어 가면 벡터화되지 않아 행 길이만큼 순차 비교가 됨
            let mut lanes = [f32::NEG_INFINITY; 8];
            let (chunks, rest) = xr.as_chunks::<8>();
            for chunk in chunks {
                for (m, &v) in lanes.iter_mut().zip(chunk) {
                    *m = if v > *m { v } else { *m };
                }
            }
            let mx = lanes.iter().chain(rest).copied().fold(f32::NEG_INFINITY, f32::max);
            // 지수 계산과 합산을 나눠야 둘 다 벡터화됨 (한 루프에서 순차 합산하면 스칼라로 남음)
            for (yv, &xv) in yr.iter_mut().zip(xr) {
                *yv = exp_fast(xv - mx);
            }
            let s = lane_sum(yr, |v| v);
            yr.iter_mut().for_each(|v| *v /= s);
        };
        // SAFETY: `fill_uninit`이 조각의 모든 원소를 씀
        return unsafe {
            build_with(x.len(), size, |start, piece| {
                let xs = &x[start..start + piece.len()];
                fill_uninit(piece, 0.0).chunks_mut(size).zip(xs.chunks(size)).for_each(row);
            })
        };
    }
    let mut y = vec![0.0; x.len()];
    for o in 0..outer {
        for i in 0..inner {
            let idx = |j: usize| (o * size + j) * inner + i;
            let mx = (0..size).map(|j| x[idx(j)]).fold(f32::NEG_INFINITY, f32::max);
            let mut s = 0.0;
            for j in 0..size {
                let e = exp_fast(x[idx(j)] - mx);
                y[idx(j)] = e;
                s += e;
            }
            for j in 0..size {
                y[idx(j)] /= s;
            }
        }
    }
    y
}

// ----------------------------------------------------------------------
// 연산자 오버로딩: &a + &b, a * 2.0, -a 등
// ----------------------------------------------------------------------

macro_rules! impl_binop {
    ($trait:ident, $method:ident, $func:ident, $scalar:expr) => {
        impl $trait<&Tensor> for &Tensor {
            type Output = Tensor;
            fn $method(self, rhs: &Tensor) -> Tensor {
                Tensor::$func(self, rhs)
            }
        }
        impl $trait<Tensor> for Tensor {
            type Output = Tensor;
            fn $method(self, rhs: Tensor) -> Tensor {
                Tensor::$func(&self, &rhs)
            }
        }
        impl $trait<&Tensor> for Tensor {
            type Output = Tensor;
            fn $method(self, rhs: &Tensor) -> Tensor {
                Tensor::$func(&self, rhs)
            }
        }
        impl $trait<Tensor> for &Tensor {
            type Output = Tensor;
            fn $method(self, rhs: Tensor) -> Tensor {
                Tensor::$func(self, &rhs)
            }
        }
        impl $trait<f32> for &Tensor {
            type Output = Tensor;
            fn $method(self, rhs: f32) -> Tensor {
                let f: fn(&Tensor, f32) -> Tensor = $scalar;
                f(self, rhs)
            }
        }
        impl $trait<f32> for Tensor {
            type Output = Tensor;
            fn $method(self, rhs: f32) -> Tensor {
                let f: fn(&Tensor, f32) -> Tensor = $scalar;
                f(&self, rhs)
            }
        }
    };
}

impl_binop!(Add, add, add, |t, s| t.add_scalar(s));
impl_binop!(Sub, sub, sub, |t, s| t.add_scalar(-s));
impl_binop!(Mul, mul, mul, |t, s| t.mul_scalar(s));
impl_binop!(Div, div, div, |t, s| t.mul_scalar(1.0 / s));

impl Neg for &Tensor {
    type Output = Tensor;
    fn neg(self) -> Tensor {
        Tensor::neg(self)
    }
}

impl Neg for Tensor {
    type Output = Tensor;
    fn neg(self) -> Tensor {
        Tensor::neg(&self)
    }
}
