//! 멀티스레드 CPU 연산 백엔드 (Rayon 작업 훔치기(work-stealing) 스레드 풀 + AVX2/FMA SIMD 마이크로커널).

use super::backend::{Backend, BinaryOp, UnaryOp};
use rayon::prelude::*;
use std::mem::MaybeUninit;

/// 병렬 오버헤드를 피하기 위해 이 개수 미만의 요소는 호출 스레드에서 동기 실행합니다.
const PAR_THRESHOLD: usize = 32 * 1024;
/// 행렬 곱셈 시 Rayon 멀티스레드 태스크를 생성하기 위한 최소 `m * k * n` 연산량 기준
/// (측정: 26만 이하에서는 단일 스레드가 1.5배 이상 빠르고, 100만부터는 멀티스레드가 같거나 더 빠름)
pub(crate) const MATMUL_PAR_THRESHOLD: usize = 512 * 1024;
/// 커널이 `B`의 16열 띠를 연속 버퍼로 모으는 최소 행 수 (행이 적으면 복사 비용이 이득보다 큼)
const PACK_MIN_ROWS: usize = 32;
/// 띠를 모으는 최소 열 수: `B`를 읽는 보폭(`n * 4`바이트)이 한 페이지(4KB) 이상일 때만 이득이 큼
/// (측정: n=2048에서 1.4~1.7배, n=512에서는 32행 기준 10% 손해)
const PACK_MIN_COLS: usize = 1024;

/// Rayon 및 AVX2 SIMD 기반 CPU 연산 백엔드
#[derive(Default)]
pub struct CpuBackend;

impl Backend for CpuBackend {
    fn name(&self) -> String {
        format!("cpu (rayon x{})", rayon::current_num_threads())
    }

    fn matmul(&self, a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
        cpu_matmul(a, b, m, k, n)
    }

    fn binary(&self, op: BinaryOp, a: &[f32], b: &[f32]) -> Vec<f32> {
        // 연산자를 루프 밖에서 고름: 루프 안에서 원소마다 match하면 벡터화되지 않음
        match op {
            BinaryOp::Add => map2(a, b, |x, y| BinaryOp::Add.apply(x, y)),
            BinaryOp::Sub => map2(a, b, |x, y| BinaryOp::Sub.apply(x, y)),
            BinaryOp::Mul => map2(a, b, |x, y| BinaryOp::Mul.apply(x, y)),
            BinaryOp::Div => map2(a, b, |x, y| BinaryOp::Div.apply(x, y)),
        }
    }

    fn unary(&self, op: UnaryOp, a: &[f32]) -> Vec<f32> {
        match op {
            UnaryOp::Neg => map1(a, |x| UnaryOp::Neg.apply(x)),
            UnaryOp::Exp => map1(a, |x| UnaryOp::Exp.apply(x)),
            UnaryOp::Log => map1(a, |x| UnaryOp::Log.apply(x)),
            UnaryOp::Relu => map1(a, |x| UnaryOp::Relu.apply(x)),
            UnaryOp::Sigmoid => map1(a, |x| UnaryOp::Sigmoid.apply(x)),
            UnaryOp::Tanh => map1(a, |x| UnaryOp::Tanh.apply(x)),
            UnaryOp::Sqrt => map1(a, |x| UnaryOp::Sqrt.apply(x)),
            UnaryOp::Gelu => map1(a, |x| UnaryOp::Gelu.apply(x)),
            UnaryOp::Abs => map1(a, |x| UnaryOp::Abs.apply(x)),
        }
    }
}

/// `n`개 원소의 새 버퍼를 만들어 `fill(시작 위치, 조각)`으로 채웁니다.
///
/// 0으로 미리 채우지 않아 메모리를 한 번만 지나고, 큰 버퍼는 `unit`의 배수 크기(약 16K 원소) 조각으로
/// 나눠 병렬로 채웁니다 (조각의 시작 위치는 항상 `unit`의 배수).
///
/// # Safety
/// `fill`은 받은 조각의 모든 원소를 써야 합니다.
pub(crate) unsafe fn build_with(n: usize, unit: usize, fill: impl Fn(usize, &mut [MaybeUninit<f32>]) + Sync) -> Vec<f32> {
    let mut out = Vec::with_capacity(n);
    let spare = &mut out.spare_capacity_mut()[..n];
    if n >= PAR_THRESHOLD {
        let chunk = unit.max(1) * (16 * 1024usize).div_ceil(unit.max(1));
        spare.par_chunks_mut(chunk).enumerate().for_each(|(i, piece)| fill(i * chunk, piece));
    } else {
        fill(0, spare);
    }
    out.set_len(n);
    out
}

/// 초기화되지 않은 조각을 `value`로 채워 일반 슬라이스로 돌려줍니다.
///
/// 큰 버퍼를 병렬로 쓸 때는 조각을 맡은 스레드가 직접 부르세요. 한 스레드가 전체를 미리 0으로 채우면
/// 그 메모리가 그 코어의 캐시에 남아, 다른 코어가 쓸 때마다 캐시 줄을 넘겨받아야 합니다
/// (측정: 풀링 역전파가 3.4배 느림).
pub(crate) fn fill_uninit<T: Copy>(piece: &mut [MaybeUninit<T>], value: T) -> &mut [T] {
    piece.fill(MaybeUninit::new(value));
    // SAFETY: 방금 모든 원소를 초기화함
    unsafe { &mut *(piece as *mut [MaybeUninit<T>] as *mut [T]) }
}

/// `out[i] = f(a[i], b[i])`. [`map1`]처럼 AVX2가 있으면 같은 루프를 AVX2로 컴파일한 쪽을 씁니다.
pub(crate) fn map2(a: &[f32], b: &[f32], f: impl Fn(f32, f32) -> f32 + Sync) -> Vec<f32> {
    assert_eq!(a.len(), b.len(), "binary: operand size mismatch");
    // SAFETY: 세 조각의 길이가 같아 `map2_loop`가 출력 조각의 모든 원소를 씀
    unsafe {
        build_with(a.len(), 1, |start, out| {
            let end = start + out.len();
            let (x, y) = (&a[start..end], &b[start..end]);
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                return map2_loop_avx2(x, y, out, &f);
            }
            map2_loop(x, y, out, &f)
        })
    }
}

#[inline(always)]
fn map2_loop(x: &[f32], y: &[f32], out: &mut [MaybeUninit<f32>], f: &impl Fn(f32, f32) -> f32) {
    for ((o, &a), &b) in out.iter_mut().zip(x).zip(y) {
        o.write(f(a, b));
    }
}

/// [`map2_loop`]를 AVX2 명령어로 컴파일한 것 (곱셈-덧셈을 FMA로 합치지 않으므로 결과 값은 같음)
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn map2_loop_avx2(x: &[f32], y: &[f32], out: &mut [MaybeUninit<f32>], f: &impl Fn(f32, f32) -> f32) {
    map2_loop(x, y, out, f)
}

/// `out[i] = f(a[i])`. AVX2가 있으면 같은 루프를 AVX2로 컴파일한 쪽을 씁니다 (exp 계열이 8개씩 벡터화됨).
fn map1(a: &[f32], f: impl Fn(f32) -> f32 + Sync) -> Vec<f32> {
    // SAFETY: 두 조각의 길이가 같아 `map_loop`가 출력 조각의 모든 원소를 씀
    unsafe {
        build_with(a.len(), 1, |start, out| {
            let x = &a[start..start + out.len()];
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                return map_loop_avx2(x, out, &f);
            }
            map_loop(x, out, &f)
        })
    }
}

#[inline(always)]
fn map_loop(x: &[f32], out: &mut [MaybeUninit<f32>], f: &impl Fn(f32) -> f32) {
    for (o, &v) in out.iter_mut().zip(x) {
        o.write(f(v));
    }
}

/// [`map_loop`]를 AVX2 명령어로 컴파일한 것 (곱셈-덧셈을 FMA로 합치지 않으므로 결과 값은 같음)
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn map_loop_avx2(x: &[f32], out: &mut [MaybeUninit<f32>], f: &impl Fn(f32) -> f32) {
    map_loop(x, out, f)
}

/// 캐시 블록화 및 AVX2+FMA 레지스터 블록화가 적용된 CPU 행렬 곱셈 (`C[m,n] = A[m,k] @ B[k,n]`).
pub fn cpu_matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    assert_eq!(a.len(), m * k, "matmul: lhs size mismatch");
    assert_eq!(b.len(), k * n, "matmul: rhs size mismatch");
    if m == 0 || n == 0 || k == 0 {
        return vec![0.0f32; m * n];
    }
    if m * k * n >= MATMUL_PAR_THRESHOLD && m >= 8 {
        let big_panel = k.min(256) * n >= 256 * 1024;
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if big_panel && m >= PACK_MIN_ROWS && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: avx2 및 fma 지원 여부를 방금 확인함
            return unsafe { matmul_blocks(a, b, m, k, n) };
        }
        // 4행 레지스터 블록 단위로 나눕니다. AVX2가 없는 CPU에서 커널이 한 번에 훑는 `B` 패널(최대 256행)이
        // L2 캐시(1MB)를 넘으면 조각을 스레드당 4개꼴로 키워, 커널이 모아 둔 `B` 띠를 여러 행이 재사용하게
        // 합니다. 패널이 작을 때는 잘게 나눠야 코어 간 분배가 고릅니다.
        let threads = rayon::current_num_threads();
        let rows_per_chunk = if big_panel { m.div_ceil(threads * 4).max(PACK_MIN_ROWS).min(m.div_ceil(threads)).next_multiple_of(4) } else { 4 };
        let chunk_elems = rows_per_chunk * n;
        // 0 채우기는 조각을 맡은 스레드가 직접 함 (`fill_uninit` 참조)
        let mut c = Vec::with_capacity(m * n);
        c.spare_capacity_mut()[..m * n].par_chunks_mut(chunk_elems).enumerate().for_each(|(chunk_idx, piece)| {
            let c_chunk = fill_uninit(piece, 0.0);
            let row_start = chunk_idx * rows_per_chunk;
            let num_rows = c_chunk.len() / n;
            let a_chunk = &a[row_start * k..(row_start + num_rows) * k];
            matmul_kernel(a_chunk, b, c_chunk, num_rows, k, n);
        });
        // SAFETY: 위에서 모든 조각이 초기화됨
        unsafe { c.set_len(m * n) };
        c
    } else {
        let mut c = vec![0.0f32; m * n];
        matmul_kernel(a, b, &mut c, m, k, n);
        c
    }
}

/// 스레드마다 겹치지 않는 구역에만 쓰는 출력 버퍼의 포인터
pub(crate) struct DisjointOut(pub(crate) *mut f32);
// SAFETY: 쓰는 쪽이 작업마다 서로 다른 구역만 건드림
unsafe impl Sync for DisjointOut {}

/// 큰 `B` 패널용 병렬 행렬 곱: `C`를 `MC`행 x `NC`열 구역으로 나눠 구역 하나를 작업 하나로 삼습니다.
///
/// 행으로만 나누면 조각을 키울수록 `B` 띠를 덜 모으지만 코어 간 분배가 거칠어집니다. 열로도 나누면
/// 띠는 128행이 재사용하면서 작업은 잘게 유지됩니다 (측정: 행 조각 방식보다 2048²에서 5~8%,
/// 64x2048x2048처럼 행이 적은 모양에서 30~45% 빠름).
///
/// # Safety
/// AVX2와 FMA를 지원하는 CPU에서만 호출해야 합니다.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn matmul_blocks(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    // 구역의 `A` p 블록(128KB)과 `C`(32KB)가 L2 캐시에 머무는 크기
    // (측정: 2048²에서 256행·128열까지는 같고, 512행 이상이나 32열 이하는 느림)
    const MC: usize = 128;
    const NC: usize = 64;
    let m4 = m - m % 4;
    let col_blocks = n.div_ceil(NC);
    let mut c = Vec::with_capacity(m * n);
    let out = DisjointOut(c.as_mut_ptr());
    (0..m4.div_ceil(MC) * col_blocks).into_par_iter().for_each(|t| {
        let out: &DisjointOut = &out;
        let (i0, j0) = (t / col_blocks * MC, t % col_blocks * NC);
        let (rows, j1) = (MC.min(m4 - i0), (j0 + NC).min(n));
        // SAFETY: 호출자가 avx2/fma를 보장함. 구역 `[i0, i0 + rows) x [j0, j1)`은 작업마다 겹치지 않고
        // `c`의 용량 안이며, 맡은 스레드가 0으로 채운 뒤에만 읽음 (`fill_uninit` 참조)
        unsafe {
            let c_rows = out.0.add(i0 * n);
            for r in 0..rows {
                std::ptr::write_bytes(c_rows.add(r * n + j0), 0, j1 - j0);
            }
            for p0 in (0..k).step_by(AVX2_KC) {
                avx2_block(a.as_ptr().add(i0 * k), b.as_ptr(), c_rows, rows, k, n, p0, AVX2_KC.min(k - p0), j0..j1);
            }
        }
    });
    // 4행 블록에 들어가지 못한 남은 행
    let tail = &mut c.spare_capacity_mut()[m4 * n..m * n];
    matmul_kernel(&a[m4 * k..], b, fill_uninit(tail, 0.0), m - m4, k, n);
    c.set_len(m * n);
    c
}

/// `C[k, n] = A[m, k]^T @ G[m, n]` (선형 계층의 가중치 기울기).
///
/// 행이 많고 결과가 작을 때는 `A` 전체를 전치하지 않고, `m`을 스레드 수만큼의 구간으로 나눠
/// 구간별 결과를 더합니다 (각 스레드는 캐시에 들어가는 64행 조각만 다룸). 그 밖의 모양은
/// 전치 후 일반 행렬 곱으로 계산합니다.
pub fn cpu_matmul_tn(a: &[f32], g: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    assert_eq!(a.len(), m * k, "matmul: lhs size mismatch");
    assert_eq!(g.len(), m * n, "matmul: rhs size mismatch");
    const ROWS: usize = 64;
    // 구간별 누적 버퍼(k*n)가 입력보다 커지면 합치는 비용이 이득을 넘음
    if m < 8 * ROWS || n > m || k == 0 || n == 0 || m * k * n < MATMUL_PAR_THRESHOLD {
        if n * (m + k) < m * k {
            // 출력이 좁으면(분류기 마지막 층 등) 큰 `a` 대신 작은 `g`와 결과를 전치: `(g^T @ a)^T`
            let gt = crate::tensor::shape::transpose2d(g, m, n);
            return crate::tensor::shape::transpose2d(&cpu_matmul(&gt, a, n, m, k), n, k);
        }
        let mut at = vec![0.0f32; m * k];
        crate::tensor::shape::transpose2d_into(a, m, k, &mut at);
        return cpu_matmul(&at, g, k, m, n);
    }
    let group_rows = m.div_ceil(rayon::current_num_threads().min(m / ROWS)).next_multiple_of(ROWS);
    let parts: Vec<Vec<f32>> = a
        .par_chunks(group_rows * k)
        .zip(g.par_chunks(group_rows * n))
        .map(|(ag, gg)| {
            let mut acc = vec![0.0f32; k * n];
            let mut at = vec![0.0f32; ROWS * k];
            for (ac, gc) in ag.chunks(ROWS * k).zip(gg.chunks(ROWS * n)) {
                let rows = ac.len() / k;
                crate::tensor::shape::transpose2d_into(ac, rows, k, &mut at[..rows * k]);
                matmul_kernel(&at[..rows * k], gc, &mut acc, k, rows, n);
            }
            acc
        })
        .collect();
    let mut parts = parts.into_iter();
    let mut out = parts.next().unwrap_or_else(|| vec![0.0; k * n]);
    for part in parts {
        out.iter_mut().zip(&part).for_each(|(o, p)| *o += p);
    }
    out
}

/// 단일 스레드로 새 버퍼에 행렬 곱셈을 수행합니다 (바깥쪽 병렬 루프 내부에서 사용).
#[inline]
pub fn cpu_matmul_serial(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    if m > 0 && n > 0 && k > 0 {
        matmul_kernel(a, b, &mut c, m, k, n);
    }
    c
}

/// 사전에 할당된 `c` 슬라이스에 직접 행렬 곱 결과를 쓰는 단일 스레드 함수 (먼저 0으로 채움).
#[inline]
pub fn cpu_matmul_into(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    c.fill(0.0);
    if m > 0 && n > 0 && k > 0 {
        matmul_kernel(a, b, c, m, k, n);
    }
}

/// `c`를 지우지 않고 행렬 곱 결과를 더하는 단일 스레드 함수 (`C[m, n] += A[m, k] @ B[k, n]`).
#[inline]
pub fn cpu_matmul_add_into(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    if m > 0 && n > 0 && k > 0 {
        matmul_kernel(a, b, c, m, k, n);
    }
}

/// `B`가 `[n, k]` 형태로 저장되어 있을 때 전치하지 않고 직접 누적하는 단일 스레드 행렬 곱 (`C[m, n] += A[m, k] @ B[n, k]^T`).
#[inline]
pub fn cpu_matmul_nt_add_into(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    // SIMD 경로는 포인터로 직접 접근하므로 길이를 여기서 강제
    assert_eq!(a.len(), m * k, "matmul: lhs size mismatch");
    assert_eq!(b.len(), n * k, "matmul: rhs size mismatch");
    assert_eq!(c.len(), m * n, "matmul: output size mismatch");
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                matmul_nt_avx2(a, b, c, m, n, k);
            }
            return;
        }
    }
    // 스칼라 폴백 경로
    for i in 0..m {
        let arow = &a[i * k..(i + 1) * k];
        let crow = &mut c[i * n..(i + 1) * n];
        for j in 0..n {
            let brow = &b[j * k..(j + 1) * k];
            let mut sum = 0.0f32;
            for p in 0..k {
                sum += arow[p] * brow[p];
            }
            crow[j] += sum;
        }
    }
}

/// AVX2 + FMA 명령어를 사용한 `matmul_nt` SIMD 마이크로커널
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn matmul_nt_avx2(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let c_ptr = c.as_mut_ptr();

    for i in 0..m {
        let ai = a_ptr.add(i * k);
        for j in 0..n {
            let bj = b_ptr.add(j * k);
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut p = 0;
            while p + 16 <= k {
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ai.add(p)), _mm256_loadu_ps(bj.add(p)), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(ai.add(p + 8)), _mm256_loadu_ps(bj.add(p + 8)), acc1);
                p += 16;
            }
            if p + 8 <= k {
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ai.add(p)), _mm256_loadu_ps(bj.add(p)), acc0);
                p += 8;
            }
            let sum256 = _mm256_add_ps(acc0, acc1);
            let hi128 = _mm256_extractf128_ps(sum256, 1);
            let lo128 = _mm256_castps256_ps128(sum256);
            let sum128 = _mm_add_ps(lo128, hi128);
            let shuf = _mm_movehdup_ps(sum128);
            let sums = _mm_add_ps(sum128, shuf);
            let shuf2 = _mm_movehl_ps(sums, sums);
            let mut total = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
            while p < k {
                total += *ai.add(p) * *bj.add(p);
                p += 1;
            }
            *c_ptr.add(i * n + j) += total;
        }
    }
}

/// 런타임 하드웨어 기능을 확인하여 최적화된 행렬 곱 커널을 호출합니다.
#[inline]
fn matmul_kernel(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    // SIMD 경로는 포인터로 직접 접근하므로 길이를 여기서 강제
    assert_eq!(a.len(), m * k, "matmul: lhs size mismatch");
    assert_eq!(b.len(), k * n, "matmul: rhs size mismatch");
    assert_eq!(c.len(), m * n, "matmul: output size mismatch");
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: avx2 및 fma 지원 여부를 런타임에 확인 완료
            unsafe {
                matmul_avx2(a, b, c, m, k, n);
            }
            return;
        }
    }
    matmul_scalar(a, b, c, m, k, n);
}

/// AVX2가 없는 CPU용 행렬 곱셈 폴백 (컴파일러 자동 벡터화에 맡긴 4x8 누적 블록).
///
/// AVX2 커널과 같은 `p 블록 → 8열 띠 → 행` 순서로 돌고, 8열에 못 미치는 마지막 띠는 0으로 채워
/// 넓힙니다. 4행에 못 미치는 남은 행은 [`matmul_rows`]가 처리합니다.
fn matmul_scalar(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    const KC: usize = 256;
    /// 띠 너비: SSE2 레지스터 16개에 누적값 8개(4행 x 2)와 `B`, `A` 값이 함께 들어가는 크기 (측정: 12, 16은 더 느림)
    const W: usize = 8;
    let m4 = m - m % 4;
    if m4 < m {
        matmul_rows(&a[m4 * k..], b, &mut c[m4 * n..], k, n, |x, y, acc| acc + x * y);
    }
    if m4 == 0 {
        return;
    }
    // `n`이 1024의 배수면 띠를 읽는 보폭(`n * 4`바이트)이 4KB의 배수라 캐시의 같은 자리에 몰립니다.
    // 행이 적어 띠를 모을 수 없을 때는 `B`를 행 순서대로 읽는 쪽이 빠릅니다 (측정: 띠 방식이 15~60% 느림).
    if n.is_multiple_of(1024) && m < PACK_MIN_ROWS {
        return matmul_scalar_streamed(a, b, c, m4, k, n);
    }
    let mut strip = [[0.0f32; W]; KC];

    let mut p0 = 0;
    while p0 < k {
        let kc = (k - p0).min(KC);
        let mut j = 0;
        while j < n {
            let width = (n - j).min(W);
            let packed = width < W || (m >= PACK_MIN_ROWS && n >= PACK_MIN_COLS);
            if packed {
                for (p, row) in strip[..kc].iter_mut().enumerate() {
                    *row = [0.0; W];
                    row[..width].copy_from_slice(&b[(p0 + p) * n + j..][..width]);
                }
            }
            // 이번 띠의 p번째 행은 `bs[p * stride..][..W]`
            let (bs, stride): (&[f32], usize) = if packed { (strip.as_flattened(), W) } else { (&b[p0 * n + j..], n) };

            let mut i = 0;
            while i < m4 {
                let mut acc = [[0.0f32; W]; 4];
                for (r, row) in acc.iter_mut().enumerate() {
                    if width == W {
                        *row = c[(i + r) * n + j..][..W].try_into().unwrap();
                    } else {
                        let mut wide = [0.0f32; W];
                        wide[..width].copy_from_slice(&c[(i + r) * n + j..][..width]);
                        *row = wide;
                    }
                }
                let a0 = &a[i * k + p0..][..kc];
                let a1 = &a[(i + 1) * k + p0..][..kc];
                let a2 = &a[(i + 2) * k + p0..][..kc];
                let a3 = &a[(i + 3) * k + p0..][..kc];
                for p in 0..kc {
                    let bv: &[f32; W] = bs[p * stride..][..W].try_into().unwrap();
                    let av = [a0[p], a1[p], a2[p], a3[p]];
                    for r in 0..4 {
                        for col in 0..W {
                            acc[r][col] += av[r] * bv[col];
                        }
                    }
                }
                for (r, row) in acc.iter().enumerate() {
                    if width == W {
                        c[(i + r) * n + j..][..W].copy_from_slice(row);
                    } else {
                        let wide = *row;
                        c[(i + r) * n + j..][..width].copy_from_slice(&wide[..width]);
                    }
                }
                i += 4;
            }
            j += W;
        }
        p0 += kc;
    }
}

/// `B`를 행 순서대로 읽으며 `C`의 4개 행에 누적하는 폴백 경로 (`m`은 4의 배수).
fn matmul_scalar_streamed(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    const KC: usize = 128;
    let mut p0 = 0;
    while p0 < k {
        let p1 = (p0 + KC).min(k);
        for i in (0..m).step_by(4) {
            let (c0, rest) = c[i * n..(i + 4) * n].split_at_mut(n);
            let (c1, rest) = rest.split_at_mut(n);
            let (c2, c3) = rest.split_at_mut(n);
            for p in p0..p1 {
                let a0 = a[i * k + p];
                let a1 = a[(i + 1) * k + p];
                let a2 = a[(i + 2) * k + p];
                let a3 = a[(i + 3) * k + p];
                let brow = &b[p * n..(p + 1) * n];
                for j in 0..n {
                    let bv = brow[j];
                    c0[j] += a0 * bv;
                    c1[j] += a1 * bv;
                    c2[j] += a2 * bv;
                    c3[j] += a3 * bv;
                }
            }
        }
        p0 = p1;
    }
}

/// 4x16 YMM 레지스터 블록 및 캐시 블록화(`AVX2_KC = 256`)가 적용된 AVX2+FMA 커널
///
/// 루프 순서는 `p 블록 → 16열 띠 → 행`입니다. `B`의 `KC x 16` 띠(16KB)를 연속 버퍼로 모아 두고
/// 모든 행이 재사용하므로, 띠가 L1 캐시에 머뭅니다 (`n`이 2의 거듭제곱일 때 `B`를 보폭 `n`으로
/// 읽으면 같은 캐시 집합에 몰려 계속 밀려나던 문제를 없앰).
///
/// 16열에 못 미치는 마지막 띠는 0으로 채워 16열로 넓힌 뒤 같은 4x16 블록으로 계산하고,
/// 4행에 못 미치는 남은 행은 [`matmul_rows`]가 처리합니다.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn matmul_avx2(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    let m4 = m - m % 4;
    if m4 < m {
        matmul_rows(&a[m4 * k..], b, &mut c[m4 * n..], k, n, |x, y, acc| x.mul_add(y, acc));
    }
    if m4 == 0 {
        return;
    }
    for p0 in (0..k).step_by(AVX2_KC) {
        avx2_block(a.as_ptr(), b.as_ptr(), c.as_mut_ptr(), m4, k, n, p0, AVX2_KC.min(k - p0), 0..n);
    }
}

/// AVX2 커널이 한 번에 처리하는 `B`의 행 수 (p 블록)
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
const AVX2_KC: usize = 256;

/// 4x16 레지스터 블록 (누적 YMM 레지스터 8개): `C[4, 16] += A[4, kc] @ B[kc, 16]`.
/// `a`와 `c`의 행 간격은 `a_stride`, `c_stride`이고, `b`의 p번째 행은 `b + p * b_stride`입니다.
///
/// 6x16 블록은 큰 행렬 곱 단독으로는 2~7% 빠르지만, 합성곱 순전파(32x144x32 조각)가 4~12% 느려져 쓰지 않습니다.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn avx2_micro(a: *const f32, a_stride: usize, b: *const f32, b_stride: usize, c: *mut f32, c_stride: usize, kc: usize) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let mut acc = [[_mm256_setzero_ps(); 2]; 4];
    for (r, row) in acc.iter_mut().enumerate() {
        *row = [_mm256_loadu_ps(c.add(r * c_stride)), _mm256_loadu_ps(c.add(r * c_stride + 8))];
    }
    for p in 0..kc {
        let bp = b.add(p * b_stride);
        let (b0, b1) = (_mm256_loadu_ps(bp), _mm256_loadu_ps(bp.add(8)));
        for (r, row) in acc.iter_mut().enumerate() {
            let av = _mm256_set1_ps(*a.add(r * a_stride + p));
            row[0] = _mm256_fmadd_ps(av, b0, row[0]);
            row[1] = _mm256_fmadd_ps(av, b1, row[1]);
        }
    }
    for (r, row) in acc.iter().enumerate() {
        _mm256_storeu_ps(c.add(r * c_stride), row[0]);
        _mm256_storeu_ps(c.add(r * c_stride + 8), row[1]);
    }
}

/// p 블록 하나를 `C`의 `cols` 열에만 더합니다: `C[m4, cols] += A[.., p0..p0 + kc] @ B[p0..p0 + kc, cols]`
/// (`m4`는 4의 배수, `cols`의 시작은 16의 배수. 포인터는 각각 `[m4, k]`, `[k, n]`, `[m4, n]` 행렬의 시작).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn avx2_block(a_ptr: *const f32, b_ptr: *const f32, c_ptr: *mut f32, m4: usize, k: usize, n: usize, p0: usize, kc: usize, cols: std::ops::Range<usize>) {
    // 쓰기 전에 읽지 않으므로 초기화하지 않음 (작은 행렬에서 호출마다 16KB를 0으로 채우는 비용 제거)
    let mut strip = std::mem::MaybeUninit::<[f32; AVX2_KC * 16]>::uninit();
    let strip = strip.as_mut_ptr() as *mut f32;
    // 좁은 띠에서 `C` 4행을 16열로 넓혀 담는 버퍼 (남는 칸은 0으로 유지됨)
    let mut c_wide = [0.0f32; 4 * 16];
    let c_wide = c_wide.as_mut_ptr();

    let mut j = cols.start;

    while j < cols.end {
        let width = (cols.end - j).min(16);
        let narrow = width < 16;
        // (bs, stride): 이번 띠의 p번째 행은 `bs + p * stride`
        let (bs, stride) = if narrow || (m4 >= PACK_MIN_ROWS && n >= PACK_MIN_COLS) {
            if narrow {
                std::ptr::write_bytes(strip, 0, kc * 16);
            }
            for p in 0..kc {
                std::ptr::copy_nonoverlapping(b_ptr.add((p0 + p) * n + j), strip.add(p * 16), width);
            }
            (strip as *const f32, 16)
        } else {
            (b_ptr.add(p0 * n + j), n)
        };

        let mut i = 0;
        while i < m4 {
            let a_rows = a_ptr.add(i * k + p0);
            if narrow {
                for r in 0..4 {
                    std::ptr::copy_nonoverlapping(c_ptr.add((i + r) * n + j), c_wide.add(r * 16), width);
                }
                avx2_micro(a_rows, k, bs, stride, c_wide, 16, kc);
                for r in 0..4 {
                    std::ptr::copy_nonoverlapping(c_wide.add(r * 16), c_ptr.add((i + r) * n + j), width);
                }
            } else {
                avx2_micro(a_rows, k, bs, stride, c_ptr.add(i * n + j), n, kc);
            }
            i += 4;
        }
        j += 16;
    }
}

/// 4행 블록에 들어가지 못한 1~3개 행을 계산합니다 (`a`, `c`는 그 행들만 담은 조각).
///
/// 한 행씩 `c += a[p] * B[p]`를 `B`의 4개 행 단위로 누적합니다. 열마다 독립이라 곱셈-덧셈이 줄줄이
/// 기다리지 않고, `B`를 저장 순서대로 한 번만 읽습니다 (배치 1 추론이 이 경로).
///
/// `madd(x, y, acc)`는 `acc + x * y`입니다. 호출한 커널 안으로 인라인되어 그 커널의 명령어 집합
/// (AVX2 커널에서는 FMA)으로 컴파일됩니다.
#[inline(always)]
fn matmul_rows(a: &[f32], b: &[f32], c: &mut [f32], k: usize, n: usize, madd: impl Fn(f32, f32, f32) -> f32) {
    for (arow, crow) in a.chunks_exact(k).zip(c.chunks_exact_mut(n)) {
        let (quads, singles) = arow.as_chunks::<4>();
        for (aq, bq) in quads.iter().zip(b.chunks_exact(4 * n)) {
            let (b0, rest) = bq.split_at(n);
            let (b1, rest) = rest.split_at(n);
            let (b2, b3) = rest.split_at(n);
            for ((((cv, &v0), &v1), &v2), &v3) in crow.iter_mut().zip(b0).zip(b1).zip(b2).zip(b3) {
                *cv = madd(aq[3], v3, madd(aq[2], v2, madd(aq[1], v1, madd(aq[0], v0, *cv))));
            }
        }
        for (&av, brow) in singles.iter().zip(b[quads.len() * 4 * n..].chunks_exact(n)) {
            for (cv, &bv) in crow.iter_mut().zip(brow) {
                *cv = madd(av, bv, *cv);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::matmul_scalar;

    /// AVX2가 있는 기기(CI 포함)에서는 폴백이 실행되지 않으므로 직접 호출해 검증합니다.
    #[test]
    fn scalar_fallback_matches_a_naive_product() {
        // (6, 260, 10): 좁은 띠만 + 남는 행 2개 + p 블록 2개, (9, 20, 37): 온전한 띠 4개 + 좁은 띠(5열)
        // (36, 5, 1030): 띠를 모으는 경로, (8, 6, 1024): 행 순서로 읽는 경로
        // (1, 7, 13), (3, 300, 21): 남는 행만 (k가 4의 배수가 아닌/인 경우)
        for (m, k, n) in [(6, 260, 10), (9, 20, 37), (36, 5, 1030), (8, 6, 1024), (1, 7, 13), (3, 300, 21)] {
            let a: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.7 + 0.3).sin()).collect();
            let b: Vec<f32> = (0..k * n).map(|i| (i as f32 * 0.7 + 1.1).sin()).collect();
            let mut c = vec![0.0f32; m * n];
            matmul_scalar(&a, &b, &mut c, m, k, n);
            for i in 0..m {
                for j in 0..n {
                    let naive = (0..k).map(|p| a[i * k + p] as f64 * b[p * n + j] as f64).sum::<f64>() as f32;
                    assert!((c[i * n + j] - naive).abs() <= 2e-4, "{m}x{k}x{n} [{i},{j}]: {} != {naive}", c[i * n + j]);
                }
            }
        }
    }
}
