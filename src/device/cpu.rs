//! 멀티스레드 CPU 연산 백엔드 (Rayon 작업 훔치기(work-stealing) 스레드 풀 + AVX2/FMA SIMD 마이크로커널).

use super::backend::{Backend, BinaryOp, UnaryOp};
use rayon::prelude::*;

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
        debug_assert_eq!(a.len(), b.len());
        if a.len() >= PAR_THRESHOLD {
            a.par_iter().zip(b.par_iter()).map(|(&x, &y)| op.apply(x, y)).collect()
        } else {
            a.iter().zip(b.iter()).map(|(&x, &y)| op.apply(x, y)).collect()
        }
    }

    fn unary(&self, op: UnaryOp, a: &[f32]) -> Vec<f32> {
        if a.len() >= PAR_THRESHOLD {
            a.par_iter().map(|&x| op.apply(x)).collect()
        } else {
            a.iter().map(|&x| op.apply(x)).collect()
        }
    }
}

/// 캐시 블록화 및 AVX2+FMA 레지스터 블록화가 적용된 CPU 행렬 곱셈 (`C[m,n] = A[m,k] @ B[k,n]`).
pub fn cpu_matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    assert_eq!(a.len(), m * k, "matmul: lhs size mismatch");
    assert_eq!(b.len(), k * n, "matmul: rhs size mismatch");
    let mut c = vec![0.0f32; m * n];
    if m == 0 || n == 0 || k == 0 {
        return c;
    }
    if m * k * n >= MATMUL_PAR_THRESHOLD && m >= 8 {
        // 4행 레지스터 블록 단위로 나눕니다. 커널이 한 번에 훑는 `B` 패널(최대 256행)이 L2 캐시(1MB)를
        // 넘으면 조각을 스레드당 4개꼴로 키워, 커널이 모아 둔 `B` 띠를 여러 행이 재사용하게 합니다
        // (2048²에서 약 2배). 패널이 작을 때는 잘게 나눠야 코어 간 분배가 고릅니다.
        let big_panel = k.min(256) * n >= 256 * 1024;
        let threads = rayon::current_num_threads();
        let rows_per_chunk = if big_panel { m.div_ceil(threads * 4).max(PACK_MIN_ROWS).min(m.div_ceil(threads)).next_multiple_of(4) } else { 4 };
        let chunk_elems = rows_per_chunk * n;
        c.par_chunks_mut(chunk_elems).enumerate().for_each(|(chunk_idx, c_chunk)| {
            let row_start = chunk_idx * rows_per_chunk;
            let num_rows = c_chunk.len() / n;
            let a_chunk = &a[row_start * k..(row_start + num_rows) * k];
            matmul_kernel(a_chunk, b, c_chunk, num_rows, k, n);
        });
    } else {
        matmul_kernel(a, b, &mut c, m, k, n);
    }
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

/// 4x16 YMM 레지스터 블록 및 캐시 블록화(`KC = 256`)가 적용된 AVX2+FMA 마이크로커널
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
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    const KC: usize = 256;
    let m4 = m - m % 4;
    if m4 < m {
        matmul_rows(&a[m4 * k..], b, &mut c[m4 * n..], k, n, |x, y, acc| x.mul_add(y, acc));
    }
    if m4 == 0 {
        return;
    }
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let c_ptr = c.as_mut_ptr();
    // 쓰기 전에 읽지 않으므로 초기화하지 않음 (작은 행렬에서 호출마다 16KB를 0으로 채우는 비용 제거)
    let mut strip = std::mem::MaybeUninit::<[f32; KC * 16]>::uninit();
    let strip = strip.as_mut_ptr() as *mut f32;
    // 좁은 띠에서 `C` 4행을 16열로 넓혀 담는 버퍼 (남는 칸은 0으로 유지됨)
    let mut c_wide = [0.0f32; 4 * 16];
    let c_wide = c_wide.as_mut_ptr();

    let mut p0 = 0;
    while p0 < k {
        let p1 = (p0 + KC).min(k);
        let kc = p1 - p0;
        let mut j = 0;

        while j < n {
            let width = (n - j).min(16);
            let narrow = width < 16;
            // (bs, stride): 이번 띠의 p번째 행은 `bs + p * stride`
            let (bs, stride) = if narrow || (m >= PACK_MIN_ROWS && n >= PACK_MIN_COLS) {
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

            // 4 x 16 레지스터 블록 (8개의 YMM 누적 레지스터)
            let mut i = 0;
            while i < m4 {
                let (c0_ptr, c_stride) = if narrow {
                    for r in 0..4 {
                        std::ptr::copy_nonoverlapping(c_ptr.add((i + r) * n + j), c_wide.add(r * 16), width);
                    }
                    (c_wide, 16)
                } else {
                    (c_ptr.add(i * n + j), n)
                };
                let c1_ptr = c0_ptr.add(c_stride);
                let c2_ptr = c1_ptr.add(c_stride);
                let c3_ptr = c2_ptr.add(c_stride);
                let a0_ptr = a_ptr.add(i * k + p0);
                let a1_ptr = a_ptr.add((i + 1) * k + p0);
                let a2_ptr = a_ptr.add((i + 2) * k + p0);
                let a3_ptr = a_ptr.add((i + 3) * k + p0);

                let mut c00 = _mm256_loadu_ps(c0_ptr);
                let mut c01 = _mm256_loadu_ps(c0_ptr.add(8));
                let mut c10 = _mm256_loadu_ps(c1_ptr);
                let mut c11 = _mm256_loadu_ps(c1_ptr.add(8));
                let mut c20 = _mm256_loadu_ps(c2_ptr);
                let mut c21 = _mm256_loadu_ps(c2_ptr.add(8));
                let mut c30 = _mm256_loadu_ps(c3_ptr);
                let mut c31 = _mm256_loadu_ps(c3_ptr.add(8));

                for p in 0..kc {
                    let bp = bs.add(p * stride);
                    let b0 = _mm256_loadu_ps(bp);
                    let b1 = _mm256_loadu_ps(bp.add(8));

                    let a0 = _mm256_set1_ps(*a0_ptr.add(p));
                    c00 = _mm256_fmadd_ps(a0, b0, c00);
                    c01 = _mm256_fmadd_ps(a0, b1, c01);

                    let a1 = _mm256_set1_ps(*a1_ptr.add(p));
                    c10 = _mm256_fmadd_ps(a1, b0, c10);
                    c11 = _mm256_fmadd_ps(a1, b1, c11);

                    let a2 = _mm256_set1_ps(*a2_ptr.add(p));
                    c20 = _mm256_fmadd_ps(a2, b0, c20);
                    c21 = _mm256_fmadd_ps(a2, b1, c21);

                    let a3 = _mm256_set1_ps(*a3_ptr.add(p));
                    c30 = _mm256_fmadd_ps(a3, b0, c30);
                    c31 = _mm256_fmadd_ps(a3, b1, c31);
                }

                _mm256_storeu_ps(c0_ptr, c00);
                _mm256_storeu_ps(c0_ptr.add(8), c01);
                _mm256_storeu_ps(c1_ptr, c10);
                _mm256_storeu_ps(c1_ptr.add(8), c11);
                _mm256_storeu_ps(c2_ptr, c20);
                _mm256_storeu_ps(c2_ptr.add(8), c21);
                _mm256_storeu_ps(c3_ptr, c30);
                _mm256_storeu_ps(c3_ptr.add(8), c31);

                if narrow {
                    for r in 0..4 {
                        std::ptr::copy_nonoverlapping(c_wide.add(r * 16), c_ptr.add((i + r) * n + j), width);
                    }
                }
                i += 4;
            }
            j += 16;
        }

        p0 = p1;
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
