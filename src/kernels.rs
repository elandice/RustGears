//! 자동 미분(autograd) 오버헤드가 없는 순수 수치 연산 커널 모듈입니다.
//!
//! 학습용 텐서 연산자와 경량 추론 런타임에서 공유되며,
//! 합성곱(Convolution) 가속을 위한 im2col / col2im 헬퍼 및 2D 최대 풀링(Max Pooling) 커널을 제공합니다.

use crate::device::cpu::{cpu_matmul_add_into, cpu_matmul_into, fill_uninit, DisjointOut};
use rayon::prelude::*;

/// 합성곱(Convolution) 또는 풀링(Pooling) 연산의 출력 공간 차원(높이 또는 너비) 크기를 계산합니다.
pub fn out_size(input: usize, kernel: usize, stride: usize, pad: usize) -> usize {
    assert!(kernel > 0 && stride > 0, "kernel and stride must be positive");
    let padded = pad.checked_mul(2).and_then(|p| input.checked_add(p)).expect("padded input size overflow");
    assert!(padded >= kernel, "kernel {kernel} larger than padded input {padded}");
    (padded - kernel) / stride + 1
}

/// 단일 이미지 `[C, H, W]`를 행렬 곱이 가능한 열 행렬 `[C * k * k, OH * OW]` 형태로 전개(Unfold/im2col)합니다.
pub fn im2col(x: &[f32], c: usize, h: usize, w: usize, k: usize, stride: usize, pad: usize) -> Vec<f32> {
    let oh = out_size(h, k, stride, pad);
    let ow = out_size(w, k, stride, pad);
    let mut cols = vec![0.0f32; c * k * k * oh * ow];
    im2col_into(x, c, h, w, k, stride, pad, oh, ow, &mut cols);
    cols
}

/// 단일 이미지 `[C, H, W]`를 사전에 할당된 `cols` 버퍼(`길이: C * k * k * OH * OW`)에 직접 전개합니다.
#[allow(clippy::too_many_arguments)]
pub fn im2col_into(
    x: &[f32],
    c: usize,
    h: usize,
    w: usize,
    k: usize,
    stride: usize,
    pad: usize,
    oh: usize,
    ow: usize,
    cols: &mut [f32],
) {
    im2col_rows_into(x, c, h, w, k, stride, pad, ow, 0..oh, cols);
}

/// [`im2col_rows_into`]의 빠른 경로: 보폭 1, 출력 크기 = 입력 크기인 이미지 전체 (`l = H * W`).
/// 평면을 통째로 밀어 복사한 뒤, 옆 행에서 넘어온 가장자리 열만 0으로 지웁니다
/// (행마다 따로 복사하는 것보다 [16, 14, 14]에서 3.6 → 2.0µs).
fn im2col_same(x: &[f32], c: usize, w: usize, k: usize, pad: usize, l: usize, cols: &mut [f32]) {
    for ch in 0..c {
        let plane = &x[ch * l..(ch + 1) * l];
        for ki in 0..k {
            for kj in 0..k {
                let row = &mut cols[((ch * k + ki) * k + kj) * l..][..l];
                let dx = kj as isize - pad as isize;
                // row[i] = plane[i + shift] (범위 밖은 0)
                let shift = (ki as isize - pad as isize) * w as isize + dx;
                let off = shift.unsigned_abs().min(l);
                let (dst0, src0) = if shift >= 0 { (0, off) } else { (off, 0) };
                row[..dst0].fill(0.0);
                row[dst0..dst0 + l - off].copy_from_slice(&plane[src0..src0 + l - off]);
                row[dst0 + l - off..].fill(0.0);
                for edge in 0..dx.unsigned_abs().min(w) {
                    let ox = if dx < 0 { edge } else { w - 1 - edge };
                    row.iter_mut().skip(ox).step_by(w).for_each(|v| *v = 0.0);
                }
            }
        }
    }
}

/// [`im2col_into`]에서 출력 행 `rows`만 전개합니다 (`cols`는 `[C * k * k, rows.len() * OW]`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn im2col_rows_into(
    x: &[f32],
    c: usize,
    h: usize,
    w: usize,
    k: usize,
    stride: usize,
    pad: usize,
    ow: usize,
    rows: std::ops::Range<usize>,
    cols: &mut [f32],
) {
    let l = rows.len() * ow;
    if stride == 1 && k == 2 * pad + 1 && rows == (0..h) {
        return im2col_same(x, c, w, k, pad, l, cols);
    }
    if pad > 0 {
        cols.fill(0.0);
    }
    // 스트라이드가 1인 경우: 연속된 메모리 블록을 고속 슬라이스 복사(copy_from_slice)로 처리
    if stride == 1 {
        for ch in 0..c {
            let ch_off = ch * h * w;
            for ki in 0..k {
                let dy = ki as isize - pad as isize;
                let oy_start = ((-dy).max(0) as usize).max(rows.start);
                let oy_end = ((h as isize - dy).max(0) as usize).min(rows.end);
                for kj in 0..k {
                    let dx = kj as isize - pad as isize;
                    let ox_start = (-dx).max(0) as usize;
                    let ox_end = (w as isize - dx).min(ow as isize).max(0) as usize;
                    if ox_start >= ox_end {
                        continue;
                    }
                    let ix_start = (ox_start as isize + dx) as usize;
                    let copy_len = ox_end - ox_start;
                    let row = (ch * k + ki) * k + kj;
                    let base = row * l;
                    for oy in oy_start..oy_end {
                        let iy = (oy as isize + dy) as usize;
                        let dst_off = base + (oy - rows.start) * ow + ox_start;
                        let src_off = ch_off + iy * w + ix_start;
                        cols[dst_off..dst_off + copy_len].copy_from_slice(&x[src_off..src_off + copy_len]);
                    }
                }
            }
        }
    } else {
        // 스트라이드가 1이 아닌 일반적인 경우: 인덱스 직접 계산
        for ch in 0..c {
            for ki in 0..k {
                for kj in 0..k {
                    let row = (ch * k + ki) * k + kj;
                    let base = row * l;
                    for oy in rows.clone() {
                        let iy = (oy * stride + ki) as isize - pad as isize;
                        if iy < 0 || iy >= h as isize {
                            continue;
                        }
                        for ox in 0..ow {
                            let ix = (ox * stride + kj) as isize - pad as isize;
                            if ix < 0 || ix >= w as isize {
                                continue;
                            }
                            cols[base + (oy - rows.start) * ow + ox] = x[(ch * h + iy as usize) * w + ix as usize];
                        }
                    }
                }
            }
        }
    }
}

/// 열 행렬 `[C * k * k, OH * OW]`를 이미지 형태 `[C, H, W]`로 다시 접어 넣으며(col2im) 기울기를 누적합니다.
#[allow(clippy::too_many_arguments)]
pub fn col2im(cols: &[f32], c: usize, h: usize, w: usize, k: usize, stride: usize, pad: usize, out: &mut [f32]) {
    let oh = out_size(h, k, stride, pad);
    let ow = out_size(w, k, stride, pad);
    let l = oh * ow;
    if stride == 1 {
        // 스트라이드 1 최적화 경로: 가로 방향 슬라이스 누적
        for ch in 0..c {
            let ch_off = ch * h * w;
            for ki in 0..k {
                let dy = ki as isize - pad as isize;
                let oy_start = (-dy).max(0) as usize;
                let oy_end = (h as isize - dy).min(oh as isize).max(0) as usize;
                for kj in 0..k {
                    let dx = kj as isize - pad as isize;
                    let ox_start = (-dx).max(0) as usize;
                    let ox_end = (w as isize - dx).min(ow as isize).max(0) as usize;
                    if ox_start >= ox_end {
                        continue;
                    }
                    let ix_start = (ox_start as isize + dx) as usize;
                    let copy_len = ox_end - ox_start;
                    let row = (ch * k + ki) * k + kj;
                    let base = row * l;
                    for oy in oy_start..oy_end {
                        let iy = (oy as isize + dy) as usize;
                        let src_off = base + oy * ow + ox_start;
                        let dst_off = ch_off + iy * w + ix_start;
                        let dst = &mut out[dst_off..dst_off + copy_len];
                        let src = &cols[src_off..src_off + copy_len];
                        for (d, &s) in dst.iter_mut().zip(src) {
                            *d += s;
                        }
                    }
                }
            }
        }
    } else {
        // 일반 스트라이드: 픽셀별 누적
        for ch in 0..c {
            for ki in 0..k {
                for kj in 0..k {
                    let row = (ch * k + ki) * k + kj;
                    let base = row * l;
                    for oy in 0..oh {
                        let iy = (oy * stride + ki) as isize - pad as isize;
                        if iy < 0 || iy >= h as isize {
                            continue;
                        }
                        for ox in 0..ow {
                            let ix = (ox * stride + kj) as isize - pad as isize;
                            if ix < 0 || ix >= w as isize {
                                continue;
                            }
                            out[(ch * h + iy as usize) * w + ix as usize] += cols[base + oy * ow + ox];
                        }
                    }
                }
            }
        }
    }
}

/// `[N, C, H, W]` 텐서에 대한 2D 최대 풀링(Max Pooling) 연산.
/// `(최댓값_출력_벡터, 최댓값_인덱스_벡터)`를 반환하며,
/// 각 인덱스는 역전파 시 정확한 위치로 기울기를 전달하기 위해 평탄화된 입력 배열의 인덱스를 가리킵니다.
pub fn max_pool2d(x: &[f32], n: usize, c: usize, h: usize, w: usize, k: usize, stride: usize) -> (Vec<f32>, Vec<usize>) {
    let oh = out_size(h, k, stride, 0);
    let ow = out_size(w, k, stride, 0);
    let l = oh * ow;
    let total = n * c * l;
    // 0 채우기는 평면을 맡은 스레드가 직접 함 (`fill_uninit` 참조)
    let mut out = Vec::with_capacity(total);
    let mut arg = Vec::with_capacity(total);
    let (out_spare, arg_spare) = (&mut out.spare_capacity_mut()[..total], &mut arg.spare_capacity_mut()[..total]);

    // 단일 채널 평면에 대한 풀링 연산 클로저
    let pool_plane = |(plane, (out_plane, arg_plane)): (usize, (&mut [f32], &mut [usize]))| {
        let base = plane * h * w;
        if k == 2 && stride == 2 {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            if is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 지원을 방금 확인함
                return unsafe { pool2x2_plane_avx2(x, out_plane, arg_plane, base, w, ow) };
            }
            return pool2x2_plane(x, out_plane, arg_plane, base, w, ow);
        }
        for oy in 0..oh {
            let iy0 = oy * stride;
            for ox in 0..ow {
                let ix0 = ox * stride;
                let mut best = f32::NEG_INFINITY;
                let mut bi = base + iy0 * w + ix0;
                for ki in 0..k {
                    let row_base = base + (iy0 + ki) * w + ix0;
                    for kj in 0..k {
                        let idx = row_base + kj;
                        let v = x[idx];
                        if v > best || v.is_nan() {
                            best = v;
                            bi = idx;
                        }
                    }
                }
                let out_idx = oy * ow + ox;
                out_plane[out_idx] = best;
                arg_plane[out_idx] = bi;
            }
        }
    };

    // 연산량이 많을 경우 Rayon 병렬 청크 처리
    if total >= 8192 && l > 0 {
        out_spare
            .par_chunks_mut(l)
            .zip(arg_spare.par_chunks_mut(l))
            .enumerate()
            .for_each(|(plane, (o, a))| pool_plane((plane, (fill_uninit(o, 0.0), fill_uninit(a, 0)))));
    } else if l > 0 {
        out_spare
            .chunks_mut(l)
            .zip(arg_spare.chunks_mut(l))
            .enumerate()
            .for_each(|(plane, (o, a))| pool_plane((plane, (fill_uninit(o, 0.0), fill_uninit(a, 0)))));
    }
    // SAFETY: `total`이 0이 아니면 `l > 0`이고, 위에서 모든 평면 조각이 초기화됨
    unsafe {
        out.set_len(total);
        arg.set_len(total);
    }
    (out, arg)
}

/// 이미지 한 장의 출력 `[O, l]`에 채널별 편향을 더합니다 (`bias`가 없으면 아무것도 하지 않음).
pub(crate) fn add_channel_bias(out: &mut [f32], bias: Option<&[f32]>, l: usize) {
    for (row, &bv) in out.chunks_exact_mut(l.max(1)).zip(bias.unwrap_or(&[])) {
        row.iter_mut().for_each(|v| *v += bv);
    }
}

/// 가장 흔한 2x2(stride 2) 풀링의 평면 하나. `base`는 평면의 시작 위치입니다.
///
/// 일반 경로의 `v > best` 분기는 데이터에 따라 갈려 예측이 안 되므로(측정: 5배 이상 느림) 분기 없이
/// 선택만으로 씁니다: 최댓값을 먼저 구하고, 같은 값을 가진 첫 후보의 위치를 고릅니다. 분기가 없어 벡터화도 됩니다.
#[inline(always)]
fn pool2x2_plane(x: &[f32], out_plane: &mut [f32], arg_plane: &mut [usize], base: usize, w: usize, ow: usize) {
    // 같은 값이면 앞의 것을 유지 (NaN이 섞인 결과는 아래에서 덮어씀)
    let larger = |a: f32, b: f32| if b > a { b } else { a };
    for (oy, (out_row, arg_row)) in out_plane.chunks_exact_mut(ow).zip(arg_plane.chunks_exact_mut(ow)).enumerate() {
        let row = base + 2 * oy * w;
        let (top, bottom) = (&x[row..row + 2 * ow], &x[row + w..row + w + 2 * ow]);
        let pairs = top.as_chunks::<2>().0.iter().zip(bottom.as_chunks::<2>().0);
        for (ox, ((o, a), (t, b))) in out_row.iter_mut().zip(arg_row).zip(pairs).enumerate() {
            let mut best = larger(larger(t[0], t[1]), larger(b[0], b[1]));
            let mut offset = w + 1;
            offset = if b[0] == best { w } else { offset };
            offset = if t[1] == best { 1 } else { offset };
            offset = if t[0] == best { 0 } else { offset };
            // NaN은 일반 경로와 같은 규칙: 결과는 NaN, 위치는 마지막 NaN
            for (v, at) in [(t[0], 0), (t[1], 1), (b[0], w), (b[1], w + 1)] {
                offset = if v.is_nan() { at } else { offset };
                best = if v.is_nan() { f32::NAN } else { best };
            }
            (*o, *a) = (best, row + 2 * ox + offset);
        }
    }
}

/// [`pool2x2_plane`]을 AVX2 명령어로 컴파일한 것 (같은 연산을 8개씩 처리하므로 결과 값은 같음)
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn pool2x2_plane_avx2(x: &[f32], out_plane: &mut [f32], arg_plane: &mut [usize], base: usize, w: usize, ow: usize) {
    pool2x2_plane(x, out_plane, arg_plane, base, w, ow)
}

/// 미니배치에 대한 2D 합성곱 순전파 연산 (`W[O, C*k*k] @ cols[C*k*k, L]`).
/// 스레드별 로컬 `im2col` 버퍼와 AVX2 GEMM 행렬 곱 커널을 사용하여 배치 단위 병렬 처리를 수행합니다.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn conv2d_forward(
    x: &[f32],
    weight: &[f32],
    n: usize,
    c: usize,
    h: usize,
    w: usize,
    o: usize,
    k: usize,
    stride: usize,
    pad: usize,
    matmul: &dyn Fn(&[f32], &[f32], usize, usize, usize) -> Vec<f32>,
) -> (Vec<f32>, usize, usize) {
    conv2d_forward_bias(x, weight, None, n, c, h, w, o, k, stride, pad, matmul)
}

/// [`conv2d_forward`]에 채널별 편향 `bias`(길이 O) 덧셈을 합친 버전.
/// 결과가 캐시에 있을 때 바로 더하므로, 전체 출력을 따로 한 번 더 훑지 않습니다.
///
/// 이미지 한 장의 `cols`가 크면 (이미지, 출력 행 띠)를 작업 하나로 삼습니다. 띠의 `cols`가 L1 캐시에
/// 들어가고 작업이 잘아 코어 간 분배가 고릅니다 (측정: 이미지 단위보다 `[32,16,32,32] * [32,16,3,3]`에서
/// 10~20%, `[8,3,64,64] * [16,3,3,3]`에서 약 30% 빠름. `cols`가 150KB 이하인 모양은 오히려 느려짐).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn conv2d_forward_bias(
    x: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    n: usize,
    c: usize,
    h: usize,
    w: usize,
    o: usize,
    k: usize,
    stride: usize,
    pad: usize,
    matmul: &dyn Fn(&[f32], &[f32], usize, usize, usize) -> Vec<f32>,
) -> (Vec<f32>, usize, usize) {
    let oh = out_size(h, k, stride, pad);
    let ow = out_size(w, k, stride, pad);
    let l = oh * ow;
    let ckk = c * k * k;
    let img_stride = c * h * w;
    let out_stride = o * l;
    let add_bias = |out_b: &mut [f32]| add_channel_bias(out_b, bias, l);

    // 배치가 2 이상이고 연산량이 충분할 경우 Rayon 멀티스레드 병렬 실행
    let parallel = n >= 2 && n * o * ckk * l >= 16384 && out_stride > 0;
    if parallel && ckk * l > 64 * 1024 {
        // 띠 길이가 16의 배수가 되는 최소 행 수 (커널의 16열 띠를 꽉 채워야 연산이 낭비되지 않음)
        let step = 16 >> ow.trailing_zeros().min(4);
        // 띠의 `cols`(`ckk x 띠 길이`)가 32KB 안팎이 되는 출력 행 수
        let band_rows = (8192 / (ckk * ow) / step * step).max(step).min(oh);
        let bands = oh.div_ceil(band_rows);
        let mut out = Vec::with_capacity(n * out_stride);
        let dst = DisjointOut(out.as_mut_ptr());
        (0..n * bands).into_par_iter().for_each_init(
            || (vec![0.0f32; ckk * band_rows * ow], vec![0.0f32; o * band_rows * ow]),
            |(cols, band_out), t| {
                let dst: &DisjointOut = &dst;
                let (b, oy0) = (t / bands, t % bands * band_rows);
                let oy1 = (oy0 + band_rows).min(oh);
                let lb = (oy1 - oy0) * ow;
                let (cols, band_out) = (&mut cols[..ckk * lb], &mut band_out[..o * lb]);
                im2col_rows_into(&x[b * img_stride..(b + 1) * img_stride], c, h, w, k, stride, pad, ow, oy0..oy1, cols);
                cpu_matmul_into(weight, cols, band_out, o, ckk, lb);
                add_channel_bias(band_out, bias, lb);
                for (ch, row) in band_out.chunks_exact(lb).enumerate() {
                    // SAFETY: (이미지, 띠)가 작업마다 달라 쓰는 구역이 겹치지 않고 `out`의 용량 안임
                    unsafe { std::ptr::copy_nonoverlapping(row.as_ptr(), dst.0.add((b * o + ch) * l + oy0 * ow), lb) };
                }
            },
        );
        // SAFETY: 모든 (이미지, 띠, 채널) 구역을 위에서 채움
        unsafe { out.set_len(n * out_stride) };
        (out, oh, ow)
    } else if parallel {
        // 0 채우기는 이미지를 맡은 스레드가 직접 함 (`fill_uninit` 참조)
        let mut out = Vec::with_capacity(n * out_stride);
        out.spare_capacity_mut()[..n * out_stride]
            .par_chunks_mut(out_stride)
            .enumerate()
            .for_each_init(
                || vec![0.0f32; ckk * l],
                |cols, (b, out_b)| {
                    let out_b = fill_uninit(out_b, 0.0);
                    let img = &x[b * img_stride..(b + 1) * img_stride];
                    im2col_into(img, c, h, w, k, stride, pad, oh, ow, cols);
                    cpu_matmul_add_into(weight, cols, out_b, o, ckk, l);
                    add_bias(out_b);
                },
            );
        // SAFETY: 위에서 모든 이미지 조각이 초기화됨
        unsafe { out.set_len(n * out_stride) };
        (out, oh, ow)
    } else {
        // 단일 스레드 순차 실행
        let mut out = Vec::with_capacity(n * out_stride);
        let mut cols = vec![0.0f32; ckk * l];
        for b in 0..n {
            let img = &x[b * img_stride..(b + 1) * img_stride];
            im2col_into(img, c, h, w, k, stride, pad, oh, ow, &mut cols);
            out.extend(matmul(weight, &cols, o, ckk, l));
            add_bias(&mut out[b * out_stride..]);
        }
        (out, oh, ow)
    }
}
