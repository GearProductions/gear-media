//! A colour transform on the CPU, as OpenColorIO's own CPU processor renders it by default:
//! [`Processor`] takes an op list, simplifies it ([`crate::build::optimize_cpu`]) and runs it on
//! blocks of pixels the compiler can turn into SIMD.
//!
//! Its results are OpenColorIO's, not only close to them: log2, exp2 and power are the same
//! polynomials (about 15 bits, the "fast" ones OpenColorIO uses unless told otherwise), written
//! operation for operation, with the same answers for NaN and infinities. [`crate::program`] is
//! the other evaluator, with exact functions: the shader's mirror.
//!
//! Ported from OpenColorIO 2.5 (`SSE.h` and the ops' `*OpCPU.cpp`), BSD-3-Clause, Copyright
//! Contributors to the OpenColorIO Project.

use crate::build;
use crate::curve;
use crate::ops::{EcStyle, ExposureContrast, GammaStyle, Interp, Lut1d, Matrix, Op};
use crate::primary::Prepared;
use crate::program;
use anyhow::{Result, bail};
use std::sync::Arc;

/// Pixels worked on together.
const BLOCK: usize = 64;
/// One channel of a block.
type Lane = [f32; BLOCK];
type Block = [Lane; 3];
/// Alpha as OpenColorIO's matrices have it, where it is 0 to begin with. They work on all four
/// channels, so an infinity or a NaN in a colour makes alpha NaN (infinity times 0), and the next
/// matrix makes all of that pixel NaN.
type Alpha = Lane;

/// A colour transform ready to run on pixels, from any number of threads.
#[derive(Clone, Debug)]
pub struct Processor {
    steps: Vec<Step>,
}

#[derive(Clone, Debug)]
enum Step {
    /// Each channel by its own factor, plus an offset.
    Scale([f32; 3], Option<[f32; 3]>),
    Matrix([[f32; 3]; 3], Option<[f32; 3]>),
    /// Factor and offset, then the bounds.
    Range(Option<[f32; 2]>, Option<f32>, Option<f32>),
    Log([[f32; 4]; 3]),
    AntiLog([[f32; 4]; 3]),
    CamLog([[f32; 7]; 3]),
    CamAntiLog([[f32; 7]; 3]),
    /// `max(v, 0)`, signs mirrored, or negative values passed through; then the exponents.
    Gamma(Negative, [f32; 3]),
    /// `max(v, 0)` to the exponents, in full precision.
    Exponent([f32; 3]),
    MonFwd(bool, [[f32; 5]; 3]),
    MonRev(bool, [[f32; 5]; 3]),
    Cdl(Cdl),
    /// `power(v * a, e) * b`.
    Power(f32, f32, f32),
    Lut1(Arc<Lut1d>),
    Lut3(Lut3),
    LinToPq,
    PqToLin,
    Fixed(u32, Vec<f32>),
    Curve(Vec<f32>),
    Primary(Prepared),
    Tone(crate::tone::Prepared),
    HueCurve(Vec<f32>),
    Nothing,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Negative {
    Clamp,
    Mirror,
    Pass,
}

/// A 3D LUT, red fastest.
#[derive(Clone, Debug)]
struct Lut3 {
    /// Entries on each axis.
    n: i32,
    tetrahedral: bool,
    /// (four floats an entry: one vector to load)
    values: Vec<[f32; 4]>,
}

#[derive(Clone, Debug)]
struct Cdl {
    slope: [f32; 3],
    offset: [f32; 3],
    power: [f32; 3],
    sat: f32,
    inverse: bool,
    clamp: bool,
}

impl Processor {
    /// Simplifies `ops` and prepares them. An inverse LUT is resampled here, which takes a moment
    /// for a 3D one.
    pub fn new(ops: &[Op]) -> Result<Processor> {
        Self::unoptimized(&build::optimize_cpu(ops.to_vec())?)
    }

    /// The ops as they are (no simplification).
    pub(crate) fn unoptimized(ops: &[Op]) -> Result<Processor> {
        Ok(Processor {
            steps: ops.iter().map(step).collect::<Result<_>>()?,
        })
    }

    /// Whether nothing is left to do.
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    /// Transforms RGB values in place.
    pub fn apply(&self, px: &mut [[f32; 3]]) {
        self.apply_interleaved(px.as_flattened_mut(), 3);
    }

    /// Transforms pixels of `channels` floats (3 or more) in place. Only the first three change.
    pub fn apply_interleaved(&self, px: &mut [f32], channels: usize) {
        assert!(
            channels >= 3 && px.len().is_multiple_of(channels),
            "{} floats for pixels of {channels}",
            px.len()
        );
        if self.steps.is_empty() {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if !WITHOUT_AVX2.get() && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: the processor has both features
            unsafe { run_avx2(&self.steps, px, channels) };
            return;
        }
        run::<false>(&self.steps, px, channels);
    }

    /// One RGB value.
    pub fn eval(&self, v: [f32; 3]) -> [f32; 3] {
        let mut p = [v];
        self.apply(&mut p);
        p[0]
    }
}

thread_local! {
    static WITHOUT_AVX2: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` as a computer without AVX2 and FMA does (on this thread), for the tests: the LUTs merged
/// when a processor is made count too.
#[doc(hidden)]
pub fn without_avx2<T>(f: impl FnOnce() -> T) -> T {
    let before = WITHOUT_AVX2.replace(true);
    let answer = f();
    WITHOUT_AVX2.set(before);
    answer
}

/// The same code as [`run`], compiled for AVX2 and FMA. Rust never fuses a product and a sum by
/// itself, so only the LUTs, which ask for it as OpenColorIO does, differ (in the last bit).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn run_avx2(steps: &[Step], px: &mut [f32], channels: usize) {
    run::<true>(steps, px, channels);
}

#[inline(always)]
fn run<const FMA: bool>(steps: &[Step], px: &mut [f32], channels: usize) {
    let mut b: Block = [[0.0; BLOCK]; 3];
    // only a matrix looks at alpha
    let last = steps.iter().rposition(|s| matches!(s, Step::Matrix(..))).unwrap_or(0);
    for chunk in px.chunks_mut(BLOCK * channels) {
        // (a stride known here is what lets the compiler use vector instructions)
        match channels {
            4 => load(chunk, 4, &mut b),
            _ => load(chunk, channels, &mut b),
        }
        let n = chunk.len() / channels;
        let mut alpha: Alpha = [0.0; BLOCK];
        for (k, s) in steps.iter().enumerate() {
            // (one call: the steps are long, and compiled in place)
            let after = if k < last { alpha_after(s, &b, &alpha) } else { alpha };
            apply_step::<FMA>(s, &mut b, &alpha, n);
            alpha = after;
        }
        match channels {
            4 => store(&b, chunk, 4),
            _ => store(&b, chunk, channels),
        }
    }
}

#[inline(always)]
fn load(px: &[f32], channels: usize, b: &mut Block) {
    let [r, g, bl] = b;
    for (((p, r), g), b) in px.chunks_exact(channels).zip(r).zip(g).zip(bl) {
        (*r, *g, *b) = (p[0], p[1], p[2]);
    }
}

#[inline(always)]
fn store(b: &Block, px: &mut [f32], channels: usize) {
    let [r, g, bl] = b;
    for (((p, r), g), b) in px.chunks_exact_mut(channels).zip(r).zip(g).zip(bl) {
        (p[0], p[1], p[2]) = (*r, *g, *b);
    }
}

// ---------------------------------------------------------------- scalar functions

/// `_mm_max_ps(a, b)`: `b` when either is NaN.
#[inline(always)]
fn max(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

/// One of two values, both worked out: the compiler turns a branch round a power into slow code.
#[inline(always)]
fn select<T>(first: bool, a: T, b: T) -> T {
    if first { a } else { b }
}

/// `_mm_min_ps(a, b)`: `b` when either is NaN.
#[inline(always)]
fn min(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}

#[inline(always)]
fn mul_add<const FMA: bool>(a: f32, b: f32, c: f32) -> f32 {
    if FMA { a.mul_add(b, c) } else { a * b + c }
}

// OpenColorIO's coefficients, digit for digit
#[allow(clippy::excessive_precision)]
const LOG: [f32; 6] = [
    -2.800364054395965731506,
    5.091710879305474367557,
    -3.550793018041176193407,
    1.631148826119436277100,
    -4.165637071209677112635e-1,
    4.487361286440374006195e-2,
];
#[allow(clippy::excessive_precision)]
const EXP: [f32; 5] = [
    1.000002593370603213644,
    6.930038344665415134202e-1,
    2.414427569091865207710e-1,
    5.201146058412685018921e-2,
    1.353416792833547468620e-2,
];

/// `sseLog2`: the exponent plus a polynomial of the mantissa.
#[inline(always)]
fn log2(x: f32) -> f32 {
    const EXPONENT: u32 = 0x7f80_0000;
    let m = f32::from_bits((x.to_bits() & !EXPONENT) | 1f32.to_bits());
    let y = ((((LOG[5] * m + LOG[4]) * m + LOG[3]) * m + LOG[2]) * m + LOG[1]) * m + LOG[0];
    y + (((x.to_bits() & EXPONENT) >> 23) as i32 - 127) as f32
}

/// `sseExp2`: 2 to the whole part times a polynomial of the rest.
#[inline(always)]
fn exp2(x: f32) -> f32 {
    // (outside -126..128 the answer does not depend on the whole part; NaN becomes -200)
    let c = min(max(x, -200.0), 200.0);
    // SAFETY: -200..=200
    let whole = unsafe { c.to_int_unchecked::<i32>() } + if x >= 0.0 { 0 } else { -1 };
    let f = x - whole as f32;
    let m = (((EXP[4] * f + EXP[3]) * f + EXP[2]) * f + EXP[1]) * f + EXP[0];
    let y = f32::from_bits(((whole + 127) as u32) << 23) * m;
    let y = if x < -126.0 { 0.0 } else { y };
    if x >= 128.0 { f32::INFINITY } else { y }
}

/// `ssePower`: 0 for a base of 0 or less, and for NaN.
#[inline(always)]
fn power(x: f32, e: f32) -> f32 {
    let y = exp2(e * log2(x));
    if x > 0.0 { y } else { 0.0 }
}

/// `y` with the sign bit of `x` set in it (OCIO's `_mm_or_ps(sign, y)`). A NaN counts as positive:
/// its sign is the compiler's choice, and could change with the pixel's place in the block.
#[inline(always)]
fn or_sign(y: f32, x: f32) -> f32 {
    f32::from_bits(y.to_bits() | sign(x))
}

#[inline(always)]
fn sign(x: f32) -> u32 {
    if x.is_nan() { 0 } else { x.to_bits() & 0x8000_0000 }
}

const PQ_M1: f32 = (0.25 * 2610. / 4096.) as f32;
const PQ_M2: f32 = (128. * 2523. / 4096.) as f32;
const PQ_C2: f32 = (32. * 2413. / 4096.) as f32;
const PQ_C3: f32 = (32. * 2392. / 4096.) as f32;
const PQ_C1: f32 = (32. * 2392. / 4096. - 32. * 2413. / 4096. + 1.) as f32;

#[inline(always)]
fn lin_to_pq(v: f32) -> f32 {
    let y = power(0.01 * v.abs(), PQ_M1);
    let r = (PQ_C1 + PQ_C2 * y) / (1.0 + PQ_C3 * y);
    or_sign(power(r, PQ_M2), v)
}

#[inline(always)]
fn pq_to_lin(v: f32) -> f32 {
    let x = power(v.abs(), 1.0 / PQ_M2);
    let r = max(0.0, x - PQ_C1) / (PQ_C2 - PQ_C3 * x);
    or_sign(100.0 * power(r, 1.0 / PQ_M1), v)
}

// ---------------------------------------------------------------- blocks

/// `f(channel, value)` over the block.
#[inline(always)]
fn each(b: &mut Block, f: impl Fn(usize, f32) -> f32) {
    for (c, lane) in b.iter_mut().enumerate() {
        for x in lane.iter_mut() {
            *x = f(c, *x);
        }
    }
}

#[inline(always)]
fn clamp01(b: &mut Block) {
    each(b, |_, x| min(max(x, 0.0), 1.0));
}

/// What [`Alpha`] is once `s` has worked on `b`.
#[inline(always)]
fn alpha_after(s: &Step, b: &Block, alpha: &Alpha) -> Alpha {
    match s {
        Step::Matrix(..) => std::array::from_fn(|i| (b[0][i] * 0.0 + b[1][i] * 0.0) + (b[2][i] * 0.0 + alpha[i])),
        // these work on alpha too, and give 0 for NaN
        Step::Exponent(_) | Step::Gamma(Negative::Clamp, _) => [0.0; BLOCK],
        Step::Gamma(Negative::Mirror, _) => alpha.map(|a| or_sign(0.0, a)),
        _ => *alpha,
    }
}

/// `n`: the pixels in use, for the ops that take them one by one.
#[inline(always)]
fn apply_step<const FMA: bool>(s: &Step, b: &mut Block, alpha: &Alpha, n: usize) {
    match s {
        Step::Scale(m, None) => each(b, |c, x| x * m[c]),
        Step::Scale(m, Some(o)) => each(b, |c, x| x * m[c] + o[c]),
        Step::Matrix(m, o) => {
            let [r, g, bl] = b;
            for i in 0..BLOCK {
                let v = [r[i], g[i], bl[i]];
                let a = alpha[i] * 0.0;
                let row = |k: usize| (v[0] * m[k][0] + v[1] * m[k][1]) + (v[2] * m[k][2] + a);
                (r[i], g[i], bl[i]) = (row(0), row(1), row(2));
            }
            if let Some(o) = o {
                each(b, |c, x| x + o[c]);
            }
        }
        Step::Range(scale, lo, hi) => {
            if let Some([s, o]) = *scale {
                each(b, |_, x| x * s + o);
            }
            if let Some(lo) = *lo {
                each(b, |_, x| max(x, lo));
            }
            if let Some(hi) = *hi {
                each(b, |_, x| min(x, hi));
            }
        }
        Step::Log(p) => each(b, |c, x| log2(max(x * p[c][0] + p[c][1], f32::MIN_POSITIVE)) * p[c][2] + p[c][3]),
        Step::AntiLog(p) => each(b, |c, x| (exp2((x - p[c][0]) * p[c][1]) - p[c][2]) * p[c][3]),
        Step::CamLog(p) => each(b, |c, x| {
            let [m, a, k, kb, brk, slope, off] = p[c];
            let y = log2(max(x * m + a, f32::MIN_POSITIVE)) * k + kb;
            if x > brk { y } else { x * slope + off }
        }),
        Step::CamAntiLog(p) => each(b, |c, x| {
            let [brk, inv_slope, minus_off, minus_kb, k, minus_a, inv_m] = p[c];
            let y = (exp2((x + minus_kb) * k) + minus_a) * inv_m;
            if x > brk { y } else { (x + minus_off) * inv_slope }
        }),
        Step::Gamma(Negative::Clamp, e) => each(b, |c, x| power(x, e[c])),
        Step::Gamma(Negative::Mirror, e) => each(b, |c, x| or_sign(power(x.abs(), e[c]), x)),
        Step::Gamma(Negative::Pass, e) => each(b, |c, x| select(x > 0.0, power(x, e[c]), x)),
        Step::Exponent(e) => pixels(b, n, |v| std::array::from_fn(|c| max(v[c], 0.0).powf(e[c]))),
        Step::MonFwd(mirror, p) => {
            let f = |c: usize, x: f32| {
                let [scale, off, gamma, brk, slope] = p[c];
                select(x > brk, power(x * scale + off, gamma), x * slope)
            };
            if *mirror {
                each(b, |c, x| or_sign(f(c, x.abs()), x))
            } else {
                each(b, f)
            }
        }
        Step::MonRev(mirror, p) => {
            let f = |c: usize, x: f32| {
                let [gamma, scale, off, brk, slope] = p[c];
                select(x > brk, power(x, gamma) * scale - off, x * slope)
            };
            if *mirror {
                each(b, |c, x| or_sign(f(c, x.abs()), x))
            } else {
                each(b, f)
            }
        }
        Step::Cdl(p) => cdl(p, b),
        Step::Power(a, e, k) => each(b, |_, x| power(x * a, *e) * k),
        Step::Lut1(l) => lut1::<FMA>(l, b, n),
        Step::Lut3(l) => lut3::<FMA>(l, b),
        Step::LinToPq => each(b, |_, x| lin_to_pq(x)),
        Step::PqToLin => each(b, |_, x| pq_to_lin(x)),
        Step::Fixed(style, p) => pixels(b, n, |v| crate::fixed::eval(*style, p, v)),
        Step::Curve(p) => pixels(b, n, |v| crate::curve::eval_with(p, v, log2, |y| power(2.0, y))),
        Step::Primary(p) => primary(p, b),
        Step::Tone(t) => {
            if t.linear {
                each(b, |_, x| {
                    select(x > curve::XBRK, log2((x + curve::SHIFT) * curve::LOG_M), x * curve::GAIN + curve::OFFS)
                });
            }
            t.apply(b.each_mut().map(|lane| lane.as_mut_slice()));
            if t.linear {
                each(b, |_, x| {
                    let y = power(2.0, x) * (curve::SHIFT + 0.18) - curve::SHIFT;
                    select(x > curve::YBRK, y, (x - curve::OFFS) * (1.0 / curve::GAIN))
                });
            }
            each(b, |_, x| crate::tone::clamp(x));
        }
        Step::HueCurve(p) => pixels(b, n, |v| crate::hue::eval(p, v)),
        Step::Nothing => {}
    }
}

#[inline(always)]
fn pixels(b: &mut Block, n: usize, f: impl Fn([f32; 3]) -> [f32; 3]) {
    for i in 0..n {
        let o = f([b[0][i], b[1][i], b[2][i]]);
        for c in 0..3 {
            b[c][i] = o[c];
        }
    }
}

#[inline(always)]
fn saturate(b: &mut Block, sat: f32) {
    let [r, g, bl] = b;
    for i in 0..BLOCK {
        let luma = (r[i] * 0.2126 + g[i] * 0.7152) + bl[i] * 0.0722;
        for x in [&mut r[i], &mut g[i], &mut bl[i]] {
            *x = luma + sat * (*x - luma);
        }
    }
}

#[inline(always)]
fn primary(p: &Prepared, b: &mut Block) {
    let contrast = |b: &mut Block| {
        if let Some((k, pivot)) = p.contrast {
            each(b, |c, x| (x - pivot) * k[c] + pivot);
        }
        if let Some((e, pivot)) = p.linear_power {
            each(b, |c, x| {
                let v = x / pivot;
                f32::from_bits((power(v.abs(), e[c]) * pivot).to_bits() ^ sign(v))
            });
        }
    };
    let gamma = |b: &mut Block| {
        if let Some((e, start, extent)) = p.power {
            each(b, |c, x| {
                let v = x - start;
                or_sign(power(v.abs() / extent, e[c]), v) * extent + start
            });
        }
    };
    let saturation = |b: &mut Block| {
        if let Some(sat) = p.saturation {
            saturate(b, sat);
        }
    };
    let clamp = |b: &mut Block| each(b, |_, x| min(max(x, p.clamp[0]), p.clamp[1]));
    let exposure = |b: &mut Block| {
        if let Some(e) = p.exposure {
            each(b, |c, x| x * e[c]);
        }
    };
    let offset = |b: &mut Block| each(b, |c, x| x + p.offset[c]);
    if !p.inverse {
        offset(b);
        exposure(b);
        contrast(b);
        gamma(b);
        saturation(b);
        clamp(b);
    } else {
        clamp(b);
        saturation(b);
        gamma(b);
        contrast(b);
        exposure(b);
        offset(b);
    }
}

#[inline(always)]
fn cdl(p: &Cdl, b: &mut Block) {
    let pow = |b: &mut Block| {
        if p.clamp {
            clamp01(b);
            each(b, |c, x| power(x, p.power[c]));
        } else {
            each(b, |c, x| select(x < 0.0, x, power(x, p.power[c])));
        }
    };
    if !p.inverse {
        each(b, |c, x| x * p.slope[c] + p.offset[c]);
        pow(b);
        saturate(b, p.sat);
    } else {
        if p.clamp {
            clamp01(b);
        }
        saturate(b, p.sat);
        pow(b);
        each(b, |c, x| (x + p.offset[c]) * p.slope[c]);
    }
    if p.clamp {
        clamp01(b);
    }
}

/// The two half codes around `x` and where it lies between them (`IndexPair::GetEdgeFloatValues`).
#[inline(always)]
fn half_edges(x: f32) -> (usize, usize, f32) {
    let sign = (x.to_bits() >> 16 & 0x8000) as usize;
    let a = x.abs();
    if a >= 65504.0 {
        return (sign | 0x7bff, sign | 0x7bff, 0.0);
    }
    if a >= 6.103_515_6e-5 {
        // the half is the float without its low 13 bits; the next one is a step of 2^13 away
        let low = a.to_bits() & !0x1fff;
        let (fa, fb) = (f32::from_bits(low), f32::from_bits(low + 0x2000));
        let code = sign | ((low >> 13) - (112 << 10)) as usize;
        (code, code + 1, (a - fa) / (fb - fa))
    } else if x.is_nan() {
        (sign | 0x7e00, sign | 0x7e01, 0.0)
    } else {
        const STEP: f32 = 1.0 / 16_777_216.0;
        let k = (a * 16_777_216.0) as u32;
        let fa = k as f32 * STEP;
        (sign | k as usize, sign | (k + 1) as usize, (a - fa) / ((k + 1) as f32 * STEP - fa))
    }
}

/// `table[at[i]]` for a whole block. An index past the end panics.
#[inline(always)]
fn gather<const FMA: bool>(table: &[f32], at: &[i32; BLOCK]) -> Lane {
    // (a negative index is past the end as an unsigned one)
    let last = at.iter().fold(0, |m, i| m.max(*i as u32));
    assert!((last as usize) < table.len());
    #[cfg(target_arch = "x86_64")]
    if FMA {
        // SAFETY: only `run_avx2` sets FMA, and every index is inside the table
        return unsafe { gather_avx2(table, at) };
    }
    at.map(|i| table[i as usize])
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn gather_avx2(table: &[f32], at: &[i32; BLOCK]) -> Lane {
    use std::arch::x86_64::*;
    let mut out = [0.0; BLOCK];
    for (at, out) in at.as_chunks::<8>().0.iter().zip(out.as_chunks_mut::<8>().0) {
        // SAFETY: eight integers, eight floats, and indices the caller has checked
        unsafe {
            _mm256_storeu_ps(
                out.as_mut_ptr(),
                _mm256_i32gather_ps::<4>(table.as_ptr(), _mm256_loadu_si256(at.as_ptr().cast())),
            )
        };
    }
    out
}

#[inline(always)]
fn lut1<const FMA: bool>(l: &Lut1d, b: &mut Block, n: usize) {
    let t = l.values.as_slice();
    let hue = l.hue_adjust.then_some(*b);
    if l.half_domain {
        for (c, lane) in b.iter_mut().enumerate() {
            for x in &mut lane[..n] {
                let (i, j, f) = half_edges(*x);
                let (a, z) = (t[i][c], t[j][c]);
                *x = (a - z) * (1.0 - f) + z;
            }
        }
    } else {
        let last = (t.len() - 1) as i32;
        let top = last as f32;
        let t = t.as_flattened();
        for (c, lane) in b.iter_mut().enumerate() {
            let (mut v, mut lo, mut hi) = ([0.0; BLOCK], [0; BLOCK], [0; BLOCK]);
            for i in 0..BLOCK {
                v[i] = min(max(lane[i] * top, 0.0), top);
                // SAFETY: 0..=last, 0 for NaN
                let k = unsafe { v[i].to_int_unchecked::<i32>() };
                (lo[i], hi[i]) = (k * 3 + c as i32, (k + 1).min(last) * 3 + c as i32);
            }
            let (a, z) = (gather::<FMA>(t, &lo), gather::<FMA>(t, &hi));
            if l.hue_adjust {
                // (OpenColorIO's code for these goes down from the upper entry)
                for i in 0..BLOCK {
                    lane[i] = (a[i] - z[i]) * ((hi[i] / 3) as f32 - v[i]) + z[i];
                }
            } else {
                for i in 0..BLOCK {
                    lane[i] = mul_add::<FMA>(z[i] - a[i], v[i] - v[i].trunc(), a[i]);
                }
            }
        }
    }
    let Some(src) = hue else { return };
    for i in 0..n {
        let v = [src[0][i], src[1][i], src[2][i]];
        let (lo, mid, hi) = program::order3(v);
        let chroma = v[hi] - v[lo];
        let f = if chroma == 0.0 { 0.0 } else { (v[mid] - v[lo]) / chroma };
        b[mid][i] = f * (b[hi][i] - b[lo][i]) + b[lo][i];
    }
}

#[inline(always)]
fn lut3<const FMA: bool>(l: &Lut3, b: &mut Block) {
    let top = (l.n - 1) as f32;
    // the entries below and above on each axis (times its stride), and the place between them
    let mut lo = [[0i32; BLOCK]; 3];
    let mut hi = [[0i32; BLOCK]; 3];
    let mut d: Block = [[0.0; BLOCK]; 3];
    for (c, stride) in [1, l.n, l.n * l.n].into_iter().enumerate() {
        for i in 0..BLOCK {
            let v = min(max(b[c][i] * top, 0.0), top);
            // SAFETY: 0..=top, 0 for NaN
            let k = unsafe { v.to_int_unchecked::<i32>() };
            d[c][i] = v - k as f32;
            lo[c][i] = k * stride;
            hi[c][i] = (k + 1).min(l.n - 1) * stride;
        }
    }
    let end = (0..BLOCK).fold(0, |m, i| m.max(hi[0][i] + hi[1][i] + hi[2][i]));
    assert!((end as usize) < l.values.len());
    // SAFETY: a sum of one of lo and hi for each axis: no less than 0, no more than `end`
    let at = |entry: i32| unsafe { *l.values.get_unchecked(entry as usize) };
    if l.tetrahedral {
        let mut entry = [[0i32; BLOCK]; 4];
        let mut weight = [[0f32; BLOCK]; 4];
        for i in 0..BLOCK {
            let (r, g, bl) = (d[0][i], d[1][i], d[2][i]);
            let (rg, gb, br) = (r > g, g > bl, bl > r);
            let (lo, hi) = ([lo[0][i], lo[1][i], lo[2][i]], [hi[0][i], hi[1][i], hi[2][i]]);
            let pick = |up: bool, c: usize| select(up, hi[c], lo[c]);
            entry[0][i] = lo[0] + lo[1] + lo[2];
            // one step towards the largest fraction, then all but the smallest
            entry[1][i] = pick(rg & !br, 0) + pick(gb & !rg, 1) + pick(br & !gb, 2);
            entry[2][i] = pick(!br | rg, 0) + pick(!rg | gb, 1) + pick(!gb | br, 2);
            entry[3][i] = hi[0] + hi[1] + hi[2];
            let (small, large) = (min(r, g), max(r, g));
            let (x0, x1, x2) = (max(large, bl), min(large, max(small, bl)), min(small, bl));
            weight[0][i] = 1.0 - x0;
            weight[1][i] = x0 - x1;
            weight[2][i] = x1 - x2;
            weight[3][i] = x2;
        }
        for i in 0..BLOCK {
            let (p, w) = ([0, 1, 2, 3].map(|k| at(entry[k][i])), [0, 1, 2, 3].map(|k| weight[k][i]));
            let o: [f32; 4] = std::array::from_fn(|c| {
                let s = mul_add::<FMA>(w[1], p[1][c], p[0][c] * w[0]);
                mul_add::<FMA>(w[3], p[3][c], mul_add::<FMA>(w[2], p[2][c], s))
            });
            (b[0][i], b[1][i], b[2][i]) = (o[0], o[1], o[2]);
        }
    } else {
        let mix = |a: [f32; 4], z: [f32; 4], w: f32| -> [f32; 4] { std::array::from_fn(|c| a[c] * (1.0 - w) + z[c] * w) };
        for i in 0..BLOCK {
            let blue = |rg: i32| mix(at(rg + lo[2][i]), at(rg + hi[2][i]), d[2][i]);
            let green = |r: i32| mix(blue(r + lo[1][i]), blue(r + hi[1][i]), d[1][i]);
            let o = mix(green(lo[0][i]), green(hi[0][i]), d[0][i]);
            (b[0][i], b[1][i], b[2][i]) = (o[0], o[1], o[2]);
        }
    }
}

// ---------------------------------------------------------------- ops to steps

fn step(op: &Op) -> Result<Step> {
    // the constants, as packed for the GPU (computed as OpenColorIO computes them)
    let constants = || program::constants(op).unwrap_or_default();
    fn rows<const N: usize>(p: &[f32]) -> [[f32; N]; 3] {
        [0, 1, 2].map(|c| std::array::from_fn(|i| p[c * N + i]))
    }
    let three = |p: &[f32]| [p[0], p[1], p[2]];
    Ok(match op {
        Op::Matrix(m) => matrix(m),
        Op::Range(r) if !r.clamp => {
            let (s, o, _, _) = r.eval_params();
            Step::Scale([s as f32; 3], Some([o as f32; 3]))
        }
        Op::Range(r) => {
            let (s, o, lo, hi) = r.eval_params();
            let scale = r.scales().then_some([s as f32, o as f32]);
            Step::Range(scale, lo.map(|v| v as f32), hi.map(|v| v as f32))
        }
        Op::Log(l) => {
            let d = constants();
            let p = &d[2..];
            match (l.lin_break.is_some(), l.inverse) {
                (false, false) => Step::Log(rows(p)),
                (false, true) => Step::AntiLog(rows(p)),
                (true, false) => Step::CamLog(rows(p)),
                (true, true) => Step::CamAntiLog(rows(p)),
            }
        }
        Op::Gamma(g) => {
            let d = constants();
            let p = &d[2..];
            match d[0] as u32 {
                _ if g.style == GammaStyle::Exponent => Step::Exponent(three(&p[1..])),
                program::MONFWD => Step::MonFwd(p[0] != 0.0, rows(&p[1..])),
                program::MONREV => Step::MonRev(p[0] != 0.0, rows(&p[1..])),
                _ => {
                    let n = match p[0] as u32 {
                        0 => Negative::Clamp,
                        1 => Negative::Mirror,
                        _ => Negative::Pass,
                    };
                    Step::Gamma(n, three(&p[1..]))
                }
            }
        }
        Op::Cdl(c) => {
            let d = constants();
            let p = &d[2..];
            Step::Cdl(Cdl {
                slope: three(p),
                offset: three(&p[3..]),
                power: three(&p[6..]),
                sat: p[9],
                inverse: c.inverse,
                clamp: c.clamp,
            })
        }
        Op::Fixed(f) => match f.style {
            crate::ops::FixedStyle::LinToPq => Step::LinToPq,
            crate::ops::FixedStyle::PqToLin => Step::PqToLin,
            _ => {
                let (style, p) = crate::fixed::pack(f)?;
                Step::Fixed(style, p)
            }
        },
        Op::RgbCurve(c) => Step::Curve(crate::curve::pack(c)),
        Op::Primary(p) => p.prepare().map_or(Step::Nothing, Step::Primary),
        Op::Tone(t) => t.prepare().map_or(Step::Nothing, Step::Tone),
        Op::HueCurve(c) => c.pack().map_or(Step::Nothing, Step::HueCurve),
        Op::ExposureContrast(e) => exposure_contrast(e),
        Op::Lut1d(l) => {
            op.validate()?;
            let l = if l.inverse { Arc::new(crate::lut::fast_inverse(l)) } else { l.clone() };
            // OpenColorIO cleans a 1D LUT's values (not a 3D one's)
            if l.values.iter().flatten().all(|v| v.is_finite()) {
                Step::Lut1(l)
            } else {
                let clean = |v: f32| if v.is_nan() { 0.0 } else { v.clamp(-f32::MAX, f32::MAX) };
                let mut l = (*l).clone();
                l.values.iter_mut().for_each(|v| *v = v.map(clean));
                Step::Lut1(Arc::new(l))
            }
        }
        Op::Lut3d(l) => {
            // (its indices are i32: past 1024 a side they could wrap)
            if !(2..=1024).contains(&l.n) || l.values.len() != l.n * l.n * l.n {
                bail!("3D LUT of {} entries for a size of {}", l.values.len(), l.n);
            }
            let l = if l.inverse {
                Arc::new(crate::lut3d_inv::fast_inverse(l))
            } else {
                l.clone()
            };
            Step::Lut3(Lut3 {
                n: l.n as i32,
                tetrahedral: matches!(l.interp, Interp::Tetrahedral | Interp::Best),
                values: l.values.iter().map(|v| [v[0], v[1], v[2], 0.0]).collect(),
            })
        }
    })
}

fn matrix(m: &Matrix) -> Step {
    let o = m.offset.map(|v| v as f32);
    let o = (m.offset != [0.0; 4]).then_some([o[0], o[1], o[2]]);
    if m.is_diagonal() {
        return Step::Scale([m.m[0] as f32, m.m[5] as f32, m.m[10] as f32], o);
    }
    Step::Matrix([0, 1, 2].map(|r| [0, 1, 2].map(|c| m.m[r * 4 + c] as f32)), o)
}

/// `ExposureContrastOpCPU.cpp`, without its dynamic values.
fn exposure_contrast(e: &ExposureContrast) -> Step {
    const MIN: f64 = 0.001;
    const VIDEO: f32 = 0.546_448_087_431_693_9;
    let pivot = e.pivot.max(MIN) as f32;
    let contrast = (e.contrast * e.gamma).max(MIN) as f32;
    if e.style == EcStyle::Logarithmic {
        let pivot = (((pivot as f64 / 0.18).log2()) * e.log_exposure_step + e.log_mid_gray).max(0.0) as f32;
        // (the inverse keeps OpenColorIO's default step whatever the transform says, as it does)
        let step = if e.inverse { 0.088 } else { e.log_exposure_step as f32 };
        let exposure = e.exposure as f32 * step;
        let (k, o) = if e.inverse {
            let k = (1.0 / (e.contrast * e.gamma)).max(MIN) as f32;
            (k, pivot - pivot * k - exposure)
        } else {
            (contrast, (exposure - pivot) * contrast + pivot)
        };
        return Step::Scale([k; 3], Some([o; 3]));
    }
    let mut exposure = 2f32.powf(e.exposure as f32);
    let mut pivot = pivot;
    if e.style == EcStyle::Video {
        exposure = exposure.powf(VIDEO);
        pivot = pivot.powf(VIDEO);
    }
    match (e.inverse, contrast == 1.0) {
        (false, true) => Step::Scale([exposure; 3], None),
        (true, true) => Step::Scale([1.0 / exposure; 3], None),
        (false, false) => Step::Power(exposure / pivot, contrast, pivot),
        (true, false) => Step::Power(1.0 / pivot, 1.0 / contrast, pivot * (1.0 / exposure)),
    }
}
