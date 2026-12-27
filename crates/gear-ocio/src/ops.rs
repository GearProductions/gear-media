//! The operators a colour transform is made of, as OpenColorIO builds them (its `OpData`s):
//! a config's transforms become a flat list of these ([`crate::build`]), which runs on the CPU
//! ([`crate::program`]'s mirror) and on the GPU (the same packed program, `ocio.wgsl`).
//!
//! Parameters are kept in f64 as OCIO keeps them; evaluation is in f32, as OCIO's CPU renderers do.
//! Semantics follow OpenColorIO 2.6 (BSD-3-Clause, Copyright Contributors to the OpenColorIO
//! Project).

use std::sync::Arc;

pub use crate::curve::RgbCurve;
pub use crate::fixed::{Fixed, FixedStyle};
pub use crate::hue::HueCurve;
pub use crate::primary::Primary;
pub use crate::tone::Tone;

#[derive(Clone, Debug)]
pub enum Op {
    Matrix(Matrix),
    Range(Range),
    Log(Log),
    Gamma(Gamma),
    Cdl(Cdl),
    Fixed(Fixed),
    Lut1d(Arc<Lut1d>),
    Lut3d(Arc<Lut3d>),
    RgbCurve(Arc<RgbCurve>),
    ExposureContrast(ExposureContrast),
    Primary(Box<Primary>),
    Tone(Box<Tone>),
    HueCurve(Arc<HueCurve>),
}

/// `out = m * rgba + offset` (row-major 4x4; alpha is not carried, so only the RGB rows and
/// columns matter).
#[derive(Clone, Debug, PartialEq)]
pub struct Matrix {
    pub m: [f64; 16],
    pub offset: [f64; 4],
}

impl Matrix {
    pub const IDENTITY: [f64; 16] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];

    pub fn new(m: [f64; 16], offset: [f64; 4]) -> Matrix {
        Matrix { m, offset }
    }

    pub fn from3(m: [f64; 9]) -> Matrix {
        let mut o = Self::IDENTITY;
        for r in 0..3 {
            o[r * 4..r * 4 + 3].copy_from_slice(&m[r * 3..r * 3 + 3]);
        }
        Matrix { m: o, offset: [0.0; 4] }
    }

    pub fn scale_offset(scale: [f64; 4], offset: [f64; 4]) -> Matrix {
        let mut m = [0.0; 16];
        for i in 0..4 {
            m[i * 5] = scale[i];
        }
        Matrix { m, offset }
    }

    /// Saturation around Rec.709 luma (OCIO's `MatrixTransform::Sat`).
    pub fn saturation(sat: f64) -> Matrix {
        let luma = [0.2126, 0.7152, 0.0722];
        let mut m = [0.0; 9];
        for r in 0..3 {
            for c in 0..3 {
                m[r * 3 + c] = (1.0 - sat) * luma[c] + if r == c { sat } else { 0.0 };
            }
        }
        Matrix::from3(m)
    }

    /// OCIO's test: no offsets, zeros off the diagonal, ones on it within 1e-6.
    pub fn is_identity(&self) -> bool {
        self.offset == [0.0; 4] && (0..16).all(|i| if i % 5 == 0 { (self.m[i] - 1.0).abs() <= 1e-6 } else { self.m[i] == 0.0 })
    }

    pub fn is_diagonal(&self) -> bool {
        (0..16).all(|i| i % 5 == 0 || self.m[i] == 0.0)
    }

    /// OCIO's `cleanUp` after composing: values within a relative 1e-7 of an integer become it,
    /// so products of a matrix and its inverse are exactly the identity.
    fn clean_up(&mut self, offset_scale: f64) {
        let max = self.m.iter().fold(0f64, |a, v| a.max(v.abs()));
        let tol = max.max(1e-4) * 1e-7;
        for v in self.m.iter_mut() {
            if (*v - v.round()).abs() < tol {
                *v = v.round();
            }
        }
        let tol2 = offset_scale.max(1e-4) * 1e-7;
        for v in self.offset.iter_mut() {
            if (*v - v.round()).abs() < tol2 {
                *v = v.round();
            }
        }
    }

    /// `self` after `first`: (self * first)(x) = self(first(x)).
    pub fn after(&self, first: &Matrix) -> Matrix {
        let (a, b) = (&self.m, &first.m);
        let mut m = [0.0; 16];
        for r in 0..4 {
            for c in 0..4 {
                m[r * 4 + c] = (0..4).map(|k| a[r * 4 + k] * b[k * 4 + c]).sum();
            }
        }
        let mut offset = [0.0; 4];
        let mut scale = 0f64;
        for r in 0..4 {
            let o = (0..4).map(|k| a[r * 4 + k] * first.offset[k]).sum::<f64>();
            scale = scale.max(o.abs()).max(self.offset[r].abs());
            offset[r] = o + self.offset[r];
        }
        let mut out = Matrix { m, offset };
        out.clean_up(scale);
        out
    }

    /// The inverse (OCIO inverts the 4x4 in double; a singular matrix is an error).
    pub fn inverse(&self) -> Option<Matrix> {
        let m = invert4(&self.m)?;
        let mut offset = [0.0; 4];
        for r in 0..4 {
            offset[r] = -(0..4).map(|k| m[r * 4 + k] * self.offset[k]).sum::<f64>();
        }
        Some(Matrix { m, offset })
    }
}

/// 4x4 inverse in f64, each step in the order OCIO takes it (Imath's `gjInverse`), so that the
/// last bits are the same.
pub fn invert4(a: &[f64; 16]) -> Option<[f64; 16]> {
    let mut m = *a;
    let mut inv = Matrix::IDENTITY;
    // below the diagonal
    for i in 0..3 {
        let p = (i + 1..4).fold(i, |p, j| if m[j * 4 + i].abs() > m[p * 4 + i].abs() { j } else { p });
        if m[p * 4 + i] == 0.0 {
            return None;
        }
        if p != i {
            for k in 0..4 {
                m.swap(i * 4 + k, p * 4 + k);
                inv.swap(i * 4 + k, p * 4 + k);
            }
        }
        for j in i + 1..4 {
            let f = m[j * 4 + i] / m[i * 4 + i];
            for k in 0..4 {
                m[j * 4 + k] -= f * m[i * 4 + k];
                inv[j * 4 + k] -= f * inv[i * 4 + k];
            }
        }
    }
    // then above it
    for i in (0..4).rev() {
        let d = m[i * 5];
        if d == 0.0 {
            return None;
        }
        for k in 0..4 {
            m[i * 4 + k] /= d;
            inv[i * 4 + k] /= d;
        }
        for j in 0..i {
            let f = m[j * 4 + i];
            for k in 0..4 {
                m[j * 4 + k] -= f * m[i * 4 + k];
                inv[j * 4 + k] -= f * inv[i * 4 + k];
            }
        }
    }
    Some(inv)
}

/// OCIO's Range: maps [min_in, max_in] to [min_out, max_out] and clamps there (a bound left out
/// does not clamp; with only minimums or maximums it is an offset and a clamp). `clamp: false`
/// (CTF `noClamp`) only scales and offsets.
#[derive(Clone, Debug, PartialEq)]
pub struct Range {
    pub min_in: Option<f64>,
    pub max_in: Option<f64>,
    pub min_out: Option<f64>,
    pub max_out: Option<f64>,
    pub clamp: bool,
}

impl Range {
    pub fn new(min_in: Option<f64>, max_in: Option<f64>, min_out: Option<f64>, max_out: Option<f64>) -> Range {
        Range {
            min_in,
            max_in,
            min_out,
            max_out,
            clamp: true,
        }
    }

    /// A clamp to [0, 1].
    pub fn unit() -> Range {
        Range::new(Some(0.0), Some(1.0), Some(0.0), Some(1.0))
    }

    pub fn inverse(&self) -> Range {
        Range {
            min_in: self.min_out,
            max_in: self.max_out,
            min_out: self.min_in,
            max_out: self.max_in,
            clamp: self.clamp,
        }
    }

    /// (scale, offset, low bound, high bound), as RangeOpData computes them.
    pub fn eval_params(&self) -> (f64, f64, Option<f64>, Option<f64>) {
        let (scale, offset) = match (self.min_in, self.max_in, self.min_out, self.max_out) {
            (Some(a), Some(b), Some(c), Some(d)) => {
                let s = (d - c) / (b - a);
                (s, c - s * a)
            }
            // one side only: a clamp (CLF v3 has in == out there), no offset
            _ => (1.0, 0.0),
        };
        if !self.clamp {
            return (scale, offset, None, None);
        }
        (scale, offset, self.min_out, self.max_out)
    }

    pub(crate) fn validate(&self) -> anyhow::Result<()> {
        let far = |a: f64, b: f64| (a - b).abs() > 1e-6;
        let ok = match (self.min_in, self.max_in, self.min_out, self.max_out) {
            (Some(a), Some(b), Some(c), Some(d)) => a <= b && far(a, b) && c <= d,
            (Some(a), None, Some(b), None) | (None, Some(a), None, Some(b)) => self.clamp && !far(a, b),
            _ => false,
        };
        anyhow::ensure!(
            ok,
            "range from {:?}..{:?} to {:?}..{:?}",
            self.min_in,
            self.max_in,
            self.min_out,
            self.max_out
        );
        Ok(())
    }

    pub fn is_identity(&self) -> bool {
        let (s, o, lo, hi) = self.eval_params();
        s == 1.0 && o == 0.0 && lo.is_none() && hi.is_none()
    }

    /// Whether it does more than clamp (OCIO's tolerances).
    pub(crate) fn scales(&self) -> bool {
        let (s, o, _, _) = self.eval_params();
        o.abs() > 1e-6 || if s.abs() < 1e-3 { true } else { (1.0 - 1.0 / s).abs() > 1e-6 }
    }

    /// Whether values in [0, 1] come out as they went in, so that a LUT after it, which clamps
    /// there itself, makes it pointless.
    fn keeps_unit(&self) -> bool {
        self.clamp && !self.scales() && self.min_in.is_none_or(|v| v <= 0.0) && self.max_in.is_none_or(|v| v >= 1.0)
    }

    /// `self`, then `next`, as one range (OCIO's `RangeOpData::compose`). Both clamp.
    fn then(&self, next: &Range) -> Range {
        let ((s1, o1, ..), (s2, o2, ..)) = (self.eval_params(), next.eval_params());
        let flat = |v| Range::new(self.min_in, self.max_in, Some(v), Some(v));
        let mut r = Range::new(self.min_in, self.max_in, next.min_out, next.max_out);
        match (self.min_out, next.min_in) {
            (Some(lo), _) if next.max_in.is_some_and(|hi| lo >= hi) => return flat(next.max_out.unwrap_or(lo)),
            (Some(lo), Some(n)) if lo >= n => r.min_out = Some(lo * s2 + o2),
            (Some(_), Some(n)) => r.min_in = Some((n - o1) / s1),
            (Some(lo), None) => r.min_out = Some(lo),
            (None, n) => r.min_in = n,
        }
        match (self.max_out, next.max_in) {
            (Some(hi), _) if next.min_in.is_some_and(|lo| hi <= lo) => return flat(next.min_out.unwrap_or(hi)),
            (Some(hi), Some(n)) if hi <= n => r.max_out = Some(hi * s2 + o2),
            (Some(_), Some(n)) => r.max_in = Some((n - o1) / s1),
            (Some(hi), None) => r.max_out = Some(hi),
            (None, n) => r.max_in = n,
        }
        r
    }
}

/// OCIO's LogOpData: forward is linear to log,
/// `log_slope * log_base(lin_slope * x + lin_offset) + log_offset`, with a linear segment below
/// `lin_break` for camera logs (LogCameraTransform).
#[derive(Clone, Debug, PartialEq)]
pub struct Log {
    pub base: f64,
    /// Per channel: log side slope, log side offset, lin side slope, lin side offset.
    pub params: [[f64; 4]; 3],
    pub lin_break: Option<[f64; 3]>,
    pub linear_slope: Option<[f64; 3]>,
    pub inverse: bool,
}

impl Log {
    /// Plain log in `base` (LogTransform).
    pub fn plain(base: f64, inverse: bool) -> Log {
        Log {
            base,
            params: [[1.0, 0.0, 1.0, 0.0]; 3],
            lin_break: None,
            linear_slope: None,
            inverse,
        }
    }

    pub fn is_plain(&self) -> bool {
        self.lin_break.is_none() && self.params.iter().all(|p| *p == [1.0, 0.0, 1.0, 0.0])
    }

    pub fn inverted(&self) -> Log {
        Log {
            inverse: !self.inverse,
            ..self.clone()
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GammaStyle {
    /// Negative values clamped to 0.
    Basic,
    /// Applied to |x| with x's sign.
    BasicMirror,
    /// Negative values passed through.
    BasicPassThru,
    /// sRGB-like curve with a linear segment (ExponentWithLinear, negative values linear).
    MonCurve,
    MonCurveMirror,
    /// Version 1 configs' exponent (OCIO's ExponentOp): as `Basic`, but a full precision power on
    /// the CPU, and no clamp when the exponents are 1.
    Exponent,
}

/// OCIO's GammaOpData: per channel (R, G, B, A) gamma and offset (offset for the moncurves only);
/// forward is `x^gamma` (decoding), as ExponentTransform.
#[derive(Clone, Debug, PartialEq)]
pub struct Gamma {
    pub style: GammaStyle,
    pub params: [[f64; 2]; 4],
    pub inverse: bool,
}

impl Gamma {
    fn is_mon_curve(&self) -> bool {
        matches!(self.style, GammaStyle::MonCurve | GammaStyle::MonCurveMirror)
    }

    /// The curve is a straight line. `Basic` still clamps negative values.
    pub fn is_identity(&self) -> bool {
        self.params.iter().all(|p| p[0] == 1.0 && (!self.is_mon_curve() || p[1] == 0.0))
    }

    /// `self`, then `next`, as one power when OCIO merges the two (`GammaOpData::compose`).
    fn then(&self, next: &Gamma) -> Option<Gamma> {
        use GammaStyle::*;
        let style = match (self.style, next.style) {
            (Exponent, Exponent) => Exponent,
            (MonCurve | MonCurveMirror | Exponent, _) | (_, MonCurve | MonCurveMirror | Exponent) => return None,
            (BasicMirror, BasicPassThru) | (BasicPassThru, BasicMirror) => return None,
            (Basic, _) | (_, Basic) => Basic,
            (s, _) => s,
        };
        let exponent = |g: &Gamma, c: usize| if g.inverse { 1.0 / g.params[c][0] } else { g.params[c][0] };
        let mut params = [[0.0; 2]; 4];
        for (c, p) in params.iter_mut().enumerate() {
            let e = exponent(self, c) * exponent(next, c);
            p[0] = if (e - 1.0).abs() < 1e-6 { 1.0 } else { e };
        }
        let inverse = params[..3].iter().all(|p| p[0] < 1.0);
        if inverse {
            params.iter_mut().for_each(|p| p[0] = 1.0 / p[0]);
        }
        Some(Gamma { style, params, inverse })
    }
}

/// ASC CDL: slope, offset, power per channel, then saturation (Rec.709 luma); `clamp` is the v1.2
/// style (results in 0..1), else no clamping (negative values passed through the power).
#[derive(Clone, Debug, PartialEq)]
pub struct Cdl {
    pub slope: [f64; 3],
    pub offset: [f64; 3],
    pub power: [f64; 3],
    pub sat: f64,
    pub clamp: bool,
    pub inverse: bool,
}

impl Cdl {
    pub fn is_identity(&self) -> bool {
        self.slope == [1.0; 3] && self.offset == [0.0; 3] && self.power == [1.0; 3] && self.sat == 1.0
    }

    fn validate(&self) -> anyhow::Result<()> {
        use anyhow::ensure;
        ensure!(self.slope.iter().all(|v| *v >= 0.0), "CDL slope {:?}", self.slope);
        ensure!(self.power.iter().all(|v| *v > 0.0), "CDL power {:?}", self.power);
        ensure!(self.sat >= 0.0, "CDL saturation {}", self.sat);
        let singular = self.sat == 0.0 || self.slope.contains(&0.0);
        ensure!(
            !(self.inverse && self.power == [1.0; 3] && singular),
            "a CDL with slope or saturation 0 has no inverse"
        );
        Ok(())
    }

    /// What a config of major version `version` makes of it.
    pub fn ops(self, version: u32) -> anyhow::Result<Vec<Op>> {
        if version < 2 { self.ocio1() } else { Ok(vec![Op::Cdl(self)]) }
    }

    /// As version 1 configs do it: scale and offset, a power clamped at 0, a saturation matrix.
    fn ocio1(&self) -> anyhow::Result<Vec<Op>> {
        let ([r, g, b], [x, y, z], [i, j, k]) = (self.slope, self.offset, self.power);
        let ops = [
            Op::Matrix(Matrix::scale_offset([r, g, b, 1.0], [x, y, z, 0.0])),
            Op::Gamma(Gamma {
                style: GammaStyle::Exponent,
                params: [[i, 0.0], [j, 0.0], [k, 0.0], [1.0, 0.0]],
                inverse: false,
            }),
            Op::Matrix(Matrix::saturation(self.sat)),
        ];
        if self.inverse { invert_ops(&ops) } else { Ok(ops.into()) }
    }

    /// Without a power, a CDL is matrices and clamps, which merge with their neighbours.
    fn simpler(&self) -> Option<Vec<Op>> {
        if self.power != [1.0; 3] || self.is_identity() {
            return None;
        }
        let ([r, g, b], [x, y, z]) = (self.slope, self.offset);
        let mut ops = vec![Op::Matrix(Matrix::scale_offset([r, g, b, 1.0], [x, y, z, 0.0]))];
        if self.sat != 1.0 {
            if self.clamp {
                ops.push(Op::Range(Range::unit()));
            }
            ops.push(Op::Matrix(Matrix::saturation(self.sat)));
        }
        if self.clamp {
            ops.push(Op::Range(Range::unit()));
        }
        // (a slope of 0 has no inverse: such a CDL stays whole)
        if self.inverse { invert_ops(&ops).ok() } else { Some(ops) }
    }
}

/// A file's bit depth (OCIO keeps a LUT's file output depth: it sizes the fast inverse LUT).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum BitDepth {
    #[default]
    Unknown,
    U8,
    U10,
    U12,
    U14,
    U16,
    U32,
    F16,
    F32,
}

impl BitDepth {
    /// Largest code value (1 for floats).
    pub fn max_value(self) -> f64 {
        match self {
            BitDepth::U8 => 255.0,
            BitDepth::U10 => 1023.0,
            BitDepth::U12 => 4095.0,
            BitDepth::U14 => 16383.0,
            BitDepth::U16 => 65535.0,
            BitDepth::U32 => 4294967295.0,
            _ => 1.0,
        }
    }

    /// CTF / CLF names: 8i 10i 12i 16i 16f 32f.
    pub fn from_ctf(s: &str) -> Option<BitDepth> {
        Some(match s {
            "8i" => BitDepth::U8,
            "10i" => BitDepth::U10,
            "12i" => BitDepth::U12,
            "14i" => BitDepth::U14,
            "16i" => BitDepth::U16,
            "32i" => BitDepth::U32,
            "16f" => BitDepth::F16,
            "32f" => BitDepth::F32,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Interp {
    Nearest,
    #[default]
    Linear,
    Tetrahedral,
    /// "best": tetrahedral for 3D LUTs, linear for 1D.
    Best,
    /// Cubic (1D only in OCIO; treated as linear here, as OCIO's CPU does for 1D LUTs).
    Cubic,
}

/// A 1D LUT, inputs in its domain [0, 1] (a file's domain is a Matrix before it), or indexed by
/// the input's half-float bits (`half_domain`, 65536 entries).
#[derive(Clone, Debug)]
pub struct Lut1d {
    /// RGB per entry.
    pub values: Vec<[f32; 3]>,
    pub half_domain: bool,
    /// ACES "DW3" hue preservation: the LUT applied to max and min, the middle channel set to keep
    /// the hue.
    pub hue_adjust: bool,
    pub interp: Interp,
    pub inverse: bool,
    /// The file's output depth (OCIO sizes the fast inverse LUT from it).
    pub file_depth: BitDepth,
}

impl Lut1d {
    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// The LUT gives back its input: within a step of a half in a half domain, else within 1e-5.
    pub fn is_identity(&self) -> bool {
        let top = (self.values.len() as f32 - 1.0).recip();
        self.values.iter().enumerate().all(|(i, v)| {
            v.iter().all(|&v| {
                if self.half_domain {
                    crate::lut::same_half(i as u16, half::f16::from_f32(v).to_bits())
                } else {
                    // (as OCIO, NaN passes)
                    v.is_nan() || (v - i as f32 * top).abs() <= 1e-5
                }
            })
        })
    }

    /// Same table in each channel (packed once on the GPU).
    pub fn mono(&self) -> bool {
        self.values.iter().all(|v| v[0] == v[1] && v[1] == v[2])
    }
}

/// A 3D LUT of `n`^3 RGB entries, red fastest: `values[(b * n + g) * n + r]`, inputs in [0, 1].
#[derive(Clone, Debug)]
pub struct Lut3d {
    pub n: usize,
    pub values: Vec<[f32; 3]>,
    pub interp: Interp,
    pub inverse: bool,
    pub file_depth: BitDepth,
}

/// A LUT's values as OpenColorIO's processor takes them: NaN as 0, an infinity as the largest number.
/// None when they are that already.
pub(crate) fn finite(values: &[[f32; 3]]) -> Option<Vec<[f32; 3]>> {
    let clean = |v: f32| if v.is_nan() { 0.0 } else { v.clamp(-f32::MAX, f32::MAX) };
    (!values.iter().flatten().all(|v| v.is_finite())).then(|| values.iter().map(|v| v.map(clean)).collect())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EcStyle {
    Linear,
    Video,
    Logarithmic,
}

/// ExposureContrastTransform (static values only).
#[derive(Clone, Debug, PartialEq)]
pub struct ExposureContrast {
    pub style: EcStyle,
    pub exposure: f64,
    pub contrast: f64,
    pub gamma: f64,
    pub pivot: f64,
    pub log_exposure_step: f64,
    pub log_mid_gray: f64,
    pub inverse: bool,
}

pub(crate) enum EcParams {
    Line(f32, Option<f32>),
    Power(f32, f32, f32),
}

/// `ExposureContrastOpCPU.cpp`, without its dynamic values.
pub(crate) fn exposure_contrast(e: &ExposureContrast) -> EcParams {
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
        return EcParams::Line(k, Some(o));
    }
    let mut exposure = 2f32.powf(e.exposure as f32);
    let mut pivot = pivot;
    if e.style == EcStyle::Video {
        exposure = exposure.powf(VIDEO);
        pivot = pivot.powf(VIDEO);
    }
    match (e.inverse, contrast == 1.0) {
        (false, true) => EcParams::Line(exposure, None),
        (true, true) => EcParams::Line(1.0 / exposure, None),
        (false, false) => EcParams::Power(exposure / pivot, contrast, pivot),
        (true, false) => EcParams::Power(1.0 / pivot, 1.0 / contrast, pivot * (1.0 / exposure)),
    }
}

impl Op {
    /// The op in the other direction.
    pub fn inverse(&self) -> anyhow::Result<Op> {
        Ok(match self {
            Op::Matrix(m) => Op::Matrix(m.inverse().ok_or_else(|| anyhow::anyhow!("singular matrix cannot be inverted"))?),
            Op::Range(r) => Op::Range(r.inverse()),
            Op::Log(l) => Op::Log(l.inverted()),
            Op::Gamma(g) => Op::Gamma(Gamma {
                inverse: !g.inverse,
                ..g.clone()
            }),
            Op::Cdl(c) => Op::Cdl(Cdl {
                inverse: !c.inverse,
                ..c.clone()
            }),
            Op::Fixed(f) => Op::Fixed(f.inverse()?),
            Op::Lut1d(l) => Op::Lut1d(Arc::new(Lut1d {
                inverse: !l.inverse,
                ..(**l).clone()
            })),
            Op::Lut3d(l) => Op::Lut3d(Arc::new(Lut3d {
                inverse: !l.inverse,
                ..(**l).clone()
            })),
            Op::RgbCurve(c) => Op::RgbCurve(Arc::new(c.inverted())),
            Op::Primary(p) => Op::Primary(Box::new(Primary {
                inverse: !p.inverse,
                ..(**p).clone()
            })),
            Op::Tone(t) => Op::Tone(Box::new(Tone {
                inverse: !t.inverse,
                ..(**t).clone()
            })),
            Op::HueCurve(c) => Op::HueCurve(Arc::new(c.inverted())),
            Op::ExposureContrast(e) => Op::ExposureContrast(ExposureContrast {
                inverse: !e.inverse,
                ..e.clone()
            }),
        })
    }

    /// Refuses parameters outside what OCIO takes, which would give nonsense.
    pub fn validate(&self) -> anyhow::Result<()> {
        use anyhow::ensure;
        match self {
            Op::Gamma(g) => {
                let (gammas, offsets) = if g.is_mon_curve() {
                    (1.0..=10.0, 0.0..=0.9)
                } else {
                    (0.01..=100.0, 0.0..=0.0)
                };
                for [gamma, offset] in g.params {
                    ensure!(
                        gammas.contains(&gamma) || g.style == GammaStyle::Exponent && !(g.inverse && gamma == 0.0),
                        "exponent {gamma}"
                    );
                    ensure!(offsets.contains(&offset), "exponent offset {offset}");
                }
            }
            Op::Log(l) => {
                ensure!(l.base > 0.0 && l.base != 1.0, "logarithm base {}", l.base);
                ensure!(l.params.iter().all(|p| p[0] != 0.0 && p[2] != 0.0), "logarithm slope 0");
            }
            Op::Range(r) => r.validate()?,
            Op::Cdl(c) => c.validate()?,
            Op::Lut1d(l) => {
                ensure!(l.values.len() > 1, "1D LUT of {} entries", l.values.len());
                // (as OCIO; an inverse one of another length made the viewer's program panic)
                ensure!(
                    !l.half_domain || l.values.len() == 65536,
                    "half-domain 1D LUT of {} entries (65536 expected)",
                    l.values.len()
                );
            }
            Op::Lut3d(l) => ensure!((2..=129).contains(&l.n), "3D LUT of {} entries a side", l.n),
            Op::RgbCurve(c) => c.validate()?,
            Op::Primary(p) => p.validate()?,
            Op::Tone(t) => t.validate()?,
            Op::HueCurve(c) => c.validate()?,
            Op::Matrix(_) | Op::Fixed(_) | Op::ExposureContrast(_) => {}
        }
        Ok(())
    }

    /// Does nothing at all, not even a clamp (removed when lists are optimised).
    pub fn is_identity(&self) -> bool {
        match self {
            Op::Matrix(m) => m.is_identity(),
            Op::Range(r) => r.is_identity(),
            Op::Gamma(g) => g.is_identity() && g.style != GammaStyle::Basic,
            Op::Cdl(c) => c.is_identity() && !c.clamp,
            Op::Lut1d(l) => l.half_domain && l.is_identity(),
            Op::RgbCurve(c) => c.is_identity(),
            Op::Primary(p) => p.is_identity(),
            Op::Tone(t) => t.is_identity(),
            Op::HueCurve(c) => c.is_identity(),
            Op::ExposureContrast(e) => e.exposure == 0.0 && e.contrast == 1.0 && e.gamma == 1.0,
            Op::Log(_) | Op::Fixed(_) | Op::Lut3d(_) => false,
        }
    }

    /// Whether a channel's result depends on the others. As in OCIO, every fixed function counts,
    /// even the per-channel ones.
    pub fn mixes_channels(&self) -> bool {
        match self {
            Op::Matrix(m) => !m.is_diagonal(),
            Op::Cdl(c) => c.sat != 1.0,
            Op::Lut1d(l) => l.hue_adjust,
            Op::Primary(p) => p.mixes_channels(),
            Op::Fixed(_) | Op::Lut3d(_) | Op::HueCurve(_) => true,
            Op::Range(_) | Op::Log(_) | Op::Gamma(_) | Op::RgbCurve(_) | Op::Tone(_) | Op::ExposureContrast(_) => false,
        }
    }

    /// The clamp left of an op that changes nothing else (OCIO's `getIdentityReplacement`), or
    /// the simpler ops doing the same.
    pub(crate) fn simpler(&self) -> Option<Vec<Op>> {
        match self {
            Op::Gamma(g) if g.style == GammaStyle::Basic && g.is_identity() => Some(vec![Op::Range(Range::new(Some(0.0), None, Some(0.0), None))]),
            Op::Cdl(c) if c.clamp && c.is_identity() => Some(vec![Op::Range(Range::unit())]),
            Op::Lut1d(l) if !l.half_domain && l.is_identity() => Some(vec![Op::Range(Range::unit())]),
            Op::Cdl(c) => c.simpler(),
            _ => None,
        }
    }

    /// `self`, then `next`, as a single op (or none) when they merge without loss.
    pub(crate) fn then(&self, next: &Op) -> Option<Vec<Op>> {
        Some(match (self, next) {
            (Op::Matrix(a), Op::Matrix(b)) => {
                let m = b.after(a);
                if m.is_identity() { Vec::new() } else { vec![Op::Matrix(m)] }
            }
            (Op::Gamma(a), Op::Gamma(b)) => vec![Op::Gamma(a.then(b)?)],
            (Op::Range(a), Op::Range(b)) if a.clamp && b.clamp => vec![Op::Range(a.then(b))],
            (Op::Range(a), Op::Lut1d(l)) if a.keeps_unit() && !l.half_domain && !l.inverse => vec![next.clone()],
            (Op::Range(a), Op::Lut3d(l)) if a.keeps_unit() && !l.inverse => vec![next.clone()],
            _ => return None,
        })
    }
}

/// Inverts a whole list (reversed, each op inverted).
pub fn invert_ops(ops: &[Op]) -> anyhow::Result<Vec<Op>> {
    ops.iter().rev().map(Op::inverse).collect()
}
