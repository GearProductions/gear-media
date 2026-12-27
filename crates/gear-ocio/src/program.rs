//! An op list packed for the GPU: one f32 array the view shader's interpreter walks
//! (`ocio_run` in `shaders/ocio.wgsl`), and [`run`], its f32 mirror on the CPU, statement for
//! statement (what the CPU checks against OpenColorIO; the shader is then checked against it).
//!
//! Layout: ops one after the other, each `[code, length, params...]`, a 0 after the last one, then
//! the program's LUT tables (ops point at them by absolute index). Several programs share one
//! buffer ([`Programs`]). Constants are computed as OCIO's CPU renderers compute them.

use crate::ops::{Cdl, EcParams, Gamma, GammaStyle, Interp, Log, Lut1d, Lut3d, Matrix, Op, Range, exposure_contrast};
use anyhow::{Result, bail};
use std::sync::Arc;

pub const END: u32 = 0;
pub const MATRIX: u32 = 1;
pub const RANGE: u32 = 2;
pub const LOG: u32 = 3;
pub const ANTILOG: u32 = 4;
pub const CAMLOG: u32 = 5;
pub const CAMANTILOG: u32 = 6;
pub const GAMMA: u32 = 7;
pub const MONFWD: u32 = 8;
pub const MONREV: u32 = 9;
pub const CDL: u32 = 10;
pub const LUT1D: u32 = 11;
pub const LUT3D: u32 = 12;
pub const FIXED: u32 = 13;
pub const CURVE: u32 = 14;
pub const TONE: u32 = 15;
pub const HUE_CURVE: u32 = 16;
pub const EXPOSURE_CONTRAST: u32 = 17;
pub const PRIMARY: u32 = 18;

/// Stands for "no bound" in a Range (the shader has no infinity literal).
const BIG: f32 = f32::MAX;

/// Programs packed into one buffer.
#[derive(Clone, Debug, Default)]
pub struct Programs {
    pub data: Vec<f32>,
    // Deduplicate LUT tables shared across programs in the same buffer (e.g. A, B, and fused
    // transforms): keyed by the original Arc pointer + inverse flag.
    lut1_cache: Vec<(Arc<Lut1d>, bool, Arc<Lut1d>, usize)>,
    lut3_cache: Vec<(Arc<Lut3d>, bool, Arc<Lut3d>, usize)>,
}

impl Programs {
    /// Appends a program for `ops`; returns where it starts.
    pub fn push(&mut self, ops: &[Op]) -> Result<u32> {
        let start = self.data.len();
        let mut tables: Vec<(usize, Table)> = Vec::new();
        for op in ops {
            self.pack_op(op, &mut tables)?;
        }
        self.data.push(END as f32);
        self.data.push(0.0);
        // tables after the program; each op's data index patched in (reusing any already packed)
        for (slot, t) in tables {
            match t {
                Table::Lut1 { orig, resolved } => {
                    let offset = if let Some(entry) = self
                        .lut1_cache
                        .iter()
                        .find(|(o, inv, _, _)| Arc::ptr_eq(o, &orig) && *inv == orig.inverse)
                    {
                        entry.3
                    } else {
                        let off = self.data.len();
                        if resolved.mono() {
                            self.data.extend(resolved.values.iter().map(|v| v[0]));
                        } else {
                            self.data.extend(resolved.values.iter().flatten());
                        }
                        let inv = orig.inverse;
                        self.lut1_cache.push((orig, inv, resolved, off));
                        off
                    };
                    self.data[slot] = offset as f32;
                }
                Table::Lut3 { orig, resolved } => {
                    let offset = if let Some(entry) = self
                        .lut3_cache
                        .iter()
                        .find(|(o, inv, _, _)| Arc::ptr_eq(o, &orig) && *inv == orig.inverse)
                    {
                        entry.3
                    } else {
                        let off = self.data.len();
                        self.data.extend(resolved.values.iter().flatten());
                        let inv = orig.inverse;
                        self.lut3_cache.push((orig, inv, resolved, off));
                        off
                    };
                    self.data[slot] = offset as f32;
                }
            }
        }
        if self.data.len() >= 1 << 24 {
            bail!("colour transform too large for the GPU program ({} values)", self.data.len());
        }
        Ok(start as u32)
    }

    pub fn single(ops: &[Op]) -> Result<Programs> {
        let mut p = Programs::default();
        p.push(ops)?;
        Ok(p)
    }

    /// Runs the program at `start` on one RGB value.
    pub fn run(&self, start: u32, v: [f32; 3]) -> [f32; 3] {
        run(&self.data, start, v)
    }

    fn pack_op(&mut self, op: &Op, tables: &mut Vec<(usize, Table)>) -> Result<()> {
        match op {
            Op::Matrix(m) => pack_matrix(m, &mut self.data),
            Op::Range(r) => pack_range(r, &mut self.data),
            Op::Log(l) => pack_log(l, &mut self.data),
            Op::Gamma(g) => pack_gamma(g, &mut self.data),
            Op::Cdl(c) => pack_cdl(c, &mut self.data),
            Op::Lut1d(orig) => {
                let resolved = if let Some(entry) = self.lut1_cache.iter().find(|(o, inv, _, _)| Arc::ptr_eq(o, orig) && *inv == orig.inverse) {
                    entry.2.clone()
                } else if orig.inverse {
                    Arc::new(crate::lut::fast_inverse(orig))
                } else {
                    orig.clone()
                };
                let resolved = match crate::ops::finite(&resolved.values) {
                    Some(values) => Arc::new(Lut1d {
                        values,
                        ..(*resolved).clone()
                    }),
                    None => resolved,
                };
                if resolved.values.len() < 2 {
                    bail!("1D LUT with fewer than 2 entries");
                }
                if resolved.half_domain && resolved.values.len() != 65536 {
                    bail!("half-domain 1D LUT of {} entries (65536 expected)", resolved.values.len());
                }
                let ch = if resolved.mono() { 1.0 } else { 3.0 };
                header(
                    &mut self.data,
                    LUT1D,
                    &[
                        resolved.values.len() as f32,
                        resolved.half_domain as u32 as f32,
                        resolved.hue_adjust as u32 as f32,
                        ch,
                        0.0,
                        0.0,
                    ],
                );
                tables.push((
                    self.data.len() - 2,
                    Table::Lut1 {
                        orig: orig.clone(),
                        resolved,
                    },
                ));
            }
            Op::Lut3d(orig) => {
                let resolved = if let Some(entry) = self.lut3_cache.iter().find(|(o, inv, _, _)| Arc::ptr_eq(o, orig) && *inv == orig.inverse) {
                    entry.2.clone()
                } else if orig.inverse {
                    Arc::new(crate::lut3d_inv::fast_inverse(orig))
                } else {
                    orig.clone()
                };
                let resolved = match crate::ops::finite(&resolved.values) {
                    Some(values) => Arc::new(Lut3d {
                        values,
                        ..(*resolved).clone()
                    }),
                    None => resolved,
                };
                if resolved.n < 1 || resolved.values.len() != resolved.n * resolved.n * resolved.n {
                    bail!("3D LUT of {} entries for a size of {}", resolved.values.len(), resolved.n);
                }
                let tetra = matches!(resolved.interp, Interp::Tetrahedral | Interp::Best);
                header(&mut self.data, LUT3D, &[resolved.n as f32, tetra as u32 as f32, 0.0, 0.0]);
                tables.push((
                    self.data.len() - 2,
                    Table::Lut3 {
                        orig: orig.clone(),
                        resolved,
                    },
                ));
            }
            Op::Fixed(f) => {
                let (style, p) = crate::fixed::pack(f)?;
                let mut v = vec![style as f32];
                v.extend(p);
                header(&mut self.data, FIXED, &v);
            }
            Op::RgbCurve(c) => {
                let p = crate::curve::pack(c);
                header(&mut self.data, CURVE, &p);
            }
            Op::Tone(t) => {
                if let Some(p) = t.pack() {
                    header(&mut self.data, TONE, &p);
                }
            }
            Op::HueCurve(c) => {
                if let Some(p) = c.pack() {
                    header(&mut self.data, HUE_CURVE, &p);
                }
            }
            Op::ExposureContrast(e) => {
                // A line passes negatives through. Only the power clamps them.
                let params = match exposure_contrast(e) {
                    EcParams::Line(k, o) => [-1.0, k, o.unwrap_or(0.0)],
                    EcParams::Power(a, e, k) => [e, a, k],
                };
                header(&mut self.data, EXPOSURE_CONTRAST, &params);
            }
            Op::Primary(t) => {
                if let Some(p) = t.pack() {
                    header(&mut self.data, PRIMARY, &p);
                }
            }
        }
        Ok(())
    }
}

enum Table {
    Lut1 { orig: Arc<Lut1d>, resolved: Arc<Lut1d> },
    Lut3 { orig: Arc<Lut3d>, resolved: Arc<Lut3d> },
}

/// The packed form of an op whose constants are all it needs (none for LUTs and fixed functions).
pub(crate) fn constants(op: &Op) -> Option<Vec<f32>> {
    let mut d = Vec::new();
    match op {
        Op::Matrix(m) => pack_matrix(m, &mut d),
        Op::Range(r) => pack_range(r, &mut d),
        Op::Log(l) => pack_log(l, &mut d),
        Op::Gamma(g) => pack_gamma(g, &mut d),
        Op::Cdl(c) => pack_cdl(c, &mut d),
        _ => return None,
    }
    Some(d)
}

fn header(out: &mut Vec<f32>, code: u32, params: &[f32]) {
    out.push(code as f32);
    out.push((params.len() + 2) as f32);
    out.extend_from_slice(params);
}

fn pack_matrix(m: &Matrix, out: &mut Vec<f32>) {
    let mut p = [0f32; 12];
    for r in 0..3 {
        for c in 0..3 {
            p[r * 4 + c] = m.m[r * 4 + c] as f32;
        }
        p[r * 4 + 3] = m.offset[r] as f32;
    }
    header(out, MATRIX, &p);
}

fn pack_range(r: &Range, out: &mut Vec<f32>) {
    let (s, o, lo, hi) = r.eval_params();
    header(
        out,
        RANGE,
        &[s as f32, o as f32, lo.map_or(-BIG, |v| v as f32), hi.map_or(BIG, |v| v as f32)],
    );
}

fn pack_log(l: &Log, out: &mut Vec<f32>) {
    let base = l.base;
    let log2_base_f = (base as f32).log2();
    match (&l.lin_break, l.inverse) {
        (None, false) => {
            let mut p = Vec::new();
            for c in 0..3 {
                let [ls, lo, ms, mo] = l.params[c];
                // LogRenderer for plain log2 / log10 is the same formula with m = 1, b = 0
                let klog = if l.is_plain() && (base == 10.0) {
                    std::f32::consts::LOG10_2
                } else {
                    (ls / log2_base_f as f64) as f32
                };
                p.extend([ms as f32, mo as f32, klog, lo as f32]);
            }
            header(out, LOG, &p);
        }
        (None, true) => {
            let mut p = Vec::new();
            for c in 0..3 {
                let [ls, lo, ms, mo] = l.params[c];
                let kinv = if l.is_plain() && (base == 10.0) {
                    std::f32::consts::LOG2_10
                } else {
                    log2_base_f / ls as f32
                };
                p.extend([lo as f32, kinv, mo as f32, 1.0 / ms as f32]);
            }
            header(out, ANTILOG, &p);
        }
        (Some(brk), inv) => {
            let mut p = Vec::new();
            for c in 0..3 {
                let [ls, lo, ms, mo] = l.params[c];
                // LogUtil: linear slope, log side break, linear offset (f32 as OCIO)
                let lin_slope = match &l.linear_slope {
                    Some(s) => s[c] as f32,
                    None => (ls * ms / ((ms * brk[c] + mo) * base.ln())) as f32,
                };
                let log_break = ((ms * brk[c] + mo) as f32).log2() * (ls as f32 / log2_base_f) + lo as f32;
                let lin_off = log_break - lin_slope * brk[c] as f32;
                if !inv {
                    p.extend([
                        ms as f32,
                        mo as f32,
                        (ls / log2_base_f as f64) as f32,
                        lo as f32,
                        brk[c] as f32,
                        lin_slope,
                        lin_off,
                    ]);
                } else {
                    p.extend([
                        log_break,
                        1.0 / lin_slope,
                        -lin_off,
                        -(lo as f32),
                        log2_base_f / ls as f32,
                        -(mo as f32),
                        1.0 / ms as f32,
                    ]);
                }
            }
            header(out, if inv { CAMANTILOG } else { CAMLOG }, &p);
        }
    }
}

fn pack_gamma(g: &Gamma, out: &mut Vec<f32>) {
    let eps = 1e-6f64;
    match g.style {
        GammaStyle::Basic | GammaStyle::Exponent | GammaStyle::BasicMirror | GammaStyle::BasicPassThru => {
            let variant = match g.style {
                GammaStyle::Basic | GammaStyle::Exponent => 0.0,
                GammaStyle::BasicMirror => 1.0,
                _ => 2.0,
            };
            let e = |c: usize| {
                if g.inverse {
                    (1.0 / g.params[c][0]) as f32
                } else {
                    g.params[c][0] as f32
                }
            };
            header(out, GAMMA, &[variant, e(0), e(1), e(2)]);
        }
        GammaStyle::MonCurve | GammaStyle::MonCurveMirror => {
            let mirror = (g.style == GammaStyle::MonCurveMirror) as u32 as f32;
            let mut p = vec![mirror];
            for c in 0..3 {
                let gamma = g.params[c][0].max(1.0 + eps);
                let offset = g.params[c][1].max(eps);
                if !g.inverse {
                    let a = (gamma - 1.0) / offset;
                    let b = offset * gamma / ((gamma - 1.0) * (1.0 + offset));
                    p.extend([
                        (1.0 / (1.0 + offset)) as f32,
                        (offset / (1.0 + offset)) as f32,
                        gamma as f32,
                        (offset / (gamma - 1.0)) as f32,
                        (a * b.powf(gamma)) as f32,
                    ]);
                } else {
                    let a = (gamma - 1.0) / offset;
                    let b = (1.0 + offset) / gamma;
                    let brk = (offset * gamma / ((gamma - 1.0) * (1.0 + offset))).powf(gamma);
                    p.extend([
                        (1.0 / gamma) as f32,
                        (1.0 + offset) as f32,
                        offset as f32,
                        brk as f32,
                        (a.powf(gamma - 1.0) * b.powf(gamma)) as f32,
                    ]);
                }
            }
            header(out, if g.inverse { MONREV } else { MONFWD }, &p);
        }
    }
}

fn pack_cdl(c: &Cdl, out: &mut Vec<f32>) {
    const RCP_MIN: f32 = 1e-2;
    let rcp = |x: f32| 1.0 / x.max(RCP_MIN);
    let mut p = Vec::new();
    if c.inverse {
        p.extend(c.slope.map(|s| rcp(s as f32)));
        p.extend(c.offset.map(|o| -(o as f32)));
        p.extend(c.power.map(|s| rcp(s as f32)));
        p.push(rcp(c.sat as f32));
    } else {
        p.extend(c.slope.map(|s| s as f32));
        p.extend(c.offset.map(|o| o as f32));
        p.extend(c.power.map(|s| s as f32));
        p.push(c.sat as f32);
    }
    p.push(c.inverse as u32 as f32);
    p.push(c.clamp as u32 as f32);
    header(out, CDL, &p);
}

// ---------------------------------------------------------------- the f32 mirror of ocio.wgsl

#[inline]
fn lerp_ab(b: f32, a: f32, t: f32) -> f32 {
    // OCIO's lerpf(a, b, t) = a + t * (b - a), called as lerpf(high, low, delta)
    b + t * (a - b)
}

fn half_bits_trunc(x: f32) -> u32 {
    // half code of |x| rounded toward zero, with x's sign (|x| <= 65504)
    let a = x.abs();
    let s = if x.is_sign_negative() { 0x8000 } else { 0 };
    if a < 6.103_515_6e-5 {
        // subnormal halfs: steps of 2^-24
        return s | ((a * 16_777_216.0) as u32).min(1023);
    }
    let bits = a.to_bits();
    let e = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let m = (bits >> 13) & 0x3ff;
    s | ((e as u32) << 10) | m
}

fn half_to_f32(h: u32) -> f32 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = (h >> 10) & 0x1f;
    let m = (h & 0x3ff) as f32;
    if e == 0 {
        return s * m * (1.0 / 16_777_216.0);
    }
    s * (1.0 + m / 1024.0) * f32::powi(2.0, e as i32 - 15)
}

/// The bracketing half codes and fraction (OCIO's `GetEdgeFloatValues`), computed from the bits
/// so that the GPU, which may flush half subnormals, does the same.
pub fn half_index(x: f32) -> (u32, u32, f32) {
    if x.is_nan() {
        // OCIO: half NaN 0x7e00 and the next code, fraction 0
        return (0x7e00, 0x7e01, 0.0);
    }
    let x = x.clamp(-65504.0, 65504.0);
    let a = half_bits_trunc(x);
    let fa = half_to_f32(a);
    // 65504 is the last finite code: stay there
    let b = if a & 0x7fff == 0x7bff { a } else { a + 1 };
    let fb = half_to_f32(b);
    let f = if b == a { 0.0 } else { (x - fa) / (fb - fa) };
    (a, b, f)
}

pub(crate) fn order3(v: [f32; 3]) -> (usize, usize, usize) {
    // indices of min, mid, max (GamutMapUtils::Order3)
    let (r, g, b) = (v[0], v[1], v[2]);
    if r > g {
        if g > b {
            (2, 1, 0)
        } else if r > b {
            (1, 2, 0)
        } else {
            (1, 0, 2)
        }
    } else if g > b {
        if r > b { (2, 0, 1) } else { (0, 2, 1) }
    } else {
        (0, 1, 2)
    }
}

fn lut1d(d: &[f32], p: usize, v: [f32; 3]) -> [f32; 3] {
    let n = d[p] as usize;
    let half = d[p + 1] != 0.0;
    let hue = d[p + 2] != 0.0;
    let ch = d[p + 3] as usize;
    let base = d[p + 4] as usize;
    let at = |i: usize, c: usize| if ch == 1 { d[base + i] } else { d[base + i * 3 + c] };
    let mut o = [0.0f32; 3];
    for c in 0..3 {
        o[c] = if half {
            let (a, b, f) = half_index(v[c]);
            lerp_ab(at(b as usize, c), at(a as usize, c), 1.0 - f)
        } else {
            let m = (n - 1) as f32;
            let idx = (v[c] * m).max(0.0).min(m);
            let lo = idx.floor();
            let hi = idx.ceil();
            lerp_ab(at(hi as usize, c), at(lo as usize, c), hi - idx)
        };
    }
    if hue {
        let (mn, md, mx) = order3(v);
        let chroma = v[mx] - v[mn];
        let factor = if chroma == 0.0 { 0.0 } else { (v[md] - v[mn]) / chroma };
        o[md] = factor * (o[mx] - o[mn]) + o[mn];
    }
    o
}

fn lut3d(d: &[f32], p: usize, v: [f32; 3]) -> [f32; 3] {
    let n = d[p] as usize;
    let tetra = d[p + 1] != 0.0;
    let base = d[p + 2] as usize;
    let m = (n - 1) as f32;
    let idx = v.map(|x| (x * m).max(0.0).min(m));
    let lo = idx.map(|x| x.floor() as usize);
    let hi = idx.map(|x| x.ceil() as usize);
    let f = [idx[0] - lo[0] as f32, idx[1] - lo[1] as f32, idx[2] - lo[2] as f32];
    let at = |r: usize, g: usize, b: usize| -> [f32; 3] {
        let i = base + ((b * n + g) * n + r) * 3;
        [d[i], d[i + 1], d[i + 2]]
    };
    let mut o = [0.0f32; 3];
    if tetra {
        let (fx, fy, fz) = (f[0], f[1], f[2]);
        let c000 = at(lo[0], lo[1], lo[2]);
        let c111 = at(hi[0], hi[1], hi[2]);
        // the tetrahedron by the order of the fractions (OCIO's Lut3DTetrahedralRenderer)
        let (w, c1, c2) = if fx > fy {
            if fy > fz {
                ([1.0 - fx, fx - fy, fy - fz, fz], at(hi[0], lo[1], lo[2]), at(hi[0], hi[1], lo[2]))
            } else if fx > fz {
                ([1.0 - fx, fx - fz, fz - fy, fy], at(hi[0], lo[1], lo[2]), at(hi[0], lo[1], hi[2]))
            } else {
                ([1.0 - fz, fz - fx, fx - fy, fy], at(lo[0], lo[1], hi[2]), at(hi[0], lo[1], hi[2]))
            }
        } else if fz > fy {
            ([1.0 - fz, fz - fy, fy - fx, fx], at(lo[0], lo[1], hi[2]), at(lo[0], hi[1], hi[2]))
        } else if fz > fx {
            ([1.0 - fy, fy - fz, fz - fx, fx], at(lo[0], hi[1], lo[2]), at(lo[0], hi[1], hi[2]))
        } else {
            ([1.0 - fy, fy - fx, fx - fz, fz], at(lo[0], hi[1], lo[2]), at(hi[0], hi[1], lo[2]))
        };
        for c in 0..3 {
            o[c] = w[0] * c000[c] + w[1] * c1[c] + w[2] * c2[c] + w[3] * c111[c];
        }
    } else {
        // trilinear: along red, then green, then blue
        let lr = |g: usize, b: usize| -> [f32; 3] {
            let (a, z) = (at(lo[0], g, b), at(hi[0], g, b));
            [a[0] + (z[0] - a[0]) * f[0], a[1] + (z[1] - a[1]) * f[0], a[2] + (z[2] - a[2]) * f[0]]
        };
        let lg = |b: usize| -> [f32; 3] {
            let (a, z) = (lr(lo[1], b), lr(hi[1], b));
            [a[0] + (z[0] - a[0]) * f[1], a[1] + (z[1] - a[1]) * f[1], a[2] + (z[2] - a[2]) * f[1]]
        };
        let (a, z) = (lg(lo[2]), lg(hi[2]));
        for c in 0..3 {
            o[c] = a[c] + (z[c] - a[c]) * f[2];
        }
    }
    o
}

fn cdl(d: &[f32], p: usize, v: [f32; 3]) -> [f32; 3] {
    let slope = [d[p], d[p + 1], d[p + 2]];
    let offset = [d[p + 3], d[p + 4], d[p + 5]];
    let power = [d[p + 6], d[p + 7], d[p + 8]];
    let sat = d[p + 9];
    let rev = d[p + 10] != 0.0;
    let clamp = d[p + 11] != 0.0;
    let clamp01 = |v: [f32; 3]| if clamp { v.map(|x| x.clamp(0.0, 1.0)) } else { v };
    let pow = |v: [f32; 3]| -> [f32; 3] {
        let mut o = v;
        for c in 0..3 {
            o[c] = if clamp {
                v[c].clamp(0.0, 1.0).powf(power[c])
            } else if v[c] < 0.0 {
                v[c]
            } else {
                v[c].powf(power[c])
            };
        }
        o
    };
    let saturate = |v: [f32; 3]| -> [f32; 3] {
        let luma = v[0] * 0.2126 + v[1] * 0.7152 + v[2] * 0.0722;
        v.map(|x| luma + sat * (x - luma))
    };
    if !rev {
        let mut o = [0.0; 3];
        for c in 0..3 {
            o[c] = v[c] * slope[c] + offset[c];
        }
        clamp01(saturate(pow(o)))
    } else {
        let o = pow(saturate(clamp01(v)));
        let mut r = [0.0; 3];
        for c in 0..3 {
            r[c] = (o[c] + offset[c]) * slope[c];
        }
        clamp01(r)
    }
}

/// Runs the program at `start` (f32, as the shader).
pub fn run(d: &[f32], start: u32, mut v: [f32; 3]) -> [f32; 3] {
    let mut pc = start as usize;
    loop {
        let code = d[pc] as u32;
        let p = pc + 2;
        match code {
            END => break,
            MATRIX => {
                let row = |r: usize| d[p + r * 4] * v[0] + d[p + r * 4 + 1] * v[1] + d[p + r * 4 + 2] * v[2] + d[p + r * 4 + 3];
                v = [row(0), row(1), row(2)];
            }
            RANGE => {
                let (s, o, lo, hi) = (d[p], d[p + 1], d[p + 2], d[p + 3]);
                v = v.map(|x| (x * s + o).max(lo).min(hi));
            }
            LOG => {
                for c in 0..3 {
                    let q = p + c * 4;
                    let t = (v[c] * d[q] + d[q + 1]).max(f32::MIN_POSITIVE);
                    v[c] = t.log2() * d[q + 2] + d[q + 3];
                }
            }
            ANTILOG => {
                for c in 0..3 {
                    let q = p + c * 4;
                    v[c] = (((v[c] - d[q]) * d[q + 1]).exp2() - d[q + 2]) * d[q + 3];
                }
            }
            CAMLOG => {
                for c in 0..3 {
                    let q = p + c * 7;
                    v[c] = if v[c] < d[q + 4] {
                        d[q + 5] * v[c] + d[q + 6]
                    } else {
                        (v[c] * d[q] + d[q + 1]).max(f32::MIN_POSITIVE).log2() * d[q + 2] + d[q + 3]
                    };
                }
            }
            CAMANTILOG => {
                for c in 0..3 {
                    let q = p + c * 7;
                    v[c] = if v[c] < d[q] {
                        d[q + 1] * (v[c] + d[q + 2])
                    } else {
                        (((v[c] + d[q + 3]) * d[q + 4]).exp2() + d[q + 5]) * d[q + 6]
                    };
                }
            }
            GAMMA => {
                let variant = d[p] as u32;
                for c in 0..3 {
                    let g = d[p + 1 + c];
                    v[c] = match variant {
                        0 => v[c].max(0.0).powf(g),
                        1 => v[c].abs().powf(g).copysign(v[c]),
                        _ => {
                            if v[c] > 0.0 {
                                v[c].powf(g)
                            } else {
                                v[c]
                            }
                        }
                    };
                }
            }
            MONFWD => {
                let mirror = d[p] != 0.0;
                for c in 0..3 {
                    let q = p + 1 + c * 5;
                    let (scale, off, gamma, brk, slope) = (d[q], d[q + 1], d[q + 2], d[q + 3], d[q + 4]);
                    let x = if mirror { v[c].abs() } else { v[c] };
                    let y = if x <= brk { x * slope } else { (x * scale + off).powf(gamma) };
                    v[c] = if mirror { y.copysign(v[c]) } else { y };
                }
            }
            MONREV => {
                let mirror = d[p] != 0.0;
                for c in 0..3 {
                    let q = p + 1 + c * 5;
                    let (gamma, scale, off, brk, slope) = (d[q], d[q + 1], d[q + 2], d[q + 3], d[q + 4]);
                    let x = if mirror { v[c].abs() } else { v[c] };
                    let y = if x <= brk { x * slope } else { x.powf(gamma) * scale - off };
                    v[c] = if mirror { y.copysign(v[c]) } else { y };
                }
            }
            CDL => v = cdl(d, p, v),
            LUT1D => v = lut1d(d, p, v),
            LUT3D => v = lut3d(d, p, v),
            FIXED => {
                let len = d[pc + 1] as usize;
                v = crate::fixed::eval(d[p] as u32, &d[p + 1..pc + len], v);
            }
            CURVE => {
                let len = d[pc + 1] as usize;
                v = crate::curve::eval(&d[p..pc + len], v);
            }
            TONE => v = crate::tone::eval(&d[p..], v),
            HUE_CURVE => v = crate::hue::eval(&d[p..], v),
            EXPOSURE_CONTRAST => {
                let (e, a, k) = (d[p], d[p + 1], d[p + 2]);
                v = if e < 0.0 {
                    v.map(|x| x * a + k)
                } else {
                    v.map(|x| (x * a).max(0.0).powf(e) * k)
                };
            }
            PRIMARY => v = crate::primary::eval(&d[p..], v),
            _ => break,
        }
        pc += d[pc + 1] as usize;
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::*;

    #[test]
    fn half_index_matches_ocio_edges() {
        for x in [
            0.0f32, 1.0, 0.3, -0.3, 1e-6, -1e-6, 3e-5, 65504.0, 70000.0, -70000.0, 1234.5, 6.1e-5, 6.2e-5,
        ] {
            let (a, b, f) = half_index(x);
            let (ea, eb, ef) = crate::lut::half_edges(x);
            assert_eq!((a as u16, b as u16), (ea, eb), "{x}");
            assert!((f - ef).abs() < 1e-6, "{x}: {f} {ef}");
        }
    }

    #[test]
    fn simple_ops() {
        let ops = vec![
            Op::Matrix(Matrix::scale_offset([2.0, 2.0, 2.0, 1.0], [0.1, 0.0, 0.0, 0.0])),
            Op::Range(Range::new(Some(0.0), None, Some(0.0), None)),
            Op::Log(Log::plain(2.0, false)),
            Op::Log(Log::plain(2.0, true)),
        ];
        let p = Programs::single(&ops).unwrap();
        let o = p.run(0, [0.5, -1.0, 0.25]);
        assert!((o[0] - 1.1).abs() < 1e-6 && o[1] < 1e-30 && (o[2] - 0.5).abs() < 1e-6, "{o:?}");
    }

    #[test]
    fn deduplicates_shared_luts_across_programs() {
        let n = 17usize;
        let mut vals3 = Vec::with_capacity(n * n * n);
        for b in 0..n {
            for g in 0..n {
                for r in 0..n {
                    vals3.push([
                        r as f32 / (n - 1) as f32,
                        (g as f32 / (n - 1) as f32).powf(0.8),
                        b as f32 / (n - 1) as f32,
                    ]);
                }
            }
        }
        let l3 = Arc::new(Lut3d {
            n,
            values: vals3,
            interp: Interp::Tetrahedral,
            inverse: false,
            file_depth: BitDepth::F32,
        });
        let l1 = Arc::new(Lut1d {
            values: (0..256).map(|i| [i as f32 / 255.0; 3]).collect(),
            half_domain: false,
            hue_adjust: false,
            interp: Interp::Linear,
            inverse: false,
            file_depth: BitDepth::F32,
        });
        let ops = vec![Op::Lut1d(l1.clone()), Op::Lut3d(l3.clone())];
        let mut p = Programs::default();
        let a = p.push(&ops).unwrap();
        let len_after_one = p.data.len();
        let b = p.push(&ops).unwrap();
        // Second program must only add op headers + END, not duplicate the 1D/3D LUT tables.
        assert!(
            p.data.len() - len_after_one < 64,
            "LUTs were duplicated: {} -> {}",
            len_after_one,
            p.data.len()
        );
        let sample = [0.23, 0.61, 0.87];
        assert_eq!(p.run(a, sample), p.run(b, sample));
    }
}

/// The interpreter's WGSL (`ocio_run(start, rgb)` and what it calls). The including shader
/// declares `OP: array<f32>` (read-only storage) holding [`Programs::data`].
pub const WGSL: &str = concat!(
    include_str!("shaders/ocio.wgsl"),
    "\n",
    include_str!("shaders/fixed.wgsl"),
    "\n",
    include_str!("shaders/curve.wgsl"),
    "\n",
    include_str!("shaders/tone.wgsl"),
    "\n",
    include_str!("shaders/hue.wgsl")
);

#[cfg(test)]
mod wgsl_tests {
    #[test]
    fn interpreter_validates() {
        let src = format!(
            "@group(0) @binding(0) var<storage, read> OP: array<f32>;\n@group(0) @binding(1) var<storage, read_write> IO: array<vec4<f32>>;\n{}\n@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {{ IO[id.x] = vec4<f32>(ocio_run(0u, IO[id.x].rgb), 1.0); }}",
            super::WGSL
        );
        let m = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&m)
            .unwrap_or_else(|e| panic!("{e:?}"));
    }
}
