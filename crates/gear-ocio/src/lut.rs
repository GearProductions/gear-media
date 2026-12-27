//! 1D LUT helpers: half-float domain lookups and OCIO's "fast" inverse (an inverse 1D LUT becomes
//! a forward LUT sampled from the exact inverse, as OCIO's default optimisation does on the CPU
//! and the GPU).
//!
//! Ported from OpenColorIO 2.5 (`ops/lut1d`), BSD-3-Clause, Copyright Contributors to the
//! OpenColorIO Project.

use crate::ops::{BitDepth, Lut1d, Op};
use anyhow::Result;
use half::f16;
use std::sync::Arc;

/// The two half-float codes bracketing `x` (A nearer zero) and where `x` lies between them, as
/// OCIO's `IndexPair::GetEdgeFloatValues`; magnitudes above 65504 stick to 65504.
pub fn half_edges(x: f32) -> (u16, u16, f32) {
    let x = x.clamp(-65504.0, 65504.0);
    let h = f16::from_f32(x);
    let back = h.to_f32();
    let (a, b) = if back.abs() > x.abs() {
        (h.to_bits() - 1, h.to_bits())
    } else {
        (h.to_bits(), h.to_bits() + 1)
    };
    // the code above 65504 is infinity: stay on 65504
    let b = if b & 0x7fff == 0x7c00 { a } else { b };
    let fa = f16::from_bits(a).to_f32();
    let fb = f16::from_bits(b).to_f32();
    let f = (x - fa) / (fb - fa);
    (a, b, if f.is_nan() { 0.0 } else { f })
}

/// Half code → f32 (NaN as 0, infinities as ±65504, as OCIO's `CreateHalfLut` domain).
pub fn half_value(code: u16) -> f32 {
    let h = f16::from_bits(code);
    if h.is_nan() {
        0.0
    } else if h.is_infinite() {
        if h.is_sign_negative() { -65504.0 } else { 65504.0 }
    } else {
        h.to_f32()
    }
}

/// Per channel preparation of the exact inverse (`Lut1DOpData::initializeFromForward`).
struct Inv {
    /// The LUT made monotonic, negated when decreasing (so increasing).
    tab: Vec<f32>,
    increasing: bool,
    start: usize,
    end: usize,
    neg_start: usize,
    neg_end: usize,
    bisect: f32,
}

fn prepare(lut: &Lut1d, c: usize) -> Inv {
    let n = lut.values.len();
    let mut v: Vec<f32> = lut.values.iter().map(|e| e[c]).collect();
    let (lo, hi) = if lut.half_domain { (0, 15360) } else { (0, n - 1) };
    let increasing = v[lo] < v[hi];
    // flatten reversals
    if !lut.half_domain {
        let mut prev = v[0];
        for x in v.iter_mut().skip(1) {
            if increasing != (*x > prev) {
                *x = prev;
            } else {
                prev = *x;
            }
        }
    } else {
        let mut prev = v[0];
        for x in v.iter_mut().take(31745).skip(1) {
            if increasing != (*x > prev) {
                *x = prev;
            } else {
                prev = *x;
            }
        }
        let inc = !increasing;
        let mut prev = v[0];
        for x in v.iter_mut().take(64513).skip(32768) {
            if inc != (*x > prev) {
                *x = prev;
            } else {
                prev = *x;
            }
        }
    }
    // effective domain without flat ends
    let (mut start, mut end, mut neg_start, mut neg_end) = (0, n - 1, 0, 0);
    if !lut.half_domain {
        while end > 0 && v[end - 1] == v[end] {
            end -= 1;
        }
        while start < end && v[start + 1] == v[0] {
            start += 1;
        }
    } else {
        end = 31743;
        while end > 0 && v[end - 1] == v[31743] {
            end -= 1;
        }
        while start < end && v[start + 1] == v[0] {
            start += 1;
        }
        neg_end = 64511;
        while neg_end > 32768 && v[neg_end - 1] == v[64511] {
            neg_end -= 1;
        }
        neg_start = 32768;
        while neg_start < neg_end && v[neg_start + 1] == v[32768] {
            neg_start += 1;
        }
    }
    let bisect = if lut.half_domain { v[0] } else { 0.0 };
    // increasing tables for the search: negate a decreasing LUT (and the negative half domain)
    let tab = if !lut.half_domain {
        v.iter().map(|&x| if increasing { x } else { -x }).collect()
    } else {
        v.iter()
            .enumerate()
            .map(|(i, &x)| if (i < 32768) == increasing { x } else { -x })
            .collect()
    };
    Inv {
        tab,
        increasing,
        start,
        end,
        neg_start,
        neg_end,
        bisect,
    }
}

/// `FindLutInv` / `FindLutInvHalf`: (index of the bracket start, fraction) of `val` in
/// `tab[start..=end]`.
fn find(tab: &[f32], start: usize, end: usize, flip: f32, val: f32) -> (usize, f32) {
    let cv = (val * flip).max(tab[start]).min(tab[end]);
    // lower_bound over [start, end)
    let s = &tab[start..end];
    let mut lb = start + s.partition_point(|&x| x < cv);
    if lb > start {
        lb -= 1;
    }
    let hb = if lb < end { lb + 1 } else { lb };
    let delta = if tab[hb] > tab[lb] { (cv - tab[lb]) / (tab[hb] - tab[lb]) } else { 0.0 };
    (lb, delta)
}

fn inverse_eval(lut: &Lut1d, p: &Inv, x: f32) -> f32 {
    let flip = if p.increasing { 1.0 } else { -1.0 };
    if !lut.half_domain {
        let (i, d) = find(&p.tab, p.start, p.end, flip, x);
        return (i as f32 + d) * (1.0 / (lut.values.len() - 1) as f32);
    }
    let (i, d) = if p.increasing == (x >= p.bisect) {
        find(&p.tab, p.start, p.end, flip, x)
    } else {
        find(&p.tab, p.neg_start, p.neg_end, -flip, x)
    };
    let base = f16::from_bits(i as u16).to_f32();
    let next = f16::from_bits((i + 1) as u16).to_f32();
    base + d * (next - base)
}

/// Entries for OCIO's lookup domain of `depth` (`Lut1DOpData::MakeLookupDomain`): half codes for
/// float depths, else evenly spaced over [0, 1].
fn domain(depth: BitDepth) -> (bool, Vec<f32>) {
    match depth {
        BitDepth::F16 | BitDepth::F32 => (true, (0..65536u32).map(|i| half_value(i as u16)).collect()),
        d => {
            let n = match d {
                BitDepth::U8 => 256,
                BitDepth::U10 => 1024,
                BitDepth::U14 => 16384,
                BitDepth::U16 => 65536,
                _ => 4096,
            };
            (false, uniform(n))
        }
    }
}

/// The forward LUT OCIO renders an inverse 1D LUT with (`MakeFastLut1DFromInverse`): sampled
/// from the exact inverse over a domain sized by the file's depth (half-float domain when the
/// forward LUT reaches outside [0, 1]).
pub fn fast_inverse(lut: &Lut1d) -> Lut1d {
    let mut depth = match lut.file_depth {
        BitDepth::Unknown | BitDepth::U14 | BitDepth::U32 => BitDepth::U12,
        d => d,
    };
    let extended = lut.values.iter().flatten().any(|&v| !v.is_nan() && !(-1e-5..=1.0 + 1e-5).contains(&v));
    if extended {
        depth = BitDepth::F16;
    }
    let (half_domain, dom) = domain(depth);
    let prep: Vec<Inv> = (0..3).map(|c| prepare(lut, c)).collect();
    let values = dom
        .iter()
        .map(|&x| {
            let mut o = [0.0f32; 3];
            for c in 0..3 {
                o[c] = inverse_eval(lut, &prep[c], x);
            }
            if lut.hue_adjust {
                // the hue rule applies here already: of three equal channels the middle one takes the lowest's
                o[1] = o[0];
            }
            o
        })
        .collect();
    Lut1d {
        values,
        half_domain,
        hue_adjust: lut.hue_adjust,
        interp: lut.interp,
        inverse: false,
        file_depth: BitDepth::F32,
    }
}

/// `n` values evenly spaced over [0, 1], rounded as OCIO rounds them.
fn uniform(n: usize) -> Vec<f32> {
    let step = 1.0 / (n - 1) as f32;
    (0..n).map(|i| i as f32 * step).collect()
}

/// Two half codes no more than one step apart (OCIO's `HalfsDiffer` with a tolerance of 1).
pub(crate) fn same_half(a: u16, b: u16) -> bool {
    // codes in order through zero; infinities and NaNs only match themselves in kind
    let line = |h: u16| if h & 0x8000 != 0 { 0x8000 - h as i32 } else { h as i32 };
    let (x, y) = (f16::from_bits(a), f16::from_bits(b));
    if x.is_nan() || y.is_nan() {
        return x.is_nan() == y.is_nan();
    }
    if x.is_infinite() || y.is_infinite() {
        return x == y;
    }
    (line(a) - line(b)).abs() <= 1
}

/// When the LUT can be undone as it is (it never turns back): where on [0, 1] red starts and stops
/// changing, and red's lowest and highest values.
pub(crate) fn invertible(lut: &Lut1d) -> Option<((f64, f64), (f64, f64))> {
    let red = prepare(lut, 0);
    for c in 0..3 {
        let p = prepare(lut, c);
        for (i, (t, v)) in p.tab.iter().zip(&lut.values).enumerate() {
            let up = if lut.half_domain { (i < 32768) == p.increasing } else { p.increasing };
            if *t != if up { v[c] } else { -v[c] } && !v[c].is_nan() {
                return None;
            }
        }
    }
    let top = (lut.values.len() - 1) as f64;
    let (first, last) = (lut.values[0][0] as f64, lut.values[lut.values.len() - 1][0] as f64);
    let range = if red.increasing { (first, last) } else { (last, first) };
    Some(((red.start as f64 / top, red.end as f64 / top), range))
}

/// The LUT through its exact inverse or forward, value by value.
fn through(lut: &Lut1d, values: &mut [[f32; 3]]) -> Result<()> {
    if lut.inverse {
        let p = [0, 1, 2].map(|c| prepare(lut, c));
        for v in values {
            *v = [0, 1, 2].map(|c| inverse_eval(lut, &p[c], v[c]));
        }
    } else {
        crate::cpu::Processor::unoptimized(&[Op::Lut1d(Arc::new(lut.clone()))])?.apply(values);
    }
    Ok(())
}

/// `a`, then `b`, as one LUT of at least 65536 entries (OCIO's `Lut1DOpData::Compose`).
pub(crate) fn compose(a: &Lut1d, b: &Lut1d) -> Result<Lut1d> {
    resample(a, b, a.values.len())
}

/// [`compose`]; `size` decides whether `a`'s own entries are enough.
fn resample(a: &Lut1d, b: &Lut1d, size: usize) -> Result<Lut1d> {
    if a.inverse && b.inverse {
        // the inverse of (b, then a); OCIO looks at `a`'s size here, not at `b`'s
        let forward = |l: &Lut1d| Lut1d { inverse: false, ..l.clone() };
        return Ok(Lut1d {
            inverse: true,
            ..resample(&forward(b), &forward(a), size)?
        });
    }
    let mut out = if !a.inverse && (a.half_domain || size >= 65536) {
        a.clone()
    } else {
        let (half_domain, domain) = if a.inverse { domain(BitDepth::F16) } else { (false, uniform(65536)) };
        let mut values: Vec<[f32; 3]> = domain.iter().map(|&x| [x; 3]).collect();
        through(a, &mut values)?;
        Lut1d {
            values,
            half_domain,
            hue_adjust: false,
            interp: a.interp,
            inverse: false,
            file_depth: BitDepth::Unknown,
        }
    };
    through(b, &mut out.values)?;
    Ok(out)
}

/// Forward 1D LUT lookup of one channel (linear, inputs clamped to the domain), as OCIO's CPU.
pub fn lookup(lut: &Lut1d, c: usize, x: f32) -> f32 {
    if lut.half_domain {
        let (a, b, f) = half_edges(x);
        let (va, vb) = (lut.values[a as usize][c], lut.values[b as usize][c]);
        return vb + (va - vb) * (1.0 - f);
    }
    let m = (lut.values.len() - 1) as f32;
    let idx = (x * m).clamp(0.0, m);
    let (lo, hi) = (idx.floor() as usize, idx.ceil() as usize);
    let d = hi as f32 - idx;
    let (vl, vh) = (lut.values[lo][c], lut.values[hi][c]);
    vh + (vl - vh) * d
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_brackets() {
        for x in [0.0f32, 1.0, 0.3, -0.3, 1e-6, -1e-6, 65504.0, 70000.0, -70000.0, 2.5e-5] {
            let (a, b, f) = half_edges(x);
            let (fa, fb) = (f16::from_bits(a).to_f32(), f16::from_bits(b).to_f32());
            let y = fa + (fb - fa) * f;
            let want = x.clamp(-65504.0, 65504.0);
            assert!((y - want).abs() <= want.abs() * 1e-6 + 1e-12, "{x}: {fa} {fb} {f} -> {y}");
        }
    }

    #[test]
    fn inverse_of_gamma_lut() {
        let n = 1024;
        let lut = Lut1d {
            values: (0..n).map(|i| [(i as f32 / (n - 1) as f32).powf(2.2); 3]).collect(),
            half_domain: false,
            hue_adjust: false,
            interp: Default::default(),
            inverse: true,
            file_depth: BitDepth::Unknown,
        };
        let inv = fast_inverse(&lut);
        assert_eq!(inv.values.len(), 4096);
        for x in [0.01f32, 0.18, 0.5, 0.9] {
            let y = lookup(&inv, 1, x);
            assert!((y - x.powf(1.0 / 2.2)).abs() < 2e-3, "{x}: {y}");
        }
    }

    /// Merging two LUTs says what is wrong with one, it does not leave it out.
    #[test]
    fn a_bad_lut_is_refused_when_merged() {
        let lut = |n: usize, half_domain: bool| {
            Arc::new(Lut1d {
                values: (0..n).map(|i| [i as f32 * 0.4; 3]).collect(),
                half_domain,
                hue_adjust: false,
                interp: Default::default(),
                inverse: false,
                file_depth: BitDepth::Unknown,
            })
        };
        let good = lut(3, false);
        assert!(compose(&good, &good).is_ok());
        for bad in [lut(1, false), lut(3, true)] {
            assert!(compose(&good, &bad).is_err());
            assert!(crate::build::optimize_cpu(vec![Op::Lut1d(good.clone()), Op::Lut1d(bad.clone())]).is_err());
            assert!(crate::build::optimize_cpu(vec![Op::Lut1d(bad), Op::Lut1d(good.clone())]).is_err());
        }
    }
}
