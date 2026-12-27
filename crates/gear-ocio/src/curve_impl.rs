//! The RGB curve's parameter block (knots and quadratic coefficients fitted as OCIO fits them) and
//! the f32 mirror of `shaders/curve.wgsl`.
//!
//! Ported from OpenColorIO 2.5 (`ops/gradingrgbcurve`: `GradingBSplineCurve.cpp`,
//! `GradingRGBCurveOpCPU.cpp`), BSD-3-Clause, Copyright Contributors to the OpenColorIO Project.

use crate::curve::{BSpline, GradingStyle, RgbCurve};
use anyhow::{Result, bail};

// Block: [0] lin-to-log around the curves (0 / 1), [1] inverse (0 / 1), then per curve (red,
// green, blue, master) the knots' offset and count and the coefficients' offset and segment
// count (offsets from the start of the block; no segments: identity), then the data: per curve
// its knots, then its A, B and C coefficients (one of each per segment).
const FLAGS: usize = 2;
const CURVE: usize = 4;

/// OCIO's estimate of the slopes from the control points.
pub fn estimate_slopes(pts: &[[f32; 2]]) -> Vec<f32> {
    let n = pts.len();
    let mut sec_slope = Vec::with_capacity(n);
    let mut sec_len = Vec::with_capacity(n);
    for i in 0..n - 1 {
        let dx = pts[i + 1][0] - pts[i][0];
        let dy = pts[i + 1][1] - pts[i][1];
        sec_slope.push(dy / dx);
        sec_len.push((dx * dx + dy * dy).sqrt());
    }
    if n == 2 {
        return vec![sec_slope[0], sec_slope[0]];
    }
    let mut i = 0;
    loop {
        let mut j = i;
        let mut dl = sec_len[i];
        while j < n - 2 && (sec_slope[j + 1] - sec_slope[j]).abs() < 1e-6 {
            dl += sec_len[j + 1];
            j += 1;
        }
        for k in i..=j {
            sec_len[k] = dl;
        }
        if j >= n - 3 {
            break;
        }
        i = j + 1;
    }
    let mut slopes = vec![0.0f32];
    for k in 1..n - 1 {
        slopes.push((sec_len[k] * sec_slope[k] + sec_len[k - 1] * sec_slope[k - 1]) / (sec_len[k] + sec_len[k - 1]));
    }
    slopes.push((0.5 * (3.0 * sec_slope[n - 2] - slopes[n - 2])).max(0.01));
    slopes[0] = (0.5 * (3.0 * sec_slope[0] - slopes[1])).max(0.01);
    slopes
}

pub struct Fit {
    knots: Vec<f32>,
    a: Vec<f32>,
    b: Vec<f32>,
    c: Vec<f32>,
}

// Where OCIO's FitRGBSpline puts the knot between two control points
fn rgb_knot([p0, p1]: [[f32; 2]; 2], [m0, m1]: [f32; 2]) -> f32 {
    let dx = p1[0] - p0[0];
    let secant = (p1[1] - p0[1]) / dx;
    let (aa, bb) = (m0 - secant, m1 - secant);
    if aa * bb >= 0.0 {
        (p0[0] + p1[0]) * 0.5
    } else if aa.abs() > bb.abs() {
        p1[0] + aa * dx / (m1 - m0)
    } else {
        p0[0] + bb * dx / (m1 - m0)
    }
}

/// One quadratic segment between two control points where that fits, else two that meet at `knot`.
/// `single`: whether one does, from how far twice the secant is from the sum of the slopes.
pub fn fit(pts: &[[f32; 2]], slopes: &[f32], single: fn(f32) -> bool, knot: fn([[f32; 2]; 2], [f32; 2]) -> f32) -> Fit {
    let mut f = Fit {
        knots: vec![pts[0][0]],
        a: vec![],
        b: vec![],
        c: vec![],
    };
    for i in 0..pts.len() - 1 {
        let (xi, xi1, yi, yi1) = (pts[i][0], pts[i + 1][0], pts[i][1], pts[i + 1][1]);
        let dx = xi1 - xi;
        let secant = (yi1 - yi) / dx;
        if single(((slopes[i] + slopes[i + 1]) - 2.0 * secant).abs()) {
            f.c.push(yi);
            f.b.push(slopes[i]);
            f.a.push(0.5 * (slopes[i + 1] - slopes[i]) / dx);
        } else {
            let ksi = knot([pts[i], pts[i + 1]], [slopes[i], slopes[i + 1]]);
            let s_bar = (2.0 * secant - slopes[i + 1]) + (slopes[i + 1] - slopes[i]) * (ksi - xi) / dx;
            let eta = (s_bar - slopes[i]) / (ksi - xi);
            f.c.push(yi);
            f.b.push(slopes[i]);
            f.a.push(0.5 * eta);
            f.c.push(yi + slopes[i] * (ksi - xi) + 0.5 * eta * (ksi - xi) * (ksi - xi));
            f.b.push(s_bar);
            f.a.push(0.5 * (slopes[i + 1] - s_bar) / (xi1 - ksi));
            f.knots.push(ksi);
        }
        f.knots.push(xi1);
    }
    f
}

// OCIO's AdjustRGBSlopes: keeps the middle slope of a split segment from going negative
fn adjust(pts: &[[f32; 2]], slopes: &mut [f32], knots: &[f32]) -> bool {
    let mut done = false;
    let mut i = 0;
    for &ksi in knots {
        if i + 1 >= pts.len() {
            break;
        }
        if pts[i][0] != ksi {
            let (xi, xi1, yi, yi1) = (pts[i][0], pts[i + 1][0], pts[i][1], pts[i + 1][1]);
            let s_bar = (2.0 * (yi1 - yi) - (ksi - xi) * slopes[i] - (xi1 - ksi) * slopes[i + 1]) / (xi1 - xi);
            if s_bar < 0.0 {
                done = true;
                let secant = (yi1 - yi) / (xi1 - xi);
                let blend = ((ksi - xi) * slopes[i] + (xi1 - ksi) * slopes[i + 1]) / (xi1 - xi);
                let mut aim = 0.01 * 0.5 * (slopes[i] + slopes[i + 1]);
                if aim > secant {
                    aim = secant;
                }
                let k = (2.0 * secant - aim) / blend;
                slopes[i] *= k;
                slopes[i + 1] *= k;
            }
            i += 1;
        }
    }
    done
}

pub fn user_slopes(s: &BSpline) -> Option<&[f32]> {
    (s.slopes.len() == s.points.len() && s.slopes.iter().any(|&v| v != 0.0)).then_some(&s.slopes[..])
}

pub fn is_identity(s: &BSpline) -> bool {
    s.points.len() < 2 || (s.points.iter().all(|p| p[0] == p[1]) && user_slopes(s).is_none())
}

fn fit_rgb(s: &BSpline) -> Option<Fit> {
    if is_identity(s) {
        return None;
    }
    let fit = |slopes: &[f32]| fit(&s.points, slopes, |d| d < 1e-6, rgb_knot);
    let mut slopes = user_slopes(s).map(<[f32]>::to_vec).unwrap_or_else(|| estimate_slopes(&s.points));
    let f = fit(&slopes);
    Some(if adjust(&s.points, &mut slopes, &f.knots) { fit(&slopes) } else { f })
}

/// The parameter block the shader's `ocio_rgb_curve` reads.
pub fn pack(c: &RgbCurve) -> Vec<f32> {
    // (OCIO bypasses the op when it changes nothing, lin-to-log included)
    let lin = c.style == GradingStyle::Linear && !c.bypass_lin_to_log && !c.is_identity();
    pack_fits([lin, c.inverse], &c.curves.each_ref().map(fit_rgb))
}

/// A block of any number of curves (None: identity).
pub fn pack_fits(flags: [bool; FLAGS], fits: &[Option<Fit>]) -> Vec<f32> {
    let mut block: Vec<f32> = flags.iter().map(|f| *f as u32 as f32).collect();
    block.resize(FLAGS + CURVE * fits.len(), 0.0);
    for (k, f) in fits.iter().enumerate() {
        let Some(f) = f else { continue };
        let knots = block.len();
        block.extend_from_slice(&f.knots);
        let coefs = block.len();
        for c in [&f.a, &f.b, &f.c] {
            block.extend_from_slice(c);
        }
        let place = [knots, f.knots.len(), coefs, f.a.len()].map(|v| v as f32);
        block[FLAGS + k * CURVE..][..CURVE].copy_from_slice(&place);
    }
    block
}

/// Refuses a block of more knots than OCIO takes (120 for all its curves together).
pub fn check_size(block: &[f32], curves: usize) -> Result<()> {
    let count = |at: usize| (0..curves).map(|k| block[FLAGS + k * CURVE + at] as usize).sum::<usize>();
    if count(1) > 120 || count(3) > 120 {
        bail!("grading curves: too many control points");
    }
    Ok(())
}

// ---- f32 mirror of shaders/curve.wgsl

pub const XBRK: f32 = 0.0041318374739483946;
pub const SHIFT: f32 = -0.000157849851665374;
pub const LOG_M: f32 = 1.0 / (0.18 + SHIFT);
pub const GAIN: f32 = 363.034608563;
pub const OFFS: f32 = -7.0;
pub const YBRK: f32 = -5.5;

pub fn lin_to_log(x: f32, log2: fn(f32) -> f32) -> f32 {
    if x > XBRK { log2((x + SHIFT) * LOG_M) } else { x * GAIN + OFFS }
}

pub fn log_to_lin(y: f32, exp2: fn(f32) -> f32) -> f32 {
    if y > YBRK {
        exp2(y) * (0.18 + SHIFT) - SHIFT
    } else {
        (y - OFFS) * (1.0 / GAIN)
    }
}

/// Curve `k` at `x`, or `identity` when it has no knots.
#[inline(always)]
pub fn eval_curve(p: &[f32], k: usize, x: f32, identity: f32) -> f32 {
    let h = FLAGS + k * CURVE;
    let sets = p[h + 3] as usize;
    if sets == 0 {
        return identity;
    }
    let (ko, kc, co) = (p[h] as usize, p[h + 1] as usize, p[h + 2] as usize);
    let kn_start = p[ko];
    let kn_end = p[ko + kc - 1];
    if x <= kn_start {
        return (x - kn_start) * p[co + sets] + p[co + sets * 2];
    }
    if x >= kn_end {
        let (a, b, c) = (p[co + sets - 1], p[co + sets * 2 - 1], p[co + sets * 3 - 1]);
        let t = kn_end - p[ko + kc - 2];
        let slope = 2.0 * a * t + b;
        let offs = (a * t + b) * t + c;
        return (x - kn_end) * slope + offs;
    }
    let mut i = 0;
    while i < kc - 2 {
        if x < p[ko + i + 1] {
            break;
        }
        i += 1;
    }
    let t = x - p[ko + i];
    (p[co + i] * t + p[co + sets + i]) * t + p[co + sets * 2 + i]
}

/// The inverse of curve `k` at `y` (the curve is monotonic).
#[inline(always)]
pub fn eval_curve_rev(p: &[f32], k: usize, y: f32) -> f32 {
    let h = FLAGS + k * CURVE;
    let sets = p[h + 3] as usize;
    if sets == 0 {
        return y;
    }
    let (ko, kc, co) = (p[h] as usize, p[h + 1] as usize, p[h + 2] as usize);
    let kn_start = p[ko];
    let kn_end = p[ko + kc - 1];
    let kn_start_y = p[co + sets * 2];
    let (a, b, c) = (p[co + sets - 1], p[co + sets * 2 - 1], p[co + sets * 3 - 1]);
    let t = kn_end - p[ko + kc - 2];
    let kn_end_y = (a * t + b) * t + c;
    if y <= kn_start_y {
        let b0 = p[co + sets];
        return if b0.abs() < 1e-5 { kn_start } else { (y - kn_start_y) / b0 + kn_start };
    }
    if y >= kn_end_y {
        let slope = 2.0 * a * t + b;
        return if slope.abs() < 1e-5 { kn_end } else { (y - kn_end_y) / slope + kn_end };
    }
    let mut i = 0;
    while i < kc - 2 {
        if y < p[co + sets * 2 + i + 1] {
            break;
        }
        i += 1;
    }
    let (a, b) = (p[co + i], p[co + sets + i]);
    p[ko + i] + root(a, b, p[co + sets * 2 + i] - y)
}

/// Where `(a t + b) t + c` is 0.
pub fn root(a: f32, b: f32, c: f32) -> f32 {
    let denom = (b * b - 4.0 * a * c).sqrt() + b;
    if denom.abs() < 1e-5 {
        // a straight line that goes down, or a flat one
        return if b.abs() < 1e-5 { 0.0 } else { -c / b };
    }
    (-2.0 * c) / denom
}

/// f32 mirror of the shader's `ocio_rgb_curve(p, v)`.
pub fn eval(p: &[f32], v: [f32; 3]) -> [f32; 3] {
    eval_with(p, v, f32::log2, f32::exp2)
}

/// As [`eval`], with other base 2 logarithms and powers.
pub fn eval_with(p: &[f32], v: [f32; 3], log2: fn(f32) -> f32, exp2: fn(f32) -> f32) -> [f32; 3] {
    let lin = p[0] != 0.0;
    let mut o = v;
    if lin {
        o = o.map(|x| lin_to_log(x, log2));
    }
    if p[1] != 0.0 {
        o = o.map(|x| eval_curve_rev(p, 3, x));
        o = [eval_curve_rev(p, 0, o[0]), eval_curve_rev(p, 1, o[1]), eval_curve_rev(p, 2, o[2])];
    } else {
        let at = |k, x| eval_curve(p, k, x, x);
        o = [at(0, o[0]), at(1, o[1]), at(2, o[2])];
        o = o.map(|x| at(3, x));
    }
    if lin {
        o = o.map(|y| log_to_lin(y, exp2));
    }
    o
}
