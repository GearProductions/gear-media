//! OCIO's GradingHueCurve op: eight curves over the hue, saturation and luma of a colour.
//!
//! Ported from OpenColorIO 2.6 (`ops/gradinghuecurve`, `ops/gradingrgbcurve/GradingBSplineCurve.cpp`),
//! BSD-3-Clause, Copyright Contributors to the OpenColorIO Project.

use crate::curve::*;
use crate::fixed::{hsy_to_rgb, max, min, rgb_to_hsy};
use anyhow::{Context, Result, bail};

/// The curves by their names in a config, in the order of [`HueCurve::curves`]. The first of a
/// name is what a curve is over, the second what it changes; `hue_fx` adds to the hue.
pub const CURVES: [&str; 8] = ["hue_hue", "hue_sat", "hue_lum", "lum_sat", "sat_sat", "lum_lum", "sat_lum", "hue_fx"];
const HUE_HUE: usize = 0;
const HUE_SAT: usize = 1;
const HUE_LUM: usize = 2;
const LUM_SAT: usize = 3;
const SAT_SAT: usize = 4;
const LUM_LUM: usize = 5;
const SAT_LUM: usize = 6;
const HUE_FX: usize = 7;

#[derive(Clone, Debug, PartialEq)]
pub struct HueCurve {
    pub style: GradingStyle,
    pub curves: [BSpline; 8],
    /// The curves work on red, green and blue as if they were hue, saturation and luma.
    pub bypass_hsy: bool,
    pub inverse: bool,
}

/// What a curve is where it changes nothing.
#[derive(Clone, Copy, PartialEq)]
enum Rest {
    /// y = x
    Diagonal,
    Level(f32),
}

fn rest(k: usize) -> Rest {
    match k {
        HUE_HUE | SAT_SAT | LUM_LUM => Rest::Diagonal,
        HUE_FX => Rest::Level(0.0),
        _ => Rest::Level(1.0),
    }
}

/// Over the hue: the curve goes on past 1 as it does past 0.
fn periodic(k: usize) -> bool {
    matches!(k, HUE_HUE | HUE_SAT | HUE_LUM | HUE_FX)
}

impl HueCurve {
    /// Curves that change nothing.
    pub fn new(style: GradingStyle) -> HueCurve {
        HueCurve {
            style,
            curves: std::array::from_fn(|k| Self::neutral(k, style)),
            bypass_hsy: false,
            inverse: false,
        }
    }

    /// Curve `k` where it changes nothing.
    pub fn neutral(k: usize, style: GradingStyle) -> BSpline {
        let xs = match (k, style) {
            _ if periodic(k) => vec![0.0, 1.0 / 6.0, 2.0 / 6.0, 0.5, 4.0 / 6.0, 5.0 / 6.0],
            (LUM_SAT | LUM_LUM, GradingStyle::Linear) => vec![-7.0, 0.0, 7.0],
            _ => vec![0.0, 0.5, 1.0],
        };
        let y = |x| if let Rest::Level(y) = rest(k) { y } else { x };
        BSpline {
            points: xs.into_iter().map(|x| [x, y(x)]).collect(),
            slopes: Vec::new(),
        }
    }

    pub fn is_identity(&self) -> bool {
        self.curves.iter().enumerate().all(|(k, c)| is_identity(k, c))
    }

    pub fn validate(&self) -> Result<()> {
        for (k, c) in self.curves.iter().enumerate() {
            validate(k, c).context(CURVES[k])?;
        }
        check_size(&self.block(), self.curves.len())
    }

    pub fn inverted(&self) -> HueCurve {
        HueCurve {
            inverse: !self.inverse,
            ..self.clone()
        }
    }

    fn block(&self) -> Vec<f32> {
        let fits: [_; 8] = std::array::from_fn(|k| fit_hue(k, &self.curves[k]));
        pack_fits([self.bypass_hsy, self.inverse], &fits)
    }

    /// The parameter block the shader's `ocio_hue_curve` reads, none when nothing changes: the
    /// grading style, then a block of curves with the HSY bypass and direction flags.
    pub fn pack(&self) -> Option<Vec<f32>> {
        let mode = match self.style {
            GradingStyle::Linear => 0.0,
            GradingStyle::Log => 1.0,
            GradingStyle::Video => 2.0,
        };
        (!self.is_identity()).then(|| [vec![mode], self.block()].concat())
    }
}

fn validate(k: usize, c: &BSpline) -> Result<()> {
    let (first, last) = match c.points[..] {
        [first, .., last] => (first, last),
        _ => ([0.0; 2], [0.0; 2]),
    };
    c.validate(match rest(k) {
        Rest::Level(_) => None,
        // (the last point comes round again before the first)
        Rest::Diagonal if k == HUE_HUE => Some(last[1] - 1.0),
        Rest::Diagonal => Some(-f32::MAX),
    })?;
    if k == HUE_HUE && (first[0] < 0.0 || last[0] > 1.0) {
        bail!("its control points must lie between the hues 0 and 1: {:?}", c.points);
    }
    if periodic(k) && c.points.len() == 2 && ((1.0 - (last[0] - first[0])).abs() as f64) < 1e-3 {
        bail!("its two control points are at the same hue: {:?}", c.points);
    }
    Ok(())
}

fn is_identity(k: usize, c: &BSpline) -> bool {
    let rests = |p: &[f32; 2]| match rest(k) {
        Rest::Diagonal => p[0] == p[1],
        Rest::Level(y) => p[1] == y,
    };
    c.points.len() < 2 || (c.points.iter().all(rests) && user_slopes(c).is_none())
}

fn fit_hue(k: usize, c: &BSpline) -> Option<Fit> {
    if is_identity(k, c) {
        return None;
    }
    let (round, rises) = (periodic(k), rest(k) == Rest::Diagonal);
    let points = prepare(&c.points, round, rises);
    let slopes = match user_slopes(c) {
        // (the slope before the first point is the one OpenColorIO gives to the point after the
        // last as well, where the first's would be expected)
        Some(s) if round => {
            let last = s[s.len() - 1];
            [&[last], s, &[last]].concat()
        }
        Some(s) => s.to_vec(),
        None => estimate_slopes(&points, round, k == SAT_SAT || k == LUM_LUM),
    };
    Some(fit(&points, &slopes, |d| d <= 1e-5, knot))
}

/// The points in order and apart, a hue curve's with one more on either side.
fn prepare(points: &[[f32; 2]], round: bool, rises: bool) -> Vec<[f32; 2]> {
    let turn = |[x, y]: [f32; 2], by: f32| [x + by, if rises { y + by } else { y }];
    let mut p: Vec<[f32; 2]> = points
        .iter()
        .map(|&p| match p[0] {
            x if round && x < 0.0 => turn(p, 1.0),
            x if round && x >= 1.0 => turn(p, -1.0),
            _ => p,
        })
        .collect();
    let n = p.len();
    for i in 0..n {
        let mut least = i;
        for j in i + 1..n {
            if p[j][0] < p[least][0] {
                least = j;
            }
        }
        p.swap(i, least);
    }
    for axis in 0..if rises { 2 } else { 1 } {
        let gap = (p[n - 1][axis] - p[0][axis]) * 2e-3;
        for i in 1..n {
            if p[i][axis] - p[i - 1][axis] < gap {
                p[i][axis] = p[i - 1][axis] + gap;
            }
        }
    }
    if round {
        let (before, after) = (turn(p[n - 1], -1.0), turn(p[0], 1.0));
        p.insert(0, before);
        p.push(after);
    }
    p
}

/// OCIO's `EstimateHueSlopes`. `rises`: the saturation's and the luma's own curves.
fn estimate_slopes(p: &[[f32; 2]], round: bool, rises: bool) -> Vec<f32> {
    let n = p.len();
    let secant: Vec<f32> = p.windows(2).map(|p| (p[1][1] - p[0][1]) / (p[1][0] - p[0][0])).collect();
    if n == 2 {
        return vec![secant[0]; 2];
    }
    let mut m = if rises {
        crate::curve::estimate_slopes(p)
    } else {
        let mut m = vec![0.0; n];
        for i in 1..n - 1 {
            let (a, b) = (secant[i], secant[i - 1]);
            let sum = match a + b {
                s if s.abs() >= 1e-3 => s,
                s if s < 0.0 => -1e-3,
                _ => 1e-3,
            };
            // (level at a flat part, a top or a bottom)
            m[i] = if a * b <= 0.0 { 0.0 } else { 2.0 * a * b / sum };
        }
        m[n - 1] = 0.5 * (3.0 * secant[n - 2] - m[n - 2]);
        m[0] = 0.5 * (3.0 * secant[0] - m[1]);
        m
    };
    // less steep where the curve would leave the points' shape
    for i in 0..n - 1 {
        let k = if m[i].abs() > m[i + 1].abs() { 1.0 - 0.2f32 } else { 0.2 };
        let near = m[i] + k * (m[i + 1] - m[i]);
        let scale = if near != 0.0 { 0.75 * 2.0 * secant[i] / near } else { 1.0 };
        if scale < 1.0 {
            m[i] *= scale;
            m[i + 1] *= scale;
        }
    }
    if round {
        m[0] = m[n - 2];
        m[n - 1] = m[1];
    }
    m
}

/// OCIO's `CalcKsi`: where the two halves of the curve between two points meet.
fn knot([p0, p1]: [[f32; 2]; 2], [mut m0, mut m1]: [f32; 2]) -> f32 {
    const K: f32 = 0.2;
    let dx = p1[0] - p0[0];
    let mut secant = (p1[1] - p0[1]) / dx;
    if secant < 0.0 {
        (m0, m1, secant) = (-m0, -m1, -secant);
    }
    let mid = p0[0] + 0.5 * dx;
    let (left, right) = (p0[0] + dx * K, p1[0] - dx * K);
    let (least, most, top, bottom) = if m0 > m1 { (m1, m0, right, left) } else { (m0, m1, left, right) };
    let dm = most - least;
    let b = 1.0 - 0.5 * K;
    let (high, low) = (least + b * dm, least + (1.0 - b) * dm);
    let (steepest, steep) = (most * 4.0, most * 1.1);
    let apart = dm / max(0.01, most);
    let alpha = max(0.0, min((apart - 0.05) / (0.75 - 0.05), 1.0));
    let (top, bottom) = (mid + alpha * (top - mid), mid + alpha * (bottom - mid));
    if secant >= steepest {
        mid
    } else if secant > steep {
        top + (secant - steep) / (steepest - steep) * (mid - top)
    } else if secant >= high {
        top
    } else if secant > low && high != low {
        bottom + (secant - low) / (high - low) * (top - bottom)
    } else {
        bottom
    }
}

// ---- on pixels: OCIO's CPU processor to the bit, and the f32 mirror of shaders/hue.wgsl

/// The hue `eval_curve(k, hue)` came from (`HUE_FX`: `hue + eval_curve(k, hue)`).
#[inline(always)]
fn hue_before(p: &[f32], k: usize, mut hue: f32) -> f32 {
    let h = 2 + k * 4;
    let sets = p[h + 3] as usize;
    if sets == 0 {
        return hue;
    }
    let (ko, kc, co) = (p[h] as usize, p[h + 1] as usize, p[h + 2] as usize);
    let own = |x: f32| if k == HUE_FX { x } else { 0.0 };
    let (a, b, c) = (p[co + sets - 1], p[co + sets * 2 - 1], p[co + sets * 3 - 1]);
    let t = p[ko + kc - 1] - p[ko + kc - 2];
    let start = p[co + sets * 2] + own(p[ko]);
    let end = (a * t + b) * t + c + own(p[ko + kc - 1]);
    if hue < start {
        hue += (start - hue).ceil();
    } else if hue > end {
        hue -= (hue - end).ceil();
    }
    let mut i = 0;
    while i < kc - 2 {
        if hue < p[co + sets * 2 + i + 1] + own(p[ko + i + 1]) {
            break;
        }
        i += 1;
    }
    let kn = p[ko + i];
    let b = p[co + sets + i] + if k == HUE_FX { 1.0 } else { 0.0 };
    kn + root(p[co + i], b, p[co + sets * 2 + i] + own(kn) - hue)
}

fn lin_to_log(x: f32) -> f32 {
    #[allow(clippy::approx_constant)] // OCIO's digits
    const LOG2_E: f32 = 1.4426950408889634;
    if x < XBRK {
        x * GAIN + OFFS
    } else {
        LOG2_E * ((x + SHIFT) * LOG_M).ln()
    }
}

fn log_to_lin(y: f32) -> f32 {
    if y < YBRK {
        (y - OFFS) / GAIN
    } else {
        // (the C library's pow, as OpenColorIO has it: a constant 2 would be made an exp2)
        std::hint::black_box(2f32).powf(y) * (0.18 + SHIFT) - SHIFT
    }
}

#[inline(always)]
fn hue_curve(p: &[f32], mode: f32, [h, s, y]: [f32; 3]) -> [f32; 3] {
    let lin = mode == 0.0;
    let gain = |k, x| max(0.0, eval_curve(p, k, x, 1.0));
    let y = if lin { lin_to_log(y) } else { y };
    let (hue_sat, hue_lum) = (gain(HUE_SAT, h), gain(HUE_LUM, h));
    let h = eval_curve(p, HUE_HUE, h, h);
    let s = max(0.0, eval_curve(p, SAT_SAT, s, s)) * (gain(LUM_SAT, y) * hue_sat);
    let sat_lum = gain(SAT_LUM, s);
    let y = eval_curve(p, LUM_LUM, y, y);
    // (less of the hue's gain on greys, which have no hue)
    let hue_lum = 1.0 - (1.0 - hue_lum) * min(s, 1.0);
    let y = if lin { log_to_lin(y) } else { y };
    let y = if mode == 1.0 {
        y + (hue_lum + sat_lum - 2.0) * 0.1
    } else {
        y * hue_lum * sat_lum
    };
    let h = h - h.floor();
    [h + eval_curve(p, HUE_FX, h, 0.0), s, y]
}

#[inline(always)]
fn hue_curve_rev(p: &[f32], mode: f32, [h, s, y]: [f32; 3]) -> [f32; 3] {
    let lin = mode == 0.0;
    let gain = |k, x| max(0.0, eval_curve(p, k, x, 1.0));
    let h = hue_before(p, HUE_HUE, hue_before(p, HUE_FX, h));
    let h = h - h.floor();
    let (hue_sat, hue_lum) = (gain(HUE_SAT, h), gain(HUE_LUM, h));
    let s = max(0.0, s);
    let sat_lum = gain(SAT_LUM, s);
    let hue_lum = 1.0 - (1.0 - hue_lum) * min(s, 1.0);
    let y = if mode == 1.0 {
        y - (hue_lum + sat_lum - 2.0) * 0.1
    } else {
        y / max(0.01, hue_lum * sat_lum)
    };
    let y = if lin { lin_to_log(y) } else { y };
    let y = eval_curve_rev(p, LUM_LUM, y);
    let s = s / max(0.01, gain(LUM_SAT, y) * hue_sat);
    let s = max(0.0, eval_curve_rev(p, SAT_SAT, s));
    [h, s, if lin { log_to_lin(y) } else { y }]
}

/// The op on one RGB value, with the block of [`HueCurve::pack`].
#[inline(always)]
pub fn eval(p: &[f32], v: [f32; 3]) -> [f32; 3] {
    let (mode, p) = (p[0], &p[1..]);
    let bypass = p[0] != 0.0;
    let v = if bypass { v } else { rgb_to_hsy(v, mode) };
    let v = if p[1] != 0.0 { hue_curve_rev(p, mode, v) } else { hue_curve(p, mode, v) };
    if bypass { v } else { hsy_to_rgb(v, mode) }
}
