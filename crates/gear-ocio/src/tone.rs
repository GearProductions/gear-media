//! OCIO's GradingTone op: blacks, shadows, midtones, highlights, whites and an S-shaped contrast.
//!
//! Every control is a curve of one or two quadratics between straight lines. [`Tone::prepare`]
//! gives them as OpenColorIO's CPU processor works them out, to the bit; [`Tone::pack`] gives the
//! same curves as pieces of one form for the shader.
//!
//! Ported from OpenColorIO 2.5 (`ops/gradingtone`), BSD-3-Clause, Copyright Contributors to the
//! OpenColorIO Project.

use crate::curve::{GradingStyle, lin_to_log, log_to_lin, root};
use crate::fixed::{max, min};
use crate::primary::Rgbm;
use anyhow::{Result, bail};

/// One control: its red, green, blue and master values, and where on the scale it acts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Control {
    pub rgbm: Rgbm,
    /// The midtones' centre.
    pub start: f64,
    /// The shadows' and highlights' pivot.
    pub width: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Tone {
    pub style: GradingStyle,
    pub blacks: Control,
    pub shadows: Control,
    pub midtones: Control,
    pub highlights: Control,
    pub whites: Control,
    pub s_contrast: f64,
    pub inverse: bool,
}

/// OCIO's largest result: a half float's.
const MOST: f32 = 65504.0;

impl Tone {
    pub fn new(style: GradingStyle) -> Tone {
        let [blacks, shadows, midtones, highlights, whites] = match style {
            GradingStyle::Linear => [(0.0, 4.0), (2.0, -7.0), (0.0, 8.0), (-2.0, 9.0), (0.0, 8.0)],
            GradingStyle::Log => [(0.4, 0.4), (0.5, 0.0), (0.4, 0.6), (0.3, 1.0), (0.4, 0.5)],
            GradingStyle::Video => [(0.4, 0.4), (0.6, 0.0), (0.4, 0.7), (0.2, 1.0), (0.5, 0.5)],
        }
        .map(|(start, width)| Control {
            rgbm: [1.0; 4],
            start,
            width,
        });
        Tone {
            style,
            blacks,
            shadows,
            midtones,
            highlights,
            whites,
            s_contrast: 1.0,
            inverse: false,
        }
    }

    pub fn is_identity(&self) -> bool {
        let controls = [&self.blacks, &self.shadows, &self.midtones, &self.highlights, &self.whites];
        controls.iter().all(|c| c.rgbm == [1.0; 4]) && self.s_contrast == 1.0
    }

    pub fn validate(&self) -> Result<()> {
        const ERROR: f64 = 0.000001;
        const GAP: f64 = 0.01 - ERROR;
        for (name, c, lo, hi) in [
            ("blacks", &self.blacks, 0.1, 1.9),
            ("shadows", &self.shadows, 0.2, 1.8),
            ("midtones", &self.midtones, 0.1, 1.9),
            ("highlights", &self.highlights, 0.2, 1.8),
            ("whites", &self.whites, 0.1, 1.9),
        ] {
            if c.rgbm.iter().any(|v| *v < lo - ERROR || *v > hi + ERROR) {
                bail!("GradingTone {name} {:?} outside {lo} to {hi}", c.rgbm);
            }
            let (start, width) = (c.start, c.width);
            match name {
                "shadows" if start < width + GAP => bail!("GradingTone shadows: the start {start} is not above the pivot {width}"),
                "highlights" if start > width - GAP => bail!("GradingTone highlights: the start {start} is not below the pivot {width}"),
                "blacks" | "midtones" | "whites" if width < GAP => bail!("GradingTone {name}: the width {width} is below 0.01"),
                _ => {}
            }
        }
        if self.s_contrast < GAP || self.s_contrast > 1.99 + ERROR {
            bail!("GradingTone s-contrast {} outside 0.01 to 1.99", self.s_contrast);
        }
        Ok(())
    }

    /// The controls that change something, in the order they run on pixels. None when nothing
    /// does (not even the clamp then).
    pub(crate) fn prepare(&self) -> Option<Prepared> {
        if self.is_identity() {
            return None;
        }
        let (bottom, top, top_contrast, pivot) = match self.style {
            GradingStyle::Linear => (-5.5, 7.5, 6.5, 0.0),
            _ => (0.0, 1.0, 1.0, 0.4),
        };
        // The highlights' and the shadows' master moves where the whites and the blacks act.
        // (a NaN goes on into the curves, as in OpenColorIO, where f64::min would drop it)
        let ([start, turn], [low, end]) = ([self.highlights.start, self.highlights.width], [self.shadows.width, self.shadows.start]);
        let hl = [if start > turn - 0.01 { turn - 0.01 } else { start }, turn];
        let sh = [low, if end < low + 0.01 { low + 0.01 } else { end }];
        let bent = |ends, slope: f64, first: bool, x| {
            let m = if slope <= 1.0 { slope } else { 2.0 - slope };
            let m = if m < 0.01 { 0.01 } else { m };
            let c = Cubic64::new(ends, if first { [m, 1.0] } else { [1.0, m] });
            if slope <= 1.0 { c.at(x) } else { c.root(x) }
        };
        let white = |x| bent(hl, 2.0 - self.highlights.rgbm[3], false, x);
        let black = |x| bent(sh, self.shadows.rgbm[3], true, x);
        let white_start = white(self.whites.start);
        let white_width = white(self.whites.start + self.whites.width) - white_start;
        let black_start = black(self.blacks.start);
        let black_width = black_start - black(self.blacks.start - self.blacks.width);

        let mut stages = Vec::new();
        let mut add = |c: &Control, shape: &dyn Fn(f32) -> Option<Shape>| {
            for (k, v) in c.rgbm.iter().enumerate() {
                stages.extend(shape(*v as f32).map(|shape| Stage {
                    channel: (k < 3).then_some(k),
                    shape,
                }));
            }
        };
        let to32 = |ends: [f64; 2]| ends.map(|v| v as f32);
        add(&self.midtones, &|v| {
            mids(v, self.midtones.start as f32, self.midtones.width as f32, bottom, top)
        });
        add(&self.highlights, &|v| cubic(2.0 - v, to32(hl), false));
        add(&self.whites, &|v| whites(v, white_start as f32, white_width as f32));
        add(&self.shadows, &|v| cubic(v, to32(sh), true));
        add(&self.blacks, &|v| blacks(v, black_start as f32, black_width as f32));
        stages.extend(contrast(self.s_contrast as f32, bottom, top_contrast, pivot).map(|shape| Stage { channel: None, shape }));
        if self.inverse {
            stages.reverse();
        }
        Some(Prepared {
            linear: self.style == GradingStyle::Linear,
            inverse: self.inverse,
            stages,
        })
    }

    /// The parameter block the shader's `ocio_tone` reads (see [`eval`]), none when nothing
    /// changes.
    pub fn pack(&self) -> Option<Vec<f32>> {
        let p = self.prepare()?;
        let mut block = vec![p.linear as u32 as f32, p.stages.len() as f32];
        for s in &p.stages {
            let pieces = s.shape.pieces(p.inverse);
            block.extend([s.channel.unwrap_or(3) as f32, pieces.len() as f32]);
            for q in pieces {
                block.extend([(q.inverse != p.inverse) as u32 as f32, q.x, q.a, q.b, q.c]);
            }
        }
        Some(block)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Prepared {
    /// The stages work on a logarithm of the values.
    pub linear: bool,
    inverse: bool,
    stages: Vec<Stage>,
}

#[derive(Clone, Debug)]
struct Stage {
    /// None: all three.
    channel: Option<usize>,
    shape: Shape,
}

#[derive(Clone, Debug)]
enum Shape {
    Mids(Mids),
    /// The flag: the curve's inverse.
    Cubic(Cubic, bool),
    /// Whites or blacks that flatten the end of the scale.
    Bend(Bend),
    /// Blacks that make it steeper: the inverse of a bend, on values scaled by `gain` about `x1`.
    SteepBlacks(Bend, f32),
    /// Whites that make it steeper: the same about `x0`, then a quadratic from `x1` up.
    SteepWhites(Bend, f32, Quadratic),
    Contrast(Contrast),
}

/// From (x, y) over `dx`, with a slope that goes from `m` to `m + dm`.
#[derive(Clone, Copy, Debug)]
struct Segment {
    x: f32,
    dx: f32,
    y: f32,
    m: f32,
    dm: f32,
}

impl Segment {
    fn new([x0, x1]: [f32; 2], y: f32, [m0, m1]: [f32; 2]) -> Segment {
        Segment {
            x: x0,
            dx: x1 - x0,
            y,
            m: m0,
            dm: m1 - m0,
        }
    }

    #[inline(always)]
    fn at(self, t: f32) -> f32 {
        let u = (t - self.x) / self.dx;
        u * self.dx * (u * 0.5 * self.dm + self.m) + self.y
    }

    /// Where `at` is `t`, in parts of `dx`: a numerator and a denominator.
    #[inline(always)]
    fn part(self, t: f32) -> (f32, f32) {
        let (a, b, c) = (0.5 * self.dm * self.dx, self.m * self.dx, self.y - t);
        (-2.0 * c, (b * b - 4.0 * a * c).sqrt() + b)
    }

    #[inline(always)]
    fn root(self, t: f32) -> f32 {
        let (n, d) = self.part(t);
        n / d * self.dx + self.x
    }
}

/// One of two values, both worked out (a branch would keep the compiler from using vectors).
#[inline(always)]
fn select<T>(first: bool, a: T, b: T) -> T {
    if first { a } else { b }
}

/// Five segments between lines of slope 1.
#[derive(Clone, Debug)]
struct Mids {
    segments: [Segment; 5],
    end: [f32; 2],
}

fn mids(v: f32, center: f32, width: f32, x0: f32, x5: f32) -> Option<Shape> {
    let clamp = |v, lo, hi| min(max(lo, v), hi);
    let adjust = clamp(v, 0.01, 1.99);
    if adjust == 1.0 {
        return None;
    }
    let width = clamp(width, 0.01, (x5 - x0) * 0.95);
    let center = clamp(center, x0 + width * 0.51, x5 - width * 0.51);
    let x1 = center - width * 0.5;
    let x4 = x1 + width;
    let x2 = x1 + (x4 - x1) * 0.25;
    let x3 = x1 + (x4 - x1) * 0.75;
    let adjust = (adjust - 1.0) * (1.0 - 0.1f32);
    let (m0, m5) = (1.0f32, 1.0f32);
    let (m2, m3) = (1.0 + adjust, 1.0 - adjust);
    let (mut m1, mut m4) = (1.0 + adjust * 0.4, 1.0 - adjust * 0.4);
    // the slope on the longer side is the one that brings the curve back to y = x
    if center <= (x5 + x0) * 0.5 {
        let area = (x1 - x0) * (m1 - m0) * 0.5 + (x2 - x1) * ((m1 - m0) + (m2 - m1) * 0.5) + (center - x2) * (m2 - m0) * 0.5;
        m4 = (-0.5 * (x5 - x4) * m5 + (x4 - x3) * (0.5 * m3 - m5) + (x3 - center) * (m3 - m5) * 0.5 + area) / (-0.5 * (x5 - x3));
    } else {
        let area = (x5 - x4) * (m4 - m5) * 0.5 + (x4 - x3) * ((m4 - m5) + (m3 - m4) * 0.5) + (x3 - center) * (m3 - m5) * 0.5;
        m1 = (-0.5 * (x1 - x0) * m0 + (x2 - x1) * (0.5 * m2 - m0) + (center - x2) * (m2 - m0) * 0.5 + area) / (-0.5 * (x2 - x0));
    }
    let (x, m) = ([x0, x1, x2, x3, x4, x5], [m0, m1, m2, m3, m4, m5]);
    let mut y = x0;
    let segments = std::array::from_fn(|i| {
        let s = Segment::new([x[i], x[i + 1]], y, [m[i], m[i + 1]]);
        y += (m[i] + m[i + 1]) * (x[i + 1] - x[i]) * 0.5;
        s
    });
    Some(Shape::Mids(Mids { segments, end: [x5, y] }))
}

impl Mids {
    /// The segment `t` is on, by where they start.
    #[inline(always)]
    fn segment(&self, past: impl Fn(f32) -> bool, start: impl Fn(&Segment) -> f32) -> Segment {
        let mut s = self.segments[0];
        for next in &self.segments[1..] {
            let p = past(start(next));
            s = Segment {
                x: select(p, next.x, s.x),
                dx: select(p, next.dx, s.dx),
                y: select(p, next.y, s.y),
                m: select(p, next.m, s.m),
                dm: select(p, next.dm, s.dm),
            };
        }
        s
    }

    #[inline(always)]
    fn at(&self, t: f32, master: bool) -> f32 {
        let [x5, y5] = self.end;
        // (at the point where two segments meet, OpenColorIO's code for one channel takes the
        // lower one from the third on, and that for all three the upper one)
        let past = |x: f32| (t > x) | ((t == x) & (master | (x == self.segments[1].x)));
        let v = self.segment(past, |s| s.x).at(t);
        let v = select(t < self.segments[0].x, self.segments[0].y + (t - self.segments[0].x), v);
        select(past(x5), y5 + (t - x5), v)
    }

    #[inline(always)]
    fn root(&self, t: f32, master: bool) -> f32 {
        let ([x5, y5], first) = (self.end, self.segments[0]);
        let v = self.segment(|y| t >= y, |s| s.y).root(t);
        let below = first.x + (t - first.y);
        let v = select(t < first.y, below, v);
        select(t >= y5, select(master, x5 + (t - y5), below), v)
    }
}

/// Two parabolas that meet halfway between x0 and x2, with lines on either side. `y1` is where
/// their tangents at the ends would have it.
#[derive(Clone, Debug)]
struct Cubic {
    x: [f32; 3],
    y1: f32,
    m0: f32,
    m2: f32,
}

/// The same in doubles.
struct Cubic64 {
    x: [f64; 3],
    y1: f64,
    m0: f64,
    m2: f64,
}

macro_rules! cubic {
    ($name:ident, $t:ty) => {
        impl $name {
            #[inline(always)]
            fn at(&self, t: $t) -> $t {
                let ([x0, x1, x2], y1, m0, m2) = (self.x, self.y1, self.m0, self.m2);
                let (l, r) = ((t - x0) / (x1 - x0), (t - x1) / (x2 - x1));
                let fl = x0 * (1.0 - l * l) + y1 * l * l + m0 * (1.0 - l) * l * (x1 - x0);
                let fr = y1 * (1.0 - r) * (1.0 - r) + x2 * (2.0 - r) * r + m2 * (r - 1.0) * r * (x2 - x1);
                let v = select(t < x1, fl, fr);
                let v = select(t < x0, (t - x0) * m0 + x0, v);
                select(t < x2, v, (t - x2) * m2 + x2)
            }

            #[inline(always)]
            fn root(&self, t: $t) -> $t {
                let ([x0, x1, x2], y1, m0, m2) = (self.x, self.y1, self.m0, self.m2);
                let bl = m0 * (x1 - x0);
                let al = y1 - x0 - m0 * (x1 - x0);
                let cl = x0 - t;
                let l = (-2.0 * cl) / ((bl * bl - 4.0 * al * cl).sqrt() + bl) * (x1 - x0) + x0;
                let br = 2.0 * x2 - 2.0 * y1 - m2 * (x2 - x1);
                let ar = y1 - x2 + m2 * (x2 - x1);
                let cr = y1 - t;
                let r = (-2.0 * cr) / ((br * br - 4.0 * ar * cr).sqrt() + br) * (x2 - x1) + x1;
                let v = select(t < y1, l, r);
                let v = select(t < x0, (t - x0) / m0 + x0, v);
                select(t < x2, v, (t - x2) / m2 + x2)
            }
        }
    };
}
cubic!(Cubic, f32);
cubic!(Cubic64, f64);

impl Cubic64 {
    fn new([x0, x2]: [f64; 2], [m0, m2]: [f64; 2]) -> Cubic64 {
        let x1 = x0 + (x2 - x0) * 0.5;
        let y1 = (0.5 / ((x2 - x1) + (x1 - x0))) * ((2.0 * x0 + m0 * (x1 - x0)) * (x2 - x1) + (2.0 * x2 - m2 * (x2 - x1)) * (x1 - x0));
        Cubic64 { x: [x0, x1, x2], y1, m0, m2 }
    }
}

/// `v`: the slope at the first end, or at the last; above 1, the inverse of the curve for 2 - v.
fn cubic(v: f32, [x0, x2]: [f32; 2], first: bool) -> Option<Shape> {
    if v == 1.0 {
        return None;
    }
    let x1 = x0 + (x2 - x0) * 0.5;
    if v.is_nan() {
        // OpenColorIO leaves these at zero
        let (y1, m0, m2) = (0.0, 0.0, 0.0);
        return Some(Shape::Cubic(Cubic { x: [x0, x1, x2], y1, m0, m2 }, true));
    }
    let slope = max(0.01, if v < 1.0 { v } else { 2.0 - v });
    let (m0, m2) = if first { (slope, 1.0) } else { (1.0, slope) };
    let width = if v < 1.0 { x2 - x0 } else { (x2 - x1) + (x1 - x0) };
    let y1 = (0.5 / width) * ((2.0 * x0 + m0 * (x1 - x0)) * (x2 - x1) + (2.0 * x2 - m2 * (x2 - x1)) * (x1 - x0));
    Some(Shape::Cubic(Cubic { x: [x0, x1, x2], y1, m0, m2 }, v > 1.0))
}

/// One segment, with lines that go on from its ends.
#[derive(Clone, Copy, Debug)]
struct Bend {
    segment: Segment,
    x1: f32,
    y1: f32,
    m1: f32,
}

impl Bend {
    #[inline(always)]
    fn at(self, t: f32) -> f32 {
        select(t < self.x1, self.at_below(t), self.y1 + (t - self.x1) * self.m1)
    }

    #[inline(always)]
    fn root(self, t: f32) -> f32 {
        select(t < self.y1, self.root_below(t), self.x1 + (t - self.y1) / self.m1)
    }

    /// Without the line at the upper end.
    #[inline(always)]
    fn at_below(self, t: f32) -> f32 {
        let s = self.segment;
        select(t < s.x, s.y + (t - s.x) * s.m, s.at(t))
    }

    #[inline(always)]
    fn root_below(self, t: f32) -> f32 {
        let s = self.segment;
        select(t < s.y, s.x + (t - s.y) / s.m, s.root(t))
    }
}

#[derive(Clone, Copy, Debug)]
struct Quadratic {
    a: f32,
    b: f32,
    c: f32,
    /// Its value where it starts.
    start: f32,
}

fn whites(v: f32, x0: f32, width: f32) -> Option<Shape> {
    if v == 1.0 || v.is_nan() {
        return None;
    }
    let x1 = x0 + width;
    let m1 = max(0.01, if v < 1.0 { v } else { 2.0 - v });
    let bend = Bend {
        segment: Segment::new([x0, x1], x0, [1.0, m1]),
        x1,
        y1: x0 + (1.0 + m1) * (x1 - x0) * 0.5,
        m1,
    };
    if v < 1.0 {
        return Some(Shape::Bend(bend));
    }
    let gain = (1.0 + m1) * 0.5;
    // above x1: from the slope at 0.99 of the way, the curve goes on bending
    let y1 = (x1 - x0) / gain + x0;
    let xd = x0 + (x1 - x0) * 0.99;
    let md = 1.0 / (1.0 + (xd - x0) * (m1 - 1.0) / (x1 - x0));
    let a = 0.5 * (1.0 / m1 - md) / (x1 - xd);
    let b = 1.0 / m1 - 2.0 * a * x1;
    let c = y1 - b * x1 - a * x1 * x1;
    let start = (a * x1 + b) * x1 + c;
    Some(Shape::SteepWhites(bend, gain, Quadratic { a, b, c, start }))
}

fn blacks(v: f32, x1: f32, width: f32) -> Option<Shape> {
    let v2 = 2.0 - v;
    if v2 == 1.0 || v2.is_nan() {
        return None;
    }
    let x0 = x1 - width;
    let m0 = max(0.01, if v2 < 1.0 { v2 } else { v });
    let bend = Bend {
        segment: Segment::new([x0, x1], x1 - (m0 + 1.0) * (x1 - x0) * 0.5, [m0, 1.0]),
        x1,
        y1: x1,
        m1: 1.0,
    };
    Some(if v2 < 1.0 {
        Shape::Bend(bend)
    } else {
        Shape::SteepBlacks(bend, (m0 + 1.0) * 0.5)
    })
}

/// A line through the pivot that bends at both ends of the scale.
#[derive(Clone, Debug)]
struct Contrast {
    slope: f32,
    pivot: f32,
    top: Bend,
    bottom: Bend,
}

fn contrast(v: f32, bottom: f32, top: f32, pivot: f32) -> Option<Shape> {
    if v == 1.0 {
        return None;
    }
    let slope = if v > 1.0 {
        1.0 / (1.8125 - 0.8125 * min(v, 1.99))
    } else {
        0.28125 + 0.71875 * max(v, 0.01)
    };
    let bend = |x: [f32; 2], y: [f32; 2], m: [f32; 2]| Bend {
        segment: Segment::new(x, y[0], m),
        x1: x[1],
        y1: y[1],
        m1: m[1],
    };
    let upper = {
        let (x3, y3, m0) = (top, top, slope);
        let y0 = pivot + (y3 - pivot) * 0.25;
        let x0 = pivot + (y0 - pivot) / m0;
        let least = (x3 - x0) * 0.3;
        let mut m3 = 1.0 / m0;
        let center = (y3 - y0 - m3 * x3 + m0 * x0) / (m0 - m3);
        let (mut x1, mut x2) = (x0, 2.0 * center - x0);
        if x2 > x3 {
            (x1, x2) = (2.0 * center - x3, x3);
        } else if x2 - x1 < least {
            x2 = x1 + least;
            let center = (x2 + x1) * 0.5;
            m3 = (y3 - y0 + m0 * x0 - center * m0) / (x3 - center);
        }
        bend([x1, x2], [y0, y0 + (m0 + m3) * (x2 - x1) * 0.5], [m0, m3])
    };
    let lower = {
        let (x0, y0, m3) = (bottom, bottom, slope);
        let y3 = pivot - (pivot - y0) * 0.25;
        let x3 = pivot - (pivot - y3) / m3;
        let least = (x3 - x0) * 0.3;
        let mut m0 = 1.0 / m3;
        let center = (y3 - y0 - m3 * x3 + m0 * x0) / (m0 - m3);
        let (mut x1, mut x2) = (2.0 * center - x3, x3);
        if x1 < x0 {
            (x1, x2) = (x0, 2.0 * center - x0);
        } else if x2 - x1 < least {
            x1 = x2 - least;
            let center = (x2 + x1) * 0.5;
            m0 = (y3 - y0 - m3 * x3 + center * m3) / (center - x0);
        }
        bend([x1, x2], [y3 - (m0 + m3) * (x2 - x1) * 0.5, y3], [m0, m3])
    };
    Some(Shape::Contrast(Contrast {
        slope,
        pivot,
        top: upper,
        bottom: lower,
    }))
}

impl Contrast {
    #[inline(always)]
    fn at(&self, t: f32) -> f32 {
        let (top, bottom) = (self.top, self.bottom);
        let v = (t - self.pivot) * self.slope + self.pivot;
        let v = select(t < top.segment.x, v, top.at(t));
        select(t < bottom.x1, bottom.at_below(t), v)
    }

    #[inline(always)]
    fn root(&self, t: f32) -> f32 {
        // (OpenColorIO's order of the product and the quotient, unlike the others')
        let root = |s: Segment| {
            let (n, d) = s.part(t);
            s.dx * n / d + s.x
        };
        let (top, bottom) = (self.top, self.bottom);
        let v = (t - self.pivot) / self.slope + self.pivot;
        let v = select(t < top.segment.y, v, root(top.segment));
        let v = select(t < top.y1, v, top.x1 + (t - top.y1) / top.m1);
        let v = select(t < bottom.y1, root(bottom.segment), v);
        select(t < bottom.segment.y, bottom.segment.x + (t - bottom.segment.y) / bottom.segment.m, v)
    }
}

impl Prepared {
    /// Runs on red, green and blue values, each a lane of any length.
    #[inline(always)]
    pub fn apply(&self, mut rgb: [&mut [f32]; 3]) {
        for s in &self.stages {
            for (c, lane) in rgb.iter_mut().enumerate() {
                if s.channel.is_none_or(|k| k == c) {
                    s.apply(self.inverse, lane);
                }
            }
        }
    }
}

impl Stage {
    #[inline(always)]
    fn apply(&self, inverse: bool, lane: &mut [f32]) {
        let master = self.channel.is_none();
        match (&self.shape, inverse) {
            (Shape::Mids(s), false) => each(lane, |t| s.at(t, master)),
            (Shape::Mids(s), true) => each(lane, |t| s.root(t, master)),
            (Shape::Cubic(s, rev), _) if *rev == inverse => each(lane, |t| s.at(t)),
            (Shape::Cubic(s, _), _) => each(lane, |t| s.root(t)),
            (Shape::Bend(s), false) => each(lane, |t| s.at(t)),
            (Shape::Bend(s), true) => each(lane, |t| s.root(t)),
            (Shape::SteepBlacks(s, gain), false) => each(lane, |t| (s.root((t - s.x1) * gain + s.x1) - s.x1) / gain + s.x1),
            (Shape::SteepBlacks(s, gain), true) => each(lane, |t| (s.at((t - s.x1) * gain + s.x1) - s.x1) / gain + s.x1),
            (Shape::SteepWhites(s, gain, q), _) => {
                let x0 = s.segment.x;
                each(lane, |t| {
                    let t = (t - x0) * gain + x0;
                    let v = if inverse { s.at_below(t) } else { s.root_below(t) };
                    let v = (v - x0) / gain + x0;
                    let t = (t - x0) / gain + x0;
                    if inverse {
                        let c = q.c - t;
                        select(t < q.start, v, (-2.0 * c) / ((q.b * q.b - 4.0 * q.a * c).sqrt() + q.b))
                    } else {
                        select(t < s.x1, v, (q.a * t + q.b) * t + q.c)
                    }
                });
            }
            (Shape::Contrast(s), false) => each(lane, |t| s.at(t)),
            (Shape::Contrast(s), true) => each(lane, |t| s.root(t)),
        }
    }
}

#[inline(always)]
fn each(lane: &mut [f32], f: impl Fn(f32) -> f32) {
    for v in lane {
        *v = f(*v);
    }
}

/// The last step, on red, green and blue.
#[inline(always)]
pub(crate) fn clamp(v: f32) -> f32 {
    min(v, MOST)
}

// ---- the shader's form

/// `(a u + b) u + c` with `u = v - x`, from v = x up, or the inverse of that, from v = c up.
#[derive(Clone, Copy)]
struct Piece {
    inverse: bool,
    x: f32,
    a: f32,
    b: f32,
    c: f32,
}

fn line(x: f32, y: f32, m: f32) -> Piece {
    Piece {
        inverse: false,
        x,
        a: 0.0,
        b: m,
        c: y,
    }
}

impl Segment {
    fn piece(self) -> Piece {
        Piece {
            a: 0.5 * self.dm / self.dx,
            ..line(self.x, self.y, self.m)
        }
    }
}

impl Bend {
    fn pieces(self) -> [Piece; 3] {
        let s = self.segment;
        [line(s.x, s.y, s.m), s.piece(), line(self.x1, self.y1, self.m1)]
    }

    /// The inverse, on values scaled by `gain` about `x`.
    fn steep(self, gain: f32, x: f32) -> [Piece; 3] {
        let place = |v| (v - x) / gain + x;
        self.pieces().map(|p| Piece {
            inverse: true,
            x: place(p.x),
            a: p.a * gain,
            b: p.b,
            c: place(p.c),
        })
    }
}

impl Shape {
    /// From the lowest value up. The first one goes on below its start. `inverse`: for the inverse op.
    fn pieces(&self, inverse: bool) -> Vec<Piece> {
        match self {
            Shape::Mids(s) => {
                let first = s.segments[0];
                let mut v = vec![line(first.x, first.y, 1.0)];
                v.extend(s.segments.map(Segment::piece));
                v.push(line(s.end[0], s.end[1], 1.0));
                v
            }
            Shape::Cubic(s, inverse) => {
                let ([x0, x1, x2], y1) = (s.x, s.y1);
                let (first, second) = ((y1 - x0) / (x1 - x0), (x2 - y1) / (x2 - x1));
                let m1 = 2.0 * first - s.m0;
                let bent = |x, y, m, a| Piece { a, ..line(x, y, m) };
                [
                    line(x0, x0, s.m0),
                    bent(x0, x0, s.m0, (first - s.m0) / (x1 - x0)),
                    bent(x1, y1, m1, (second - m1) / (x2 - x1)),
                    line(x2, x2, s.m2),
                ]
                .map(|p| Piece { inverse: *inverse, ..p })
                .to_vec()
            }
            Shape::Bend(s) => s.pieces().to_vec(),
            Shape::SteepBlacks(s, gain) => s.steep(*gain, s.x1).to_vec(),
            Shape::SteepWhites(s, gain, q) => {
                let [below, bent, _] = s.steep(*gain, s.segment.x);
                let above = Piece {
                    a: q.a,
                    ..line(s.x1, q.start, 2.0 * q.a * s.x1 + q.b)
                };
                vec![below, bent, above]
            }
            Shape::Contrast(s) => {
                let ([below, bottom, _], [_, top, above]) = (s.bottom.pieces(), s.top.pieces());
                // through the pivot, which a contrast a rounding from 1 puts beside the bottom's end
                let (x1, y1) = (s.bottom.x1, s.bottom.y1);
                let middle = if inverse {
                    line((y1 - s.pivot) / s.slope + s.pivot, y1, s.slope)
                } else {
                    line(x1, (x1 - s.pivot) * s.slope + s.pivot, s.slope)
                };
                vec![below, bottom, middle, top, above]
            }
        }
    }
}

/// f32 mirror of the shader's `ocio_tone(p, v)`. Its block: 1 for linear values, the number of
/// curves, then for each its channel (3: all), its number of pieces and theirs: 1 for an inverse,
/// x, a, b, c.
pub fn eval(p: &[f32], v: [f32; 3]) -> [f32; 3] {
    let lin = p[0] != 0.0;
    let mut o = v;
    if lin {
        o = o.map(|x| lin_to_log(x, f32::log2));
    }
    let mut q = 2;
    for _ in 0..p[1] as usize {
        let (channel, n) = (p[q] as usize, p[q + 1] as usize);
        for (c, x) in o.iter_mut().enumerate() {
            if channel == 3 || channel == c {
                *x = curve(&p[q + 2..], n, *x);
            }
        }
        q += 2 + n * 5;
    }
    if lin {
        o = o.map(|y| log_to_lin(y, f32::exp2));
    }
    o.map(clamp)
}

fn curve(p: &[f32], n: usize, v: f32) -> f32 {
    let mut q = 0;
    for i in 1..n {
        let next = i * 5;
        if v < if p[next] != 0.0 { p[next + 4] } else { p[next + 1] } {
            break;
        }
        q = next;
    }
    let (x, a, b, c) = (p[q + 1], p[q + 2], p[q + 3], p[q + 4]);
    if p[q] != 0.0 {
        return x + root(a, b, c - v);
    }
    let u = v - x;
    (a * u + b) * u + c
}
