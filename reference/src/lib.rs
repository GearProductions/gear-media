//! gear-ocio beside OpenColorIO: every colour space and every view of a config, on the same colours.
//!
//! OpenColorIO here is the crate `opencolorio-rs`, a port that gives the official library's bits.

pub mod gpu;

use anyhow::{Result, anyhow};
use gear_ocio::{build, config::Config, cpu::Processor, ops::Op, program::Programs};
use rayon::prelude::*;

/// What the processor may be off by, relative to the larger of 1 and the value. All but a few
/// transforms give the same bits.
pub const CPU: f64 = 1e-5;
/// What the shader's maths may be off by, in 10-bit codes of the display.
pub const SHADER: f32 = 0.5;

type Rgb = [f32; 3];

fn err<E: std::fmt::Display>(e: E) -> anyhow::Error {
    anyhow!("{e}")
}

/// One transform of a config: from a colour space to another one, or to a display's view.
#[derive(Clone, Debug)]
pub enum Case {
    Space(String, String),
    View(String, String, String),
}

impl std::fmt::Display for Case {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Case::Space(a, b) => write!(f, "{a} > {b}"),
            Case::View(a, d, v) => write!(f, "{a} > {d} / {v}"),
        }
    }
}

/// A config read by both.
pub struct Pair {
    pub ours: Config,
    theirs: std::sync::Arc<ocio::Config>,
}

impl Pair {
    /// None when both refuse the config; an error when only one does.
    pub fn load(path: &str) -> Result<Option<Pair>> {
        match (Config::load(path), ocio::Config::create_from_file(path)) {
            (Ok(ours), Ok(theirs)) => Ok(Some(Pair { ours, theirs })),
            (Err(_), Err(_)) => Ok(None),
            (Err(e), Ok(_)) => Err(e.context("only OpenColorIO reads this config")),
            (Ok(_), Err(e)) => Err(err(e).context("only gear-ocio reads this config")),
        }
    }

    /// From the scene-linear space to each other one and back, and each one to every view.
    pub fn cases(&self) -> Vec<Case> {
        let c = &self.ours;
        let lin = c.role("scene_linear").unwrap_or(&c.colorspaces[0]).name.clone();
        let names: Vec<&String> = c.colorspaces.iter().map(|s| &s.name).collect();
        let spaces = names
            .iter()
            .flat_map(|n| [Case::Space(lin.clone(), n.to_string()), Case::Space(n.to_string(), lin.clone())]);
        let t = &self.theirs;
        let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
        let displays: Vec<String> = (0..t.num_displays()).map(|i| text(t.display(i))).collect();
        let views = displays
            .iter()
            .flat_map(|d| (0..t.num_views(d)).map(move |i| (d.clone(), text(t.view(d, i)))));
        spaces
            .chain(views.flat_map(|(d, v)| names.iter().map(move |n| Case::View(n.to_string(), d.clone(), v.clone()))))
            .collect()
    }

    pub fn ops(&self, case: &Case) -> Result<Vec<Op>> {
        let mut ops = Vec::new();
        match case {
            Case::Space(a, b) => build::colorspace_names(&mut ops, &self.ours, a, b, true)?,
            Case::View(a, d, v) => build::display_view(&mut ops, &self.ours, a, d, v, false, true, false)?,
        }
        Ok(ops)
    }

    fn processor(&self, case: &Case) -> Result<std::sync::Arc<ocio::Processor>> {
        match case {
            Case::Space(a, b) => self.theirs.processor_between(a, b),
            Case::View(a, d, v) => self.theirs.processor_for_display_view(a, d, v, ocio::TransformDirection::Forward),
        }
        .map_err(err)
    }

    /// What OpenColorIO's processor answers: by default, or without its approximations.
    pub fn opencolorio(&self, case: &Case, exact: bool, px: &[Rgb]) -> Result<Vec<Rgb>> {
        let p = self.processor(case)?;
        let cpu = if exact {
            p.optimized_cpu_processor(ocio::OptimizationFlags::LOSSLESS)
        } else {
            p.default_cpu_processor()
        }
        .map_err(err)?;
        let mut out = px.to_vec();
        let mut image = ocio::PackedImageDesc::new(out.as_flattened_mut(), px.len(), 1, 3).map_err(err)?;
        cpu.apply(&mut image).map_err(err)?;
        Ok(out)
    }
}

/// A config with a colour space for each of OpenColorIO's built-in transforms, of the same name.
pub fn builtins() -> String {
    let mut s = String::from(
        "ocio_profile_version: 2.6\nroles: {default: lin, scene_linear: lin}\n\
         file_rules:\n  - !<Rule> {name: Default, colorspace: lin}\n\
         displays:\n  d:\n    - !<View> {name: v, colorspace: lin}\n\
         colorspaces:\n  - !<ColorSpace> {name: lin, encoding: scene-linear}\n",
    );
    for n in gear_ocio::builtins::names() {
        s += &format!("  - !<ColorSpace>\n    name: \"{n}\"\n    to_scene_reference: !<BuiltinTransform> {{style: \"{n}\"}}\n");
    }
    s
}

/// Colours for the checks: a grey and two tinted ramps, then random ones: light over 20 stops, and
/// code values.
pub fn colours(light: bool) -> Vec<Rgb> {
    let ramp = (0..128).map(|i| -0.1 + 1.3 * i as f32 / 127.0);
    let mut px: Vec<Rgb> = ramp.flat_map(|v| [[v; 3], [v, 0.5 * v, 0.25 * v], [0.1 * v, v, 0.3 * v]]).collect();
    let mut state = 0x9e3779b97f4a7c15u64;
    let mut random = move || {
        // splitmix64
        state = state.wrapping_add(0x9e3779b97f4a7c15);
        let z = (state ^ (state >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    };
    px.extend((px.len()..1024).map(|_| {
        std::array::from_fn(|_| {
            if light {
                (random() * 20.0 - 12.0).exp2()
            } else {
                random() * 1.15 - 0.05
            }
        })
    }));
    px
}

/// Whether a colour space holds light (its values go far above 1) or code values.
fn holds_light(c: &Config, name: &str) -> bool {
    let encoding = c.colorspace(name).map(|s| s.encoding.to_lowercase()).unwrap_or_default();
    let n = name.to_lowercase();
    // (a name such as "APPLE_LOG_to_ACES2065-1" is of what goes in)
    let n = n.split("_to_").next().unwrap_or_default();
    if encoding.is_empty() {
        ["lin", "aces2065", "acescg", "xyz"].iter().any(|k| n.contains(k))
    } else {
        encoding.contains("linear")
    }
}

/// A difference, and where it was.
#[derive(Clone, Debug, Default)]
pub struct Worst {
    pub by: f64,
    pub at: String,
}

impl Worst {
    fn see(&mut self, by: f64, at: impl FnOnce() -> String) {
        if by > self.by {
            *self = Worst { by, at: at() };
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Report {
    pub cases: usize,
    /// Transforms of which every value has OpenColorIO's bits.
    pub same: usize,
    pub cpu: Worst,
    /// In 10-bit codes, only for views.
    pub shader: Worst,
    /// Views compared on the shader's maths.
    pub shaded: usize,
    /// What only one of the two can make, and the error.
    pub refused: Vec<String>,
}

impl Report {
    pub fn passed(&self) -> bool {
        self.refused.is_empty() && self.cpu.by <= CPU && self.shader.by <= SHADER as f64
    }
}

/// NaN on one side only, or an infinity, is as far off as can be.
fn relative(a: f32, b: f32) -> f64 {
    if a == b || a.is_nan() && b.is_nan() {
        0.0
    } else if a.is_finite() && b.is_finite() {
        (a as f64 - b as f64).abs() / f64::from(b.abs()).max(1.0)
    } else {
        f64::INFINITY
    }
}

/// The difference on a display, in 10-bit codes.
pub(crate) fn codes(a: f32, b: f32) -> f32 {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => 0.0,
        (false, false) => (a.clamp(0.0, 1.0) - b.clamp(0.0, 1.0)).abs() * 1023.0,
        _ => 1023.0,
    }
}

/// The largest difference of a colour's channels, in 10-bit codes.
pub(crate) fn apart(a: Rgb, b: Rgb) -> f32 {
    (0..3).fold(0.0, |m, c| codes(a[c], b[c]).max(m))
}

/// How far `f`'s own answers for `x` go apart when `x` moves by a millionth. The hue of a colour
/// that is grey but for rounding is noise, and a hue curve makes much of it.
pub(crate) fn unsettled(x: Rgb, f: impl Fn(&[Rgb]) -> Vec<Rgb>) -> f32 {
    let near: Vec<Rgb> = (0..27)
        .map(|i| [i % 3, i / 3 % 3, i / 9].map(|k| (k as f32 - 1.0) * 1e-6))
        .map(|d| std::array::from_fn(|c| x[c] + d[c] * x[c].abs().max(0.1)))
        .collect();
    let y = f(&near);
    y.iter().flat_map(|a| y.iter().map(|b| apart(*a, *b))).fold(0.0, f32::max)
}

/// A grading with NaN for a control (the tests' config has some): the shader promises nothing.
pub(crate) fn nan_control(case: &Case) -> bool {
    matches!(case, Case::Space(a, b) | Case::View(a, b, _) if a.contains("gt_nan") || b.contains("gt_nan"))
}

/// Compares every `every`-th transform of `pair`.
pub fn check(pair: &Pair, every: usize) -> Report {
    let (light, code) = (colours(true), colours(false));
    let all: Vec<Rgb> = light.iter().chain(&code).copied().collect();
    let cases: Vec<Case> = pair.cases().into_iter().step_by(every).collect();
    let one = |case: &Case| {
        let mut r = Report {
            cases: 1,
            ..Default::default()
        };
        let (ops, want) = match (pair.ops(case), pair.opencolorio(case, false, &all)) {
            (Ok(o), Ok(w)) => (o, w),
            // (refused by both is agreement)
            (Err(_), Err(_)) => return r,
            (Err(e), _) => {
                return Report {
                    refused: vec![format!("{case}: gear-ocio: {e:#}")],
                    ..r
                };
            }
            (_, Err(e)) => {
                return Report {
                    refused: vec![format!("{case}: OpenColorIO: {e:#}")],
                    ..r
                };
            }
        };
        let mut got = all.clone();
        match Processor::new(&ops) {
            Ok(p) => p.apply(&mut got),
            Err(e) => {
                return Report {
                    refused: vec![format!("{case}: gear-ocio: {e:#}")],
                    ..r
                };
            }
        }
        let (a, b) = (got.as_flattened(), want.as_flattened());
        r.same = a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan()) as usize;
        a.iter().zip(b).for_each(|(a, b)| r.cpu.see(relative(*a, *b), || case.to_string()));
        if let Case::View(from, ..) = case {
            let px = if holds_light(&pair.ours, from) { &light } else { &code };
            let shader = match Programs::single(&build::optimize(ops)) {
                Ok(shader) => shader,
                Err(e) => {
                    return Report {
                        refused: vec![format!("{case}: shader: {e:#}")],
                        ..r
                    };
                }
            };
            // (an inverse 3D LUT differs between the two, and the shader has the default's)
            let (want, default) = match (pair.opencolorio(case, true, px), pair.opencolorio(case, false, px)) {
                (Ok(w), Ok(d)) => (w, d),
                (Err(e), _) | (_, Err(e)) => {
                    return Report {
                        refused: vec![format!("{case}: OpenColorIO, exact: {e:#}")],
                        ..r
                    };
                }
            };
            if nan_control(case) {
                return r;
            }
            r.shaded = 1;
            for ((x, w), d) in px.iter().zip(&want).zip(&default) {
                let y = if shader.data.is_empty() { *x } else { shader.run(0, *x) };
                let mut by = apart(y, *w).min(apart(y, *d));
                if by > SHADER {
                    by -= unsettled(*x, |n| pair.opencolorio(case, true, n).unwrap());
                }
                r.shader.see(by as f64, || format!("{case} at {x:?}: {y:?}, OpenColorIO {w:?}"));
            }
        }
        r
    };
    cases.par_iter().map(one).reduce(Report::default, |mut a, b| {
        a.cases += b.cases;
        a.same += b.same;
        a.shaded += b.shaded;
        a.cpu.see(b.cpu.by, || b.cpu.at);
        a.shader.see(b.shader.by, || b.shader.at);
        a.refused.extend(b.refused);
        a
    })
}

/// The colours the recorded answers of `gear-ocio/tests/cpu` are for: ordinary ones, then zeros
/// with a sign, NaN and infinities.
#[rustfmt::skip]
pub const RECORDED: [Rgb; 24] = {
    const NAN: f32 = f32::NAN;
    const INF: f32 = f32::INFINITY;
    [
        [0.0, 0.0, 0.0], [0.18, 0.18, 0.18], [1.0, 1.0, 1.0], [0.5, 0.25, 0.75], [0.9, 0.02, 0.001], [1e-5, 1e-3, 0.03],
        [-0.1, 0.3, 1.2], [4.0, 1.5, 0.6], [16.0, -2.0, 0.18], [1000.0, 100.0, 10.0], [65504.0, 0.18, -0.001], [-65504.0, -1.0, 1e-7],
        [0.37, 0.61, 0.93], [0.93, 0.61, 0.37],
        [-0.0, 0.0, -0.0], [1.0, -0.0, 0.5], [NAN, 0.18, 0.18], [0.18, NAN, 1.0], [NAN, NAN, NAN], [INF, 0.5, 0.25],
        [0.1, -INF, 0.2], [INF, INF, INF], [INF, -INF, NAN], [3e38, 3e38, -3e38],
    ]
};

/// What `tests/cpu/expected.f32` holds: the colours, then for each colour space of `ops.ocio` but
/// the first OpenColorIO's answers from the first to it, and back.
pub fn record(pair: &Pair) -> Result<Vec<Rgb>> {
    let names: Vec<&String> = pair.ours.colorspaces.iter().map(|c| &c.name).collect();
    let mut out = RECORDED.to_vec();
    for n in &names[1..] {
        for (a, b) in [(names[0], *n), (*n, names[0])] {
            out.extend(pair.opencolorio(&Case::Space(a.clone(), b.clone()), false, &RECORDED)?);
        }
    }
    Ok(out)
}
