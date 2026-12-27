//! A config's transforms as its YAML gives them (`!<MatrixTransform> {...}` and the rest).
//! [`crate::build`] turns them into ops.
//!
//! Follows OpenColorIO 2.5's YAML reader (`OCIOYaml.cpp`), BSD-3-Clause, Copyright Contributors to
//! the OpenColorIO Project.

use crate::config::{Fields, string, tag_of, untag};
use crate::curve::{BSpline, GradingStyle, RgbCurve};
use crate::hue::{self, HueCurve};
use crate::ops::{EcStyle, Interp, Primary};
use crate::tone::Tone;
use anyhow::{Context, Result, anyhow, bail};
use saphyr::Yaml;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum NegativeStyle {
    #[default]
    Clamp,
    Mirror,
    PassThru,
    Linear,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Kind {
    Group(Vec<Transform>),
    Matrix {
        m: [f64; 16],
        offset: [f64; 4],
    },
    Exponent {
        value: [f64; 4],
        style: NegativeStyle,
    },
    ExponentWithLinear {
        gamma: [f64; 4],
        offset: [f64; 4],
        style: NegativeStyle,
    },
    Log {
        base: f64,
    },
    LogAffine {
        base: f64,
        log_slope: [f64; 3],
        log_offset: [f64; 3],
        lin_slope: [f64; 3],
        lin_offset: [f64; 3],
    },
    LogCamera {
        base: f64,
        log_slope: [f64; 3],
        log_offset: [f64; 3],
        lin_slope: [f64; 3],
        lin_offset: [f64; 3],
        lin_break: [f64; 3],
        linear_slope: Option<[f64; 3]>,
    },
    Range {
        min_in: Option<f64>,
        max_in: Option<f64>,
        min_out: Option<f64>,
        max_out: Option<f64>,
        clamp: bool,
    },
    Cdl {
        slope: [f64; 3],
        offset: [f64; 3],
        power: [f64; 3],
        sat: f64,
        clamp: bool,
    },
    FixedFunction {
        style: String,
        params: Vec<f64>,
    },
    Builtin {
        style: String,
    },
    ColorSpace {
        src: String,
        dst: String,
        data_bypass: bool,
    },
    DisplayView {
        src: String,
        display: String,
        view: String,
        looks_bypass: bool,
        data_bypass: bool,
    },
    Look {
        src: String,
        dst: String,
        looks: String,
    },
    File {
        src: String,
        cccid: String,
        interp: Interp,
        cdl_clamp: bool,
    },
    Allocation {
        lg2: bool,
        vars: Vec<f64>,
    },
    ExposureContrast {
        style: EcStyle,
        exposure: f64,
        contrast: f64,
        gamma: f64,
        pivot: f64,
        log_exposure_step: f64,
        log_mid_gray: f64,
    },
    Primary(Box<Primary>),
    RgbCurve(Box<RgbCurve>),
    Tone(Box<Tone>),
    HueCurve(Box<HueCurve>),
    /// A transform this implementation does not evaluate (named, for the error message).
    Unsupported(String),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Transform {
    pub kind: Kind,
    pub inverse: bool,
}

impl Transform {
    pub fn new(kind: Kind) -> Transform {
        Transform { kind, inverse: false }
    }

    pub fn from_yaml(y: &Yaml) -> Result<Transform> {
        // a bare sequence is a group
        if let Yaml::Sequence(items) = untag(y)
            && tag_of(y).is_none()
        {
            return Ok(Transform::new(Kind::Group(
                items.iter().map(Transform::from_yaml).collect::<Result<_>>()?,
            )));
        }
        let tag = tag_of(y).ok_or_else(|| anyhow!("transform without a !<Tag>"))?;
        let empty = Yaml::Mapping(Default::default());
        let body = if untag(y).is_null() { &empty } else { y };
        let m = Fields::new(body).with_context(|| tag.clone())?;
        let inverse = match m.opt_str("direction").as_deref() {
            None | Some("forward") => false,
            Some("inverse") => true,
            Some(d) => bail!("direction \"{d}\""),
        };
        let three = |k: &str, d: f64| -> Result<[f64; 3]> {
            match m.nums(k)? {
                None => Ok([d; 3]),
                Some(v) if v.len() == 1 => Ok([v[0]; 3]),
                Some(v) if v.len() == 3 => Ok([v[0], v[1], v[2]]),
                Some(v) => bail!("{k}: 3 values expected, {} found", v.len()),
            }
        };
        let four = |k: &str, d: f64, d3: f64| -> Result<[f64; 4]> {
            match m.nums(k)? {
                None => Ok([d, d, d, d3]),
                Some(v) if v.len() == 1 => Ok([v[0], v[0], v[0], d3]),
                Some(v) if v.len() == 4 => Ok([v[0], v[1], v[2], v[3]]),
                Some(v) => bail!("{k}: 4 values expected, {} found", v.len()),
            }
        };
        let neg = |default: NegativeStyle| -> Result<NegativeStyle> {
            Ok(match m.opt_str("style").map(|s| s.to_ascii_lowercase()).as_deref() {
                None => default,
                Some("clamp") => NegativeStyle::Clamp,
                Some("mirror") => NegativeStyle::Mirror,
                Some("pass_thru") => NegativeStyle::PassThru,
                Some("linear") => NegativeStyle::Linear,
                Some(s) => bail!("negative style \"{s}\""),
            })
        };
        let kind = match tag.as_str() {
            "GroupTransform" => Kind::Group(match m.get("children") {
                Some(c) => untag(c)
                    .as_sequence()
                    .context("children")?
                    .iter()
                    .map(Transform::from_yaml)
                    .collect::<Result<_>>()?,
                None => Vec::new(),
            }),
            "MatrixTransform" => {
                let mut mat = crate::ops::Matrix::IDENTITY;
                if let Some(v) = m.nums("matrix")? {
                    if v.len() != 16 {
                        bail!("matrix: 16 values expected");
                    }
                    mat.copy_from_slice(&v);
                }
                Kind::Matrix {
                    m: mat,
                    offset: four("offset", 0.0, 0.0)?,
                }
            }
            "ExponentTransform" => Kind::Exponent {
                value: four("value", 1.0, 1.0)?,
                style: neg(NegativeStyle::Clamp)?,
            },
            "ExponentWithLinearTransform" => Kind::ExponentWithLinear {
                gamma: four("gamma", 1.0, 1.0)?,
                offset: four("offset", 0.0, 0.0)?,
                style: neg(NegativeStyle::Linear)?,
            },
            "LogTransform" => Kind::Log {
                base: m.num("base")?.unwrap_or(2.0),
            },
            "LogAffineTransform" => Kind::LogAffine {
                base: m.num("base")?.unwrap_or(2.0),
                log_slope: three("log_side_slope", 1.0)?,
                log_offset: three("log_side_offset", 0.0)?,
                lin_slope: three("lin_side_slope", 1.0)?,
                lin_offset: three("lin_side_offset", 0.0)?,
            },
            "LogCameraTransform" => Kind::LogCamera {
                base: m.num("base")?.unwrap_or(2.0),
                log_slope: three("log_side_slope", 1.0)?,
                log_offset: three("log_side_offset", 0.0)?,
                lin_slope: three("lin_side_slope", 1.0)?,
                lin_offset: three("lin_side_offset", 0.0)?,
                lin_break: if m.has("lin_side_break") {
                    three("lin_side_break", 0.0)?
                } else {
                    bail!("LogCameraTransform without lin_side_break")
                },
                linear_slope: if m.has("linear_slope") {
                    Some(three("linear_slope", 1.0)?)
                } else {
                    None
                },
            },
            "RangeTransform" => Kind::Range {
                min_in: m.num("min_in_value")?,
                max_in: m.num("max_in_value")?,
                min_out: m.num("min_out_value")?,
                max_out: m.num("max_out_value")?,
                clamp: !m.str("style").eq_ignore_ascii_case("noclamp"),
            },
            "CDLTransform" => Kind::Cdl {
                slope: three("slope", 1.0)?,
                offset: three("offset", 0.0)?,
                power: three("power", 1.0)?,
                sat: m.num("sat")?.or(m.num("saturation")?).unwrap_or(1.0),
                clamp: m.str("style").eq_ignore_ascii_case("asc"),
            },
            "FixedFunctionTransform" => Kind::FixedFunction {
                style: m.str("style"),
                params: m.nums("params")?.unwrap_or_default(),
            },
            "BuiltinTransform" => Kind::Builtin { style: m.str("style") },
            "ColorSpaceTransform" => Kind::ColorSpace {
                src: m.str("src"),
                dst: m.str("dst"),
                data_bypass: m.get("data_bypass").is_none_or(|_| m.bool("data_bypass")),
            },
            "DisplayViewTransform" => Kind::DisplayView {
                src: m.str("src"),
                display: m.str("display"),
                view: m.str("view"),
                looks_bypass: m.bool("looks_bypass"),
                data_bypass: m.get("data_bypass").is_none_or(|_| m.bool("data_bypass")),
            },
            "LookTransform" => Kind::Look {
                src: m.str("src"),
                dst: m.str("dst"),
                looks: m.str("looks"),
            },
            "FileTransform" => Kind::File {
                src: m.str("src"),
                cccid: m.str("cccid"),
                interp: match m.str("interpolation").to_ascii_lowercase().as_str() {
                    "nearest" => Interp::Nearest,
                    "tetrahedral" => Interp::Tetrahedral,
                    "best" => Interp::Best,
                    "cubic" => Interp::Cubic,
                    _ => Interp::Linear,
                },
                cdl_clamp: m.str("cdl_style").eq_ignore_ascii_case("asc"),
            },
            "AllocationTransform" => Kind::Allocation {
                lg2: m.str("allocation").eq_ignore_ascii_case("lg2"),
                vars: m.nums("vars")?.unwrap_or_default(),
            },
            "ExposureContrastTransform" => Kind::ExposureContrast {
                style: match m.str("style").to_ascii_lowercase().as_str() {
                    "video" => EcStyle::Video,
                    "log" | "logarithmic" => EcStyle::Logarithmic,
                    _ => EcStyle::Linear,
                },
                exposure: m.num("exposure")?.unwrap_or(0.0),
                contrast: m.num("contrast")?.unwrap_or(1.0),
                gamma: m.num("gamma")?.unwrap_or(1.0),
                pivot: m.num("pivot")?.unwrap_or(0.18),
                log_exposure_step: m.num("log_exposure_step")?.unwrap_or(0.088),
                log_mid_gray: m.num("log_midway_gray")?.unwrap_or(0.435),
            },
            "GradingPrimaryTransform" => {
                let mut p = Primary::new(grading_style(&m)?);
                for (k, v) in [
                    ("brightness", &mut p.brightness),
                    ("contrast", &mut p.contrast),
                    ("gamma", &mut p.gamma),
                    ("offset", &mut p.offset),
                    ("exposure", &mut p.exposure),
                    ("lift", &mut p.lift),
                    ("gain", &mut p.gain),
                ] {
                    let Some(y) = m.get(k) else { continue };
                    let f = Fields::new(y).context(k)?;
                    let (rgb, master) = (f.nums("rgb")?.unwrap_or_default(), f.num("master")?);
                    let ([r, g, b], Some(master)) = (&rgb[..], master) else {
                        bail!("{k}: an rgb and a master value are required");
                    };
                    *v = [*r, *g, *b, master];
                }
                p.saturation = m.num("saturation")?.unwrap_or(p.saturation);
                for (k, fields) in [
                    (
                        "pivot",
                        vec![("contrast", &mut p.pivot), ("black", &mut p.pivot_black), ("white", &mut p.pivot_white)],
                    ),
                    ("clamp", vec![("black", &mut p.clamp_black), ("white", &mut p.clamp_white)]),
                ] {
                    let Some(y) = m.get(k) else { continue };
                    let f = Fields::new(y).context(k)?;
                    for (name, v) in fields {
                        *v = f.num(name)?.unwrap_or(*v);
                    }
                }
                Kind::Primary(Box::new(p))
            }
            "GradingRGBCurveTransform" => {
                let style = grading_style(&m)?;
                let curve = |k: &str| curve(&m, k, RgbCurve::neutral(style));
                Kind::RgbCurve(Box::new(RgbCurve {
                    style,
                    curves: [curve("red")?, curve("green")?, curve("blue")?, curve("master")?],
                    bypass_lin_to_log: m.bool("lintolog_bypass"),
                    inverse: false,
                }))
            }
            "GradingToneTransform" => {
                let mut t = Tone::new(grading_style(&m)?);
                for (k, start, width, v) in [
                    ("blacks", "start", "width", &mut t.blacks),
                    ("shadows", "start", "pivot", &mut t.shadows),
                    ("midtones", "center", "width", &mut t.midtones),
                    ("highlights", "start", "pivot", &mut t.highlights),
                    ("whites", "start", "width", &mut t.whites),
                ] {
                    let Some(y) = m.get(k) else { continue };
                    let f = Fields::new(y).context(k)?;
                    let rgb = f.nums("rgb")?.unwrap_or_default();
                    let ([r, g, b], Some(master), Some(at), Some(over)) = (&rgb[..], f.num("master")?, f.num(start)?, f.num(width)?) else {
                        bail!("{k}: rgb, master, {start} and {width} values are required");
                    };
                    (v.rgbm, v.start, v.width) = ([*r, *g, *b, master], at, over);
                }
                t.s_contrast = m.num("s_contrast")?.unwrap_or(t.s_contrast);
                Kind::Tone(Box::new(t))
            }
            "GradingHueCurveTransform" => {
                let mut c = HueCurve::new(grading_style(&m)?);
                for (k, name) in hue::CURVES.iter().enumerate() {
                    c.curves[k] = curve(&m, name, c.curves[k].clone())?;
                }
                c.bypass_hsy = match m.opt_str("hsy_transform").as_deref() {
                    None => false,
                    Some("none") => true,
                    Some(s) => bail!("hsy_transform \"{s}\""),
                };
                Kind::HueCurve(Box::new(c))
            }
            other => Kind::Unsupported(other.to_string()),
        };
        Ok(Transform { kind, inverse })
    }

    pub fn inverted(&self) -> Transform {
        Transform {
            kind: self.kind.clone(),
            inverse: !self.inverse,
        }
    }
}

/// A grading curve's points and slopes, or `neutral` when it has none.
fn curve(m: &Fields, k: &str, neutral: BSpline) -> Result<BSpline> {
    let Some(y) = m.get(k) else { return Ok(neutral) };
    let f = Fields::new(y).context(k.to_string())?;
    let v = f.nums("control_points")?.with_context(|| format!("{k}: control_points is required"))?;
    if !v.len().is_multiple_of(2) {
        bail!("{k}: an even number of values is required");
    }
    Ok(BSpline {
        points: v.as_chunks::<2>().0.iter().map(|p| [p[0] as f32, p[1] as f32]).collect(),
        slopes: f.nums("slopes")?.unwrap_or_default().iter().map(|v| *v as f32).collect(),
    })
}

fn grading_style(m: &Fields) -> Result<GradingStyle> {
    Ok(match m.opt_str("style").map(|s| s.to_ascii_lowercase()).as_deref() {
        None | Some("log") => GradingStyle::Log,
        Some("linear") => GradingStyle::Linear,
        Some("video") => GradingStyle::Video,
        Some(s) => bail!("grading style \"{s}\""),
    })
}

/// `string` re-exported for builders.
pub fn yaml_string(y: &Yaml) -> String {
    string(y)
}
