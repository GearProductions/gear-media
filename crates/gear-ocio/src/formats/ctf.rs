//! Academy / ASC Common LUT Format (`.clf`) and Autodesk Color Transform Format (`.ctf`): an XML
//! `ProcessList` of ops. Values are normalised as OCIO normalises them (a op's values are relative
//! to its in / out bit depths; processing is in floats on [0, 1]).
//!
//! Follows OpenColorIO 2.6's CTF reader (`fileformats/ctf`), BSD-3-Clause, Copyright Contributors
//! to the OpenColorIO Project.

use crate::curve::{BSpline, GradingStyle, RgbCurve};
use crate::fixed::{Fixed, FixedStyle};
use crate::ops::*;
use crate::tone::Control;
use anyhow::{Context, Result, anyhow, bail, ensure};
use roxmltree::Node;
use std::sync::Arc;

/// What a document needs from outside.
pub struct Reader<'a> {
    /// A `.clf` file, which has to say which version of CLF it is.
    pub clf: bool,
    /// The interpolation of LUTs that name none.
    pub interp: Interp,
    /// The ops of the file a `<Reference>` names.
    pub refer: super::Refer<'a>,
    /// `generate(name, length, half_domain)`: the values of a 1D LUT whose `<Array>` holds
    /// `GEN name` (the built-in transforms keep their generated tables as code, not data).
    pub generate: &'a dyn Fn(&str, usize, bool) -> Option<Vec<f32>>,
}

/// The ops of a `.clf` / `.ctf` document (forward direction).
pub fn read(text: &str, clf: bool, interp: Interp, refer: super::Refer) -> Result<Vec<Op>> {
    Reader {
        clf,
        interp,
        refer,
        generate: &|_, _, _| None,
    }
    .read(text)
}

impl Reader<'_> {
    pub fn read(&self, text: &str) -> Result<Vec<Op>> {
        let doc = roxmltree::Document::parse(text).context("XML")?;
        let root = doc.root_element();
        if root.tag_name().name() != "ProcessList" {
            bail!("not a CLF / CTF: root element <{}>", root.tag_name().name());
        }
        let smpte = root
            .default_namespace()
            .is_some_and(|ns| ns.eq_ignore_ascii_case("http://www.smpte-ra.org/ns/2136-1/2024"));
        let clf = smpte || attr_ci(root, "compCLFversion").is_some();
        if clf && attr_ci(root, "version").is_some() {
            bail!("a CLF cannot also have a CTF version");
        }
        if self.clf && !clf {
            bail!("the ProcessList has no compCLFversion or SMPTE namespace");
        }
        // (OpenColorIO takes a CTF without a version for 1.2)
        let mut version = [1, 2];
        for (name, latest) in [("compCLFversion", [3, 0]), ("version", [2, 6])] {
            let Some(v) = attr_ci(root, name) else { continue };
            if clf && v.eq_ignore_ascii_case("ST2136-1:2024") {
                continue;
            }
            let mut n = v.trim().split('.').map(str::parse::<u32>);
            version = [n.next().unwrap()?, n.next().transpose()?.unwrap_or(0)];
            let revision = n.next().transpose()?.unwrap_or(0);
            if n.next().is_some() || (version, revision) > (latest, 0) {
                bail!("{name} {v} is not supported");
            }
        }
        if !smpte && attr_ci(root, "id").is_none_or(str::is_empty) {
            bail!("the ProcessList has no id");
        }
        let about = |n: &Node| {
            matches!(
                n.tag_name().name(),
                "Id" | "Info" | "Description" | "InputDescriptor" | "OutputDescriptor"
            )
        };
        let nodes: Vec<Node> = root.children().filter(|n| n.is_element() && !about(n)).collect();
        if nodes.is_empty() {
            bail!("no operation in the file");
        }
        let mut ops = Vec::new();
        let mut before = None;
        for n in nodes {
            let name = n.tag_name().name();
            // what only a CTF may hold, and from which version
            let since = match name {
                "GradingHueCurve" => Some([2, 5]),
                "FixedFunction" | "GradingPrimary" | "GradingRGBCurve" | "GradingTone" => Some([2, 0]),
                "ExposureContrast" => Some([0, 0]),
                _ => None,
            };
            if let Some(since) = since
                && (clf || version < since)
            {
                bail!("<{name}> is not supported in this version of the format");
            }
            let r = (depth(n, "inBitDepth"), depth(n, "outBitDepth"));
            let r = match r {
                (Ok(i), Ok(_)) if before.is_some_and(|b| b != i) => Err(anyhow!("its inBitDepth is not the outBitDepth of the op before it")),
                (Ok(i), Ok(o)) => {
                    before = Some(o);
                    self.read_op(n, name, (i, o), &mut ops)
                }
                (Err(e), _) | (_, Err(e)) => Err(e),
            };
            let r = r.with_context(|| format!("<{name}> (line {})", doc.text_pos_at(n.range().start).row));
            r?;
        }
        Ok(ops)
    }
}

fn depth(n: Node, attr: &str) -> Result<BitDepth> {
    let s = attr_ci(n, attr).with_context(|| format!("no {attr}"))?;
    BitDepth::from_ctf(s).ok_or_else(|| anyhow!("bit depth \"{s}\""))
}

fn attr_ci<'a>(n: Node<'a, 'a>, name: &str) -> Option<&'a str> {
    n.attributes().find(|a| a.name().eq_ignore_ascii_case(name)).map(|a| a.value())
}

fn child<'a>(n: Node<'a, 'a>, name: &str) -> Option<Node<'a, 'a>> {
    n.children().find(|c| c.is_element() && c.tag_name().name().eq_ignore_ascii_case(name))
}

/// A number, also as C writes one that is none: `nan(ind)`.
fn number(s: &str) -> Option<f64> {
    let t = s.trim_start_matches(['+', '-']).to_ascii_lowercase();
    s.parse().ok().or_else(|| (t.starts_with("nan(") && t.ends_with(')')).then_some(f64::NAN))
}

fn numbers(s: &str) -> Result<Vec<f64>> {
    s.split(|c: char| c.is_whitespace() || c == ',')
        .filter(|t| !t.is_empty())
        .map(|t| number(t).ok_or_else(|| anyhow!("number \"{t}\"")))
        .collect()
}

fn text_of(n: Node) -> String {
    n.children().filter(|c| c.is_text()).map(|c| c.text().unwrap_or("")).collect()
}

fn scalar(n: Node, name: &str) -> Result<Option<f64>> {
    match child(n, name) {
        None => Ok(None),
        Some(c) => Ok(numbers(&text_of(c))?.first().copied()),
    }
}

fn array(n: Node) -> Result<(Vec<usize>, String)> {
    let a = child(n, "Array").context("no <Array>")?;
    let dim: Vec<usize> = a
        .attribute("dim")
        .context("<Array> without dim")?
        .split_whitespace()
        .map(|t| t.parse().map_err(|_| anyhow!("dim \"{t}\"")))
        .collect::<Result<_>>()?;
    Ok((dim, text_of(a)))
}

impl Reader<'_> {
    fn read_op(&self, n: Node, name: &str, (ind, outd): (BitDepth, BitDepth), ops: &mut Vec<Op>) -> Result<()> {
        let (in_max, out_max) = (ind.max_value(), outd.max_value());
        match name {
            "Matrix" => {
                let (dim, t) = array(n)?;
                let v = numbers(&t)?;
                // (a dim of one number panicked: the view was built without the file and no message)
                let (Some(&rows), Some(&cols)) = (dim.first(), dim.get(1)) else {
                    bail!("matrix <Array dim> {dim:?}");
                };
                if v.len() != rows * cols {
                    bail!("{} values for a {rows}x{cols} matrix", v.len());
                }
                let mut m = Matrix::new(Matrix::IDENTITY, [0.0; 4]);
                match (rows, cols) {
                    (3, 3) | (3, 4) | (4, 4) | (4, 5) => {
                        for r in 0..rows {
                            for c in 0..cols.min(rows) {
                                m.m[r * 4 + c] = v[r * cols + c];
                            }
                            if cols == rows + 1 {
                                m.offset[r] = v[r * cols + rows];
                            }
                        }
                    }
                    _ => bail!("matrix of {rows}x{cols}"),
                }
                for x in m.m.iter_mut() {
                    *x *= in_max / out_max;
                }
                for x in m.offset.iter_mut() {
                    *x /= out_max;
                }
                ops.push(Op::Matrix(m));
            }
            "Range" => {
                let mut r = Range::new(
                    scalar(n, "minInValue")?,
                    scalar(n, "maxInValue")?,
                    scalar(n, "minOutValue")?,
                    scalar(n, "maxOutValue")?,
                );
                r.min_in = r.min_in.map(|x| x / in_max);
                r.max_in = r.max_in.map(|x| x / in_max);
                r.min_out = r.min_out.map(|x| x / out_max);
                r.max_out = r.max_out.map(|x| x / out_max);
                r.clamp = !attr_ci(n, "style").is_some_and(|s| s.eq_ignore_ascii_case("noClamp"));
                r.validate()?;
                if !r.clamp {
                    // a noClamp range is a scale and offset (OCIO turns it into a matrix)
                    let (s, o, _, _) = r.eval_params();
                    ops.push(Op::Matrix(Matrix::scale_offset([s, s, s, 1.0], [o, o, o, 0.0])));
                } else {
                    ops.push(Op::Range(r));
                }
            }
            "Log" => ops.push(Op::Log(read_log(n)?)),
            "Exponent" | "Gamma" => ops.push(Op::Gamma(read_gamma(n)?)),
            "ASC_CDL" => ops.push(Op::Cdl(read_cdl(n)?)),
            "LUT1D" | "InverseLUT1D" => {
                let inverse = name == "InverseLUT1D";
                let (dim, t) = array(n)?;
                let half = attr_ci(n, "halfDomain").is_some_and(|s| s == "true");
                let raw_halfs = attr_ci(n, "rawHalfs").is_some_and(|s| s == "true");
                let hue = attr_ci(n, "hueAdjust").is_some_and(|s| s.eq_ignore_ascii_case("dw3"));
                let Some(&len) = dim.first() else {
                    bail!("1D LUT <Array dim> {dim:?}");
                };
                let mut ch = *dim.get(1).unwrap_or(&1);
                let vals: Vec<f32> = if let Some(g) = t.trim().strip_prefix("GEN ") {
                    ch = 1;
                    (self.generate)(g.trim(), len, half).with_context(|| format!("no generator {g}"))?
                } else {
                    numbers(&t)?.into_iter().map(|x| x as f32).collect()
                };
                if len.checked_mul(ch) != Some(vals.len()) || !(ch == 1 || ch == 3) {
                    bail!("{} values for a 1D LUT of {len} x {ch}", vals.len());
                }
                let conv = |x: f32| if raw_halfs { half::f16::from_bits(x as u16).to_f32() } else { x };
                // values are in the out depth (the in depth for an inverse LUT)
                let scale = 1.0 / if inverse { in_max } else { out_max } as f32;
                let values = (0..len)
                    .map(|i| {
                        if ch == 1 {
                            [conv(vals[i]) * scale; 3]
                        } else {
                            [0, 1, 2].map(|c| conv(vals[i * 3 + c]) * scale)
                        }
                    })
                    .collect();
                let interp = interp(n).unwrap_or(self.interp);
                index_map(n, len, in_max, ops)?;
                ops.push(Op::Lut1d(Arc::new(Lut1d {
                    values,
                    half_domain: half,
                    hue_adjust: hue,
                    interp,
                    inverse,
                    file_depth: if inverse { ind } else { outd },
                })));
            }
            "LUT3D" | "InverseLUT3D" => {
                let inverse = name == "InverseLUT3D";
                let (dim, t) = array(n)?;
                let v = numbers(&t)?;
                let g = dim.first().copied().unwrap_or(0);
                if dim.len() != 4 || dim[1] != g || dim[2] != g || dim[3] != 3 || g.checked_pow(3).and_then(|n| n.checked_mul(3)) != Some(v.len()) {
                    bail!("3D LUT dim {:?} with {} values", dim, v.len());
                }
                let scale = 1.0 / if inverse { in_max } else { out_max };
                // CLF order: blue fastest; ours red fastest
                let mut values = vec![[0f32; 3]; g * g * g];
                for r in 0..g {
                    for gg in 0..g {
                        for b in 0..g {
                            let i = ((r * g + gg) * g + b) * 3;
                            values[(b * g + gg) * g + r] = [(v[i] * scale) as f32, (v[i + 1] * scale) as f32, (v[i + 2] * scale) as f32];
                        }
                    }
                }
                index_map(n, g, in_max, ops)?;
                ops.push(Op::Lut3d(Arc::new(Lut3d {
                    n: g,
                    values,
                    interp: interp(n).unwrap_or(self.interp),
                    inverse,
                    file_depth: if inverse { ind } else { outd },
                })));
            }
            "FixedFunction" => {
                let style = attr_ci(n, "style").context("style")?;
                let style = FixedStyle::from_ctf_name(style).ok_or_else(|| anyhow!("fixed function style \"{style}\""))?;
                let params = match attr_ci(n, "params") {
                    Some(p) => numbers(p)?,
                    None => Vec::new(),
                };
                ops.push(Op::Fixed(Fixed::new(style, params)?));
            }
            "GradingRGBCurve" => ops.push(Op::RgbCurve(Arc::new(read_rgb_curve(n)?))),
            "ExposureContrast" => {
                let s = attr_ci(n, "style").unwrap_or("linear").to_ascii_lowercase();
                let (style, inverse) = match s.as_str() {
                    "linear" => (EcStyle::Linear, false),
                    "linearrev" => (EcStyle::Linear, true),
                    "video" => (EcStyle::Video, false),
                    "videorev" => (EcStyle::Video, true),
                    "log" => (EcStyle::Logarithmic, false),
                    "logrev" => (EcStyle::Logarithmic, true),
                    _ => bail!("ExposureContrast style \"{s}\""),
                };
                let p = child(n, "ECParams").context("ECParams")?;
                let f = |k: &str, d: f64| attr_ci(p, k).and_then(|v| v.parse().ok()).unwrap_or(d);
                ops.push(Op::ExposureContrast(ExposureContrast {
                    style,
                    exposure: f("exposure", 0.0),
                    contrast: f("contrast", 1.0),
                    gamma: f("gamma", 1.0),
                    pivot: f("pivot", 0.18),
                    log_exposure_step: f("logExposureStep", 0.088),
                    log_mid_gray: f("logMidGray", 0.435),
                    inverse,
                }));
            }
            "Reference" => {
                let path = match (attr_ci(n, "path"), attr_ci(n, "alias")) {
                    (Some(p), None) => p,
                    // (OCIO skips other aliases)
                    (None, Some(a)) if !a.eq_ignore_ascii_case("currentMonitor") => return Ok(()),
                    (None, Some(a)) => bail!("the {a} alias is not supported"),
                    _ => bail!("either a path or an alias expected"),
                };
                let other = (self.refer)(path).with_context(|| path.to_string())?;
                if attr_ci(n, "inverted").is_some_and(|v| v.eq_ignore_ascii_case("true")) {
                    ops.extend(invert_ops(&other)?);
                } else {
                    ops.extend(other.iter().cloned());
                }
            }
            "GradingTone" => ops.push(Op::Tone(Box::new(read_tone(n)?))),
            "GradingHueCurve" => ops.push(Op::HueCurve(Arc::new(read_hue_curve(n)?))),
            "GradingPrimary" => ops.push(Op::Primary(Box::new(read_primary(n)?))),
            other => bail!("unsupported op <{other}>"),
        }
        Ok(())
    }
}

/// The interpolation a LUT asks for itself, which wins over the FileTransform's.
fn interp(n: Node) -> Option<Interp> {
    Some(match attr_ci(n, "interpolation")?.to_ascii_lowercase().as_str() {
        "tetrahedral" => Interp::Tetrahedral,
        "nearest" => Interp::Nearest,
        "best" => Interp::Best,
        "cubic" => Interp::Cubic,
        "linear" | "trilinear" => Interp::Linear,
        _ => return None,
    })
}

/// A LUT's `<IndexMap>` of two entries (`in@index in@index`) is a range before it.
fn index_map(n: Node, len: usize, in_max: f64, ops: &mut Vec<Op>) -> Result<()> {
    let Some(m) = child(n, "IndexMap") else { return Ok(()) };
    let v = numbers(&text_of(m).replace('@', " "))?;
    let [a, i, b, j] = v[..] else {
        bail!("only an IndexMap of two entries is supported");
    };
    ensure!(len > 1, "an IndexMap on a LUT of {len} entries");
    let index = |i: f64| i / (len - 1) as f64;
    ops.push(Op::Range(Range::new(Some(a / in_max), Some(b / in_max), Some(index(i)), Some(index(j)))));
    Ok(())
}

fn grading_style(n: Node) -> Result<(GradingStyle, bool)> {
    let style = attr_ci(n, "style").context("style")?.to_ascii_lowercase();
    let name = style.strip_suffix("rev").unwrap_or(&style);
    let s = match name {
        "log" => GradingStyle::Log,
        "linear" => GradingStyle::Linear,
        "video" => GradingStyle::Video,
        _ => bail!("grading style \"{style}\""),
    };
    Ok((s, name != style))
}

fn read_primary(n: Node) -> Result<Primary> {
    let (style, inverse) = grading_style(n)?;
    let mut p = Primary::new(style);
    p.inverse = inverse;
    for e in n.children().filter(Node::is_element) {
        let get = |k: &str, v: &mut f64| -> Result<()> {
            if let Some(a) = attr_ci(e, k) {
                *v = a.trim().parse().with_context(|| format!("{k} \"{a}\""))?;
            }
            Ok(())
        };
        let rgbm = |v: &mut [f64; 4]| -> Result<()> {
            match attr_ci(e, "rgb").map(numbers).transpose()?.as_deref() {
                Some([r, g, b]) => v[..3].copy_from_slice(&[*r, *g, *b]),
                Some(v) => bail!("rgb: 3 values expected, {} found", v.len()),
                None => {}
            }
            get("master", &mut v[3])
        };
        match e.tag_name().name().to_ascii_lowercase().as_str() {
            "brightness" => rgbm(&mut p.brightness)?,
            "contrast" => rgbm(&mut p.contrast)?,
            "gamma" => rgbm(&mut p.gamma)?,
            "offset" => rgbm(&mut p.offset)?,
            "exposure" => rgbm(&mut p.exposure)?,
            "lift" => rgbm(&mut p.lift)?,
            "gain" => rgbm(&mut p.gain)?,
            "saturation" => get("master", &mut p.saturation)?,
            "pivot" => {
                get("contrast", &mut p.pivot)?;
                get("black", &mut p.pivot_black)?;
                get("white", &mut p.pivot_white)?;
            }
            "clamp" => {
                get("black", &mut p.clamp_black)?;
                get("white", &mut p.clamp_white)?;
            }
            _ => {}
        }
    }
    p.validate()?;
    Ok(p)
}

fn read_log(n: Node) -> Result<Log> {
    let style = attr_ci(n, "style").context("Log without style")?.to_ascii_lowercase();
    let (inverse, camera, default_base) = match style.as_str() {
        "log10" => (false, false, 10.0),
        "antilog10" => (true, false, 10.0),
        "log2" => (false, false, 2.0),
        "antilog2" => (true, false, 2.0),
        "lintolog" => (false, false, 2.0),
        "logtolin" => (true, false, 2.0),
        "cameralintolog" => (false, true, 2.0),
        "cameralogtolin" => (true, true, 2.0),
        s => bail!("Log style \"{s}\""),
    };
    let mut log = Log::plain(default_base, inverse);
    let mut brk = [0.0; 3];
    let mut lslope: Option<[f64; 3]> = None;
    for p in n.children().filter(|c| c.is_element() && c.tag_name().name() == "LogParams") {
        let chans: Vec<usize> = match p.attribute("channel") {
            Some("R") => vec![0],
            Some("G") => vec![1],
            Some("B") => vec![2],
            _ => vec![0, 1, 2],
        };
        let cineon = attr_ci(p, "refWhite").is_some() || attr_ci(p, "gamma").is_some();
        let f = |k: &str, d: f64| -> Result<f64> {
            match attr_ci(p, k) {
                Some(v) => v.trim().parse().map_err(|_| anyhow!("{k} \"{v}\"")),
                None => Ok(d),
            }
        };
        if let Some(b) = attr_ci(p, "base") {
            log.base = b.trim().parse().context("base")?;
        }
        if cineon {
            let v = |k: &str| f(k, f64::NAN);
            let params = cineon_log(v("gamma")?, v("refWhite")?, v("refBlack")?, v("highlight")?, v("shadow")?)?;
            log.base = 10.0;
            chans.iter().for_each(|&c| log.params[c] = params);
            continue;
        }
        for c in chans {
            log.params[c] = [
                f("logSideSlope", 1.0)?,
                f("logSideOffset", 0.0)?,
                f("linSideSlope", 1.0)?,
                f("linSideOffset", 0.0)?,
            ];
            brk[c] = f("linSideBreak", 0.0)?;
            if let Some(v) = attr_ci(p, "linearSlope") {
                lslope.get_or_insert([0.0; 3])[c] = v.trim().parse().context("linearSlope")?;
            }
        }
    }
    if camera {
        log.lin_break = Some(brk);
        log.linear_slope = lslope;
    }
    Ok(log)
}

/// The parameters of a Cineon log, as Autodesk's older files give them.
fn cineon_log(gamma: f64, white: f64, black: f64, highlight: f64, shadow: f64) -> Result<[f64; 4]> {
    if !(gamma > 0.01 && white > black && highlight > shadow) {
        bail!("Cineon log: gamma {gamma}, refWhite {white}, refBlack {black}, highlight {highlight}, shadow {shadow}");
    }
    let (white, black) = (white / 1023.0, black / 1023.0);
    let k = 0.002 * 1023.0 / gamma;
    let gain = (highlight - shadow) / (1.0 - 10f64.powf(((black - white) * k).min(-0.0001)));
    let offset = gain - (highlight - shadow);
    Ok([1.0 / k, white, 1.0 / gain, (offset - shadow) / gain])
}

fn read_gamma(n: Node) -> Result<Gamma> {
    let style = attr_ci(n, "style").context("Exponent without style")?;
    let (style, inverse) = match style.to_ascii_lowercase().as_str() {
        "basicfwd" => (GammaStyle::Basic, false),
        "basicrev" => (GammaStyle::Basic, true),
        "basicmirrorfwd" => (GammaStyle::BasicMirror, false),
        "basicmirrorrev" => (GammaStyle::BasicMirror, true),
        "basicpassthrufwd" => (GammaStyle::BasicPassThru, false),
        "basicpassthrurev" => (GammaStyle::BasicPassThru, true),
        "moncurvefwd" => (GammaStyle::MonCurve, false),
        "moncurverev" => (GammaStyle::MonCurve, true),
        "moncurvemirrorfwd" => (GammaStyle::MonCurveMirror, false),
        "moncurvemirrorrev" => (GammaStyle::MonCurveMirror, true),
        s => bail!("Exponent style \"{s}\""),
    };
    let mut params = [[1.0, 0.0]; 4];
    for p in n
        .children()
        .filter(|c| c.is_element() && (c.tag_name().name() == "ExponentParams" || c.tag_name().name() == "GammaParams"))
    {
        let chans: Vec<usize> = match p.attribute("channel") {
            Some("R") => vec![0],
            Some("G") => vec![1],
            Some("B") => vec![2],
            Some("A") => vec![3],
            _ => vec![0, 1, 2],
        };
        let e: f64 = attr_ci(p, "exponent")
            .or(attr_ci(p, "gamma"))
            .context("exponent")?
            .trim()
            .parse()
            .context("exponent")?;
        let o: f64 = attr_ci(p, "offset")
            .map(|v| v.trim().parse())
            .transpose()
            .context("offset")?
            .unwrap_or(0.0);
        for c in chans {
            params[c] = [e, o];
        }
    }
    Ok(Gamma { style, params, inverse })
}

fn read_cdl(n: Node) -> Result<Cdl> {
    let style = attr_ci(n, "style").unwrap_or("Fwd").to_ascii_lowercase();
    let (inverse, clamp) = match style.as_str() {
        "fwd" | "v1.2_fwd" => (false, true),
        "rev" | "v1.2_rev" => (true, true),
        "fwdnoclamp" | "noclampfwd" => (false, false),
        "revnoclamp" | "noclamprev" => (true, false),
        s => bail!("ASC_CDL style \"{s}\""),
    };
    let mut c = Cdl {
        slope: [1.0; 3],
        offset: [0.0; 3],
        power: [1.0; 3],
        sat: 1.0,
        clamp,
        inverse,
    };
    if let Some(sop) = child(n, "SOPNode") {
        let three = |k: &str| -> Result<Option<[f64; 3]>> {
            match child(sop, k) {
                None => Ok(None),
                Some(e) => {
                    let v = numbers(&text_of(e))?;
                    if v.len() != 3 {
                        bail!("{k}: 3 values expected");
                    }
                    Ok(Some([v[0], v[1], v[2]]))
                }
            }
        };
        c.slope = three("Slope")?.unwrap_or(c.slope);
        c.offset = three("Offset")?.unwrap_or(c.offset);
        c.power = three("Power")?.unwrap_or(c.power);
    }
    if let Some(sat) = child(n, "SatNode") {
        c.sat = scalar(sat, "Saturation")?.unwrap_or(1.0);
    }
    Ok(c)
}

/// Sets the curves of `n` that `names` lists.
fn read_curves(n: Node, names: &[&str], curves: &mut [BSpline]) -> Result<()> {
    for e in n.children().filter(Node::is_element) {
        let Some(k) = names.iter().position(|k| e.tag_name().name().eq_ignore_ascii_case(k)) else {
            continue;
        };
        let c = &mut curves[k];
        for v in e.children().filter(Node::is_element) {
            let numbers = || -> Result<Vec<f32>> { Ok(numbers(&text_of(v))?.into_iter().map(|v| v as f32).collect()) };
            match v.tag_name().name().to_ascii_lowercase().as_str() {
                "controlpoints" => {
                    let numbers = numbers()?;
                    let (points, []) = numbers.as_chunks::<2>() else {
                        bail!("{}: an odd number of values", names[k]);
                    };
                    c.points = points.to_vec();
                    if !c.slopes.is_empty() {
                        // slopes read before their points: OpenColorIO cuts or fills them up
                        c.slopes.resize(c.points.len(), 0.0);
                    }
                }
                "slopes" => {
                    c.slopes = numbers()?;
                    if c.slopes.len() != c.points.len() {
                        bail!("{}: {} slopes for {} control points", names[k], c.slopes.len(), c.points.len());
                    }
                }
                _ => {}
            }
        }
    }
    Ok(())
}

fn read_rgb_curve(n: Node) -> Result<RgbCurve> {
    let (style, inverse) = grading_style(n)?;
    let bypass_lin_to_log = match attr_ci(n, "bypassLinToLog") {
        None => false,
        Some(s) if s.eq_ignore_ascii_case("true") => true,
        Some(s) => bail!("bypassLinToLog \"{s}\""),
    };
    let mut c = RgbCurve {
        style,
        curves: std::array::from_fn(|_| RgbCurve::neutral(style)),
        bypass_lin_to_log,
        inverse,
    };
    read_curves(n, &["Red", "Green", "Blue", "Master"], &mut c.curves)?;
    Ok(c)
}

fn read_hue_curve(n: Node) -> Result<HueCurve> {
    let (style, inverse) = grading_style(n)?;
    let mut c = HueCurve::new(style);
    c.inverse = inverse;
    c.bypass_hsy = match attr_ci(n, "hsyTransform") {
        None => false,
        Some(s) if s.eq_ignore_ascii_case("none") => true,
        Some(s) => bail!("hsyTransform \"{s}\""),
    };
    let names = ["HueHue", "HueSat", "HueLum", "LumSat", "SatSat", "LumLum", "SatLum", "HueFx"];
    read_curves(n, &names, &mut c.curves)?;
    Ok(c)
}

fn read_tone(n: Node) -> Result<Tone> {
    let (style, inverse) = grading_style(n)?;
    let mut t = Tone::new(style);
    t.inverse = inverse;
    for e in n.children().filter(Node::is_element) {
        let name = e.tag_name().name();
        let (control, start, width) = match name.to_ascii_lowercase().as_str() {
            "blacks" => (Some(&mut t.blacks), "start", "width"),
            "shadows" => (Some(&mut t.shadows), "start", "pivot"),
            "midtones" => (Some(&mut t.midtones), "center", "width"),
            "highlights" => (Some(&mut t.highlights), "start", "pivot"),
            "whites" => (Some(&mut t.whites), "start", "width"),
            "scontrast" => (None, "", ""),
            _ => continue,
        };
        let names: &[&str] = if control.is_some() {
            &["rgb", "master", start, width]
        } else {
            &["master"]
        };
        if let Some(a) = e.attributes().find(|a| !names.iter().any(|k| a.name().eq_ignore_ascii_case(k))) {
            bail!("{name}: attribute {}", a.name());
        }
        let get = |k: &str| numbers(attr_ci(e, k).with_context(|| format!("{name}: no {k}"))?);
        let one = |k: &str| match get(k)?[..] {
            [v] => Ok(v),
            _ => bail!("{name}: {k} must be a single value"),
        };
        let Some(control) = control else {
            t.s_contrast = one("master")?;
            continue;
        };
        let [r, g, b] = get("rgb")?[..] else {
            bail!("{name}: rgb must be 3 values");
        };
        *control = Control {
            rgbm: [r, g, b, one("master")?],
            start: one(start)?,
            width: one(width)?,
        };
    }
    Ok(t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smpte_clf() {
        let read = |attrs: &str| {
            let xml = format!(
                r#"<ProcessList {attrs}><Matrix inBitDepth="32f" outBitDepth="32f"><Array dim="3 3">1 0 0 0 1 0 0 0 1</Array></Matrix></ProcessList>"#
            );
            super::read(&xml, true, Interp::Linear, &super::super::no_reference)
        };
        let ns = r#"xmlns="http://www.smpte-ra.org/ns/2136-1/2024""#;
        read(ns).unwrap();
        read(r#"compCLFversion="ST2136-1:2024" id="x""#).unwrap();
        assert!(read(&format!(r#"{ns} version="2.6""#)).is_err());
    }

    #[test]
    fn matrix_and_lut() {
        let t = r#"<?xml version="1.0"?>
<ProcessList compCLFversion="3" id="x">
  <Matrix inBitDepth="10i" outBitDepth="10i"><Array dim="3 4">
     2 0 0 10.23
     0 1 0 0
     0 0 1 0 </Array></Matrix>
  <LUT1D inBitDepth="10i" outBitDepth="10i"><Array dim="2 1"> 0 1023 </Array></LUT1D>
  <LUT3D inBitDepth="10i" outBitDepth="32f"><Array dim="2 2 2 3">
  0 0 0  0 0 1  0 1 0  0 1 1  1 0 0  1 0 1  1 1 0  1 1 1 </Array></LUT3D>
</ProcessList>"#;
        let ops = read(t, true, Interp::Linear, &super::super::no_reference).unwrap();
        let p = crate::program::Programs::single(&ops).unwrap();
        let o = p.run(0, [0.25, 0.5, 0.75]);
        assert!(
            (o[0] - 0.51).abs() < 1e-5 && (o[1] - 0.5).abs() < 1e-6 && (o[2] - 0.75).abs() < 1e-6,
            "{o:?}"
        );
    }
}
