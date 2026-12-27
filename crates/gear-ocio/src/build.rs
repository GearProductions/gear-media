//! Transforms to ops, as OpenColorIO builds them: colour space conversions through the scene or
//! display reference (with the default view transform between the two), display / view
//! transforms with their looks, named transforms, files and built-ins.
//!
//! Ports `BuildColorSpaceOps`, `BuildDisplayOps`, `BuildLookOps` and the simple transforms'
//! builders of OpenColorIO 2.6, BSD-3-Clause, Copyright Contributors to the OpenColorIO Project.

use crate::config::{ColorSpace, Config, NamedTransform, Reference};
use crate::curve::GradingStyle;
use crate::fixed::{Fixed, FixedStyle};
use crate::formats::FileArgs;
use crate::ops::*;
use crate::transform::{Kind, NegativeStyle, Transform};
use anyhow::{Context, Result, anyhow, bail};
use std::cell::{Cell, RefCell};
use std::sync::Arc;

thread_local! {
    static DEPTH: Cell<u32> = const { Cell::new(0) };
    /// The colour spaces, looks, named and view transforms being built, outermost first (kind,
    /// lowercase name, direction).
    static BUILDING: RefCell<Vec<(&'static str, String, bool)>> = const { RefCell::new(Vec::new()) };
}

/// Builds `what` `name` (in one direction) with `f`, refused when it is already being built
/// further out: a damaged config whose transforms refer back to themselves (a colour space
/// converting through itself, two named transforms through each other) recursed until the stack
/// ran out, which ended the program.
fn entered<T>(what: &'static str, name: &str, inverse: bool, f: impl FnOnce() -> Result<T>) -> Result<T> {
    let key = (what, name.to_lowercase(), inverse);
    if BUILDING.with(|b| b.borrow().contains(&key)) {
        bail!("{what} \"{name}\" refers back to itself");
    }
    BUILDING.with(|b| b.borrow_mut().push(key));
    struct Leave;
    impl Drop for Leave {
        fn drop(&mut self) {
            BUILDING.with(|b| b.borrow_mut().pop());
        }
    }
    let _leave = Leave;
    f()
}

/// The ops of a transform in `inverse` (or forward) direction.
pub fn transform(cfg: &Config, t: &Transform, inverse: bool) -> Result<Vec<Op>> {
    let mut ops = Vec::new();
    push_transform(&mut ops, cfg, t, inverse)?;
    Ok(ops)
}

fn push_transform(ops: &mut Vec<Op>, cfg: &Config, t: &Transform, inverse: bool) -> Result<()> {
    // OCIO counts groups too, even when no named transform refers back to itself.
    let depth = DEPTH.get();
    if depth > 32 {
        bail!("more than 33 nested transforms");
    }
    let first = ops.len();
    DEPTH.set(depth + 1);
    let result = push_kind(ops, cfg, t, inverse);
    DEPTH.set(depth);
    result?;
    ops[first..].iter().try_for_each(Op::validate)
}

fn push_kind(ops: &mut Vec<Op>, cfg: &Config, t: &Transform, inverse: bool) -> Result<()> {
    let inv = inverse != t.inverse;
    match &t.kind {
        Kind::Group(children) => {
            if inv {
                for c in children.iter().rev() {
                    push_transform(ops, cfg, c, true)?;
                }
            } else {
                for c in children {
                    push_transform(ops, cfg, c, false)?;
                }
            }
        }
        Kind::Matrix { m, offset } => {
            let mat = Matrix::new(*m, *offset);
            ops.push(Op::Matrix(if inv {
                mat.inverse().ok_or_else(|| anyhow!("singular matrix cannot be inverted"))?
            } else {
                mat
            }));
        }
        Kind::Exponent { value, style } => {
            // v1 configs: a plain clamped exponent whatever the style
            let style = if cfg.version.0 < 2 {
                GammaStyle::Exponent
            } else {
                match style {
                    NegativeStyle::Mirror => GammaStyle::BasicMirror,
                    NegativeStyle::PassThru => GammaStyle::BasicPassThru,
                    _ => GammaStyle::Basic,
                }
            };
            let p = value.map(|v| [v, 0.0]);
            ops.push(Op::Gamma(Gamma {
                style,
                params: p,
                inverse: inv,
            }));
        }
        Kind::ExponentWithLinear { gamma, offset, style } => {
            let style = if *style == NegativeStyle::Mirror {
                GammaStyle::MonCurveMirror
            } else {
                GammaStyle::MonCurve
            };
            let mut p = [[0.0; 2]; 4];
            for c in 0..4 {
                p[c] = [gamma[c], offset[c]];
            }
            ops.push(Op::Gamma(Gamma {
                style,
                params: p,
                inverse: inv,
            }));
        }
        Kind::Log { base } => ops.push(Op::Log(Log::plain(*base, inv))),
        Kind::LogAffine {
            base,
            log_slope,
            log_offset,
            lin_slope,
            lin_offset,
        } => {
            let params = [0, 1, 2].map(|c| [log_slope[c], log_offset[c], lin_slope[c], lin_offset[c]]);
            ops.push(Op::Log(Log {
                base: *base,
                params,
                lin_break: None,
                linear_slope: None,
                inverse: inv,
            }));
        }
        Kind::LogCamera {
            base,
            log_slope,
            log_offset,
            lin_slope,
            lin_offset,
            lin_break,
            linear_slope,
        } => {
            let params = [0, 1, 2].map(|c| [log_slope[c], log_offset[c], lin_slope[c], lin_offset[c]]);
            ops.push(Op::Log(Log {
                base: *base,
                params,
                lin_break: Some(*lin_break),
                linear_slope: *linear_slope,
                inverse: inv,
            }));
        }
        Kind::Range {
            min_in,
            max_in,
            min_out,
            max_out,
            clamp,
        } => {
            let mut r = Range::new(*min_in, *max_in, *min_out, *max_out);
            r.clamp = *clamp;
            r.validate()?;
            let r = if inv { r.inverse() } else { r };
            r.validate()?;
            if !r.clamp {
                let (s, o, _, _) = r.eval_params();
                ops.push(Op::Matrix(Matrix::scale_offset([s, s, s, 1.0], [o, o, o, 0.0])));
            } else {
                ops.push(Op::Range(r));
            }
        }
        Kind::Cdl {
            slope,
            offset,
            power,
            sat,
            clamp,
        } => {
            let cdl = Cdl {
                slope: *slope,
                offset: *offset,
                power: *power,
                sat: *sat,
                clamp: *clamp,
                inverse: inv,
            };
            ops.extend(cdl.ops(cfg.version.0)?);
        }
        Kind::FixedFunction { style, params } => {
            let s = FixedStyle::from_config_name(style).ok_or_else(|| anyhow!("fixed function style \"{style}\""))?;
            if s == FixedStyle::AcesRgbToHmj20 {
                version(cfg, "FixedFunction", (2, 6))?;
            }
            let f = Fixed::new(s, params.clone())?;
            ops.push(Op::Fixed(if inv { f.inverse()? } else { f }));
        }
        Kind::Builtin { style } => {
            if style.eq_ignore_ascii_case("APPLE_LOG-APPLEWG_to_ACES2065-1") {
                version(cfg, "Builtin", (2, 6))?;
            }
            let b = crate::builtins::ops(style)?;
            if inv {
                ops.extend(invert_ops(&b)?);
            } else {
                ops.extend(b.iter().cloned());
            }
        }
        Kind::ColorSpace { src, dst, data_bypass } => {
            let (s, d) = if inv { (dst, src) } else { (src, dst) };
            colorspace_names(ops, cfg, s, d, *data_bypass)?;
        }
        Kind::DisplayView {
            src,
            display,
            view,
            looks_bypass,
            data_bypass,
        } => {
            display_view(ops, cfg, src, display, view, *looks_bypass, *data_bypass, inv)?;
        }
        Kind::Look { src, dst, looks } => {
            let (mut s, mut d) = (cs(cfg, src)?, cs(cfg, dst)?);
            let mut options = parse_looks(looks)?;
            if inv {
                std::mem::swap(&mut s, &mut d);
                for o in options.iter_mut() {
                    o.reverse();
                    for t in o.iter_mut() {
                        t.1 = !t.1;
                    }
                }
            }
            let mut cur = Some(s);
            look_ops(ops, cfg, &mut cur, &options)?;
            let cur = cur.unwrap();
            if cur.name != d.name {
                colorspaces(ops, cfg, cur, d, true)?;
            }
        }
        Kind::File {
            src,
            cccid,
            interp,
            cdl_clamp,
        } => {
            let args = FileArgs {
                cccid: cfg.resolve_vars(cccid),
                interp: *interp,
                cdl_clamp: *cdl_clamp,
                ..Default::default()
            };
            let file_ops = file(cfg, src, &args)?;
            if inv {
                ops.extend(invert_ops(&file_ops).with_context(|| src.clone())?);
            } else {
                ops.extend(file_ops.iter().cloned());
            }
        }
        Kind::Allocation { lg2, vars } => allocation(ops, *lg2, vars, inv)?,
        Kind::ExposureContrast {
            style,
            exposure,
            contrast,
            gamma,
            pivot,
            log_exposure_step,
            log_mid_gray,
        } => {
            ops.push(Op::ExposureContrast(ExposureContrast {
                style: *style,
                exposure: *exposure,
                contrast: *contrast,
                gamma: *gamma,
                pivot: *pivot,
                log_exposure_step: *log_exposure_step,
                log_mid_gray: *log_mid_gray,
                inverse: inv,
            }));
        }
        Kind::Primary(p) => {
            version(cfg, "GradingPrimary", (2, 0))?;
            ops.push(Op::Primary(Box::new(Primary {
                inverse: inv,
                ..(**p).clone()
            })));
        }
        Kind::RgbCurve(c) => {
            version(cfg, "GradingRGBCurve", (2, 0))?;
            ops.push(Op::RgbCurve(Arc::new(RgbCurve {
                inverse: inv,
                ..(**c).clone()
            })));
        }
        Kind::Tone(tone) => {
            version(cfg, "GradingTone", (2, 0))?;
            ops.push(Op::Tone(Box::new(Tone {
                inverse: inv,
                ..(**tone).clone()
            })));
        }
        Kind::HueCurve(c) => {
            // (OpenColorIO lets version 1 pass)
            if cfg.version.0 == 2 {
                version(cfg, "GradingHueCurve", (2, 5))?;
            }
            ops.push(Op::HueCurve(Arc::new(HueCurve {
                inverse: inv,
                ..(**c).clone()
            })));
        }
        Kind::Unsupported(n) => bail!("{n} is not supported"),
    }
    Ok(())
}

/// Refuses a transform that the config's version does not have yet.
fn version(cfg: &Config, transform: &str, since: (u32, u32)) -> Result<()> {
    if cfg.version < since {
        bail!("{transform}Transform needs config version {}.{}", since.0, since.1);
    }
    Ok(())
}

/// A file's ops, with those of the files it refers to.
pub fn file(cfg: &Config, src: &str, args: &FileArgs) -> Result<Arc<Vec<Op>>> {
    let path = cfg.find_file(src)?;
    let args = FileArgs {
        ocio1: cfg.version.0 < 2,
        ..args.clone()
    };
    entered("file", &path.to_string_lossy(), false, || {
        crate::formats::read(&path, &args, &|src| file(cfg, src, &FileArgs::default()))
    })
}

/// OCIO's AllocationOp: a fit of [min, max] to [0, 1], after a log2 for `lg2`.
fn allocation(ops: &mut Vec<Op>, lg2: bool, vars: &[f64], inv: bool) -> Result<()> {
    let (mut lo, mut hi) = if lg2 { (-10.0, 6.0) } else { (0.0, 1.0) };
    if vars.len() >= 2 {
        (lo, hi) = (vars[0], vars[1]);
    }
    // (as OCIO: a difference within two steps of a 32-bit zero)
    if ((hi - lo) as f32).abs().to_bits() <= 2 {
        bail!("allocation from {lo} to {hi}");
    }
    let s = 1.0 / (hi - lo);
    let fit = Matrix::scale_offset([s, s, s, 1.0], [-lo * s, -lo * s, -lo * s, 0.0]);
    let log = Log {
        base: 2.0,
        params: [[1.0, 0.0, 1.0, if vars.len() >= 3 { vars[2] } else { 0.0 }]; 3],
        lin_break: None,
        linear_slope: None,
        inverse: inv,
    };
    if !lg2 {
        ops.push(Op::Matrix(if inv { fit.inverse().unwrap() } else { fit }));
    } else if !inv {
        ops.push(Op::Log(log));
        ops.push(Op::Matrix(fit));
    } else {
        ops.push(Op::Matrix(fit.inverse().unwrap()));
        ops.push(Op::Log(log));
    }
    Ok(())
}

fn cs<'a>(cfg: &'a Config, name: &str) -> Result<&'a ColorSpace> {
    let n = cfg.resolve_vars(name);
    cfg.colorspace(&n).ok_or_else(|| anyhow!("colour space \"{n}\" not found"))
}

/// A named transform in the direction asked (its own transform, else the other one inverted).
fn named(ops: &mut Vec<Op>, cfg: &Config, nt: &NamedTransform, inverse: bool) -> Result<()> {
    let (own, other) = if inverse {
        (&nt.inverse_transform, &nt.transform)
    } else {
        (&nt.transform, &nt.inverse_transform)
    };
    entered("named transform", &nt.name, inverse, || match (own, other) {
        (Some(t), _) => push_transform(ops, cfg, t, false),
        (None, Some(t)) => push_transform(ops, cfg, t, true),
        _ => bail!("named transform \"{}\" has no transform", nt.name),
    })
}

/// ColorSpaceTransform between names (colour spaces, aliases, roles or named transforms).
pub fn colorspace_names(ops: &mut Vec<Op>, cfg: &Config, src: &str, dst: &str, data_bypass: bool) -> Result<()> {
    let (s, d) = (cfg.resolve_vars(src), cfg.resolve_vars(dst));
    let (scs, dcs) = (cfg.colorspace(&s), cfg.colorspace(&d));
    let (snt, dnt) = (
        if scs.is_none() { cfg.named_transform(&s) } else { None },
        if dcs.is_none() { cfg.named_transform(&d) } else { None },
    );
    if scs.is_none() && snt.is_none() {
        bail!("colour space \"{s}\" not found");
    }
    if dcs.is_none() && dnt.is_none() {
        bail!("colour space \"{d}\" not found");
    }
    if snt.is_some() || dnt.is_some() {
        if let Some(n) = snt {
            named(ops, cfg, n, false)?;
        }
        if let Some(n) = dnt {
            named(ops, cfg, n, true)?;
        }
        return Ok(());
    }
    colorspaces(ops, cfg, scs.unwrap(), dcs.unwrap(), data_bypass)
}

/// `BuildColorSpaceOps`: src → its reference → (scene / display bridge) → dst.
pub fn colorspaces(ops: &mut Vec<Op>, cfg: &Config, src: &ColorSpace, dst: &ColorSpace, data_bypass: bool) -> Result<()> {
    if src.name.eq_ignore_ascii_case(&dst.name) || (!src.equality_group.is_empty() && src.equality_group == dst.equality_group) {
        return Ok(());
    }
    if data_bypass && (src.is_data || dst.is_data) {
        return Ok(());
    }
    to_reference(ops, cfg, src, data_bypass)?;
    reference_bridge(ops, cfg, src.reference, dst.reference)?;
    from_reference(ops, cfg, dst, data_bypass)
}

pub fn to_reference(ops: &mut Vec<Op>, cfg: &Config, c: &ColorSpace, data_bypass: bool) -> Result<()> {
    if data_bypass && c.is_data {
        return Ok(());
    }
    let r = entered("colour space", &c.name, false, || match (&c.to_ref, &c.from_ref) {
        (Some(t), _) => push_transform(ops, cfg, t, false),
        (None, Some(t)) => push_transform(ops, cfg, t, true),
        _ => Ok(()),
    });
    r.with_context(|| format!("colour space \"{}\"", c.name))
}

pub fn from_reference(ops: &mut Vec<Op>, cfg: &Config, c: &ColorSpace, data_bypass: bool) -> Result<()> {
    if data_bypass && c.is_data {
        return Ok(());
    }
    let r = entered("colour space", &c.name, true, || match (&c.from_ref, &c.to_ref) {
        (Some(t), _) => push_transform(ops, cfg, t, false),
        (None, Some(t)) => push_transform(ops, cfg, t, true),
        _ => Ok(()),
    });
    r.with_context(|| format!("colour space \"{}\"", c.name))
}

/// OCIO's `isColorSpaceLinear`: light on the given reference's side. Taken from the space's encoding,
/// else measured on a dark and a bright value of white, red, green and blue.
pub fn is_linear(cfg: &Config, c: &ColorSpace, reference: Reference) -> Result<bool> {
    if c.is_data || c.reference != reference {
        return Ok(false);
    }
    if !c.encoding.is_empty() {
        let linear = if reference == Reference::Scene {
            "scene-linear"
        } else {
            "display-linear"
        };
        return Ok(c.encoding.eq_ignore_ascii_case(linear));
    }
    let mut ops = Vec::new();
    if c.to_ref.is_some() {
        to_reference(&mut ops, cfg, c, false)?;
    } else {
        from_reference(&mut ops, cfg, c, false)?;
    }
    let p = crate::cpu::Processor::new(&ops)?;
    Ok([[1.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0f32]].iter().all(|v| {
        let (dark, bright) = (p.eval(v.map(|x| x * 0.0625)), p.eval(v.map(|x| x * 4.0)));
        (0..3).all(|i| (dark[i] * 64.0 - bright[i]).abs() <= 1e-5)
    }))
}

/// `BuildReferenceConversionOps`: scene ↔ display reference through the default view transform.
pub fn reference_bridge(ops: &mut Vec<Op>, cfg: &Config, from: Reference, to: Reference) -> Result<()> {
    if from == to {
        return Ok(());
    }
    let vt = cfg
        .default_scene_to_display()
        .context("no view transform between the scene and display references")?;
    let r = entered("view transform", &vt.name, from != Reference::Scene, || {
        if from == Reference::Scene {
            match (&vt.from_ref, &vt.to_ref) {
                (Some(t), _) => push_transform(ops, cfg, t, false),
                (None, Some(t)) => push_transform(ops, cfg, t, true),
                _ => Ok(()),
            }
        } else {
            match (&vt.to_ref, &vt.from_ref) {
                (Some(t), _) => push_transform(ops, cfg, t, false),
                (None, Some(t)) => push_transform(ops, cfg, t, true),
                _ => Ok(()),
            }
        }
    });
    r.with_context(|| format!("view transform \"{}\"", vt.name))
}

/// Look tokens of each option (`|` separates fallbacks): (name, inverse).
pub fn parse_looks(s: &str) -> Result<Vec<Vec<(String, bool)>>> {
    let mut out = Vec::new();
    for opt in s.split('|') {
        let mut toks = Vec::new();
        for t in opt.split([',', ':']).map(str::trim).filter(|t| !t.is_empty()) {
            if let Some(n) = t.strip_prefix('-') {
                toks.push((n.trim().to_string(), true));
            } else {
                toks.push((t.trim_start_matches('+').trim().to_string(), false));
            }
        }
        out.push(toks);
    }
    out.retain(|o| !o.is_empty());
    Ok(out)
}

/// `BuildLookOps` with fallbacks: the first option that builds; `cur` becomes the last look's
/// process space.
fn look_ops<'a>(ops: &mut Vec<Op>, cfg: &'a Config, cur: &mut Option<&'a ColorSpace>, options: &[Vec<(String, bool)>]) -> Result<()> {
    let mut last_err = None;
    for opt in options {
        let mut tmp = Vec::new();
        let mut c = *cur;
        match run_looks(&mut tmp, cfg, &mut c, opt) {
            Ok(()) => {
                ops.extend(tmp);
                *cur = c;
                return Ok(());
            }
            Err(e) => last_err = Some(e),
        }
    }
    match last_err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

fn run_looks<'a>(ops: &mut Vec<Op>, cfg: &'a Config, cur: &mut Option<&'a ColorSpace>, toks: &[(String, bool)]) -> Result<()> {
    for (name, inverse) in toks {
        let look = cfg.look(name).ok_or_else(|| anyhow!("look \"{name}\" not found"))?;
        let mut lops = Vec::new();
        entered("look", &look.name, *inverse, || {
            match (inverse, &look.transform, &look.inverse_transform) {
                (false, Some(t), _) => push_transform(&mut lops, cfg, t, false),
                (false, None, Some(t)) => push_transform(&mut lops, cfg, t, true),
                (true, _, Some(t)) => push_transform(&mut lops, cfg, t, false),
                (true, Some(t), None) => push_transform(&mut lops, cfg, t, true),
                _ => Ok(()),
            }
        })?;
        let ps = cfg
            .colorspace(&look.process_space)
            .ok_or_else(|| anyhow!("look \"{name}\": process space \"{}\" not found", look.process_space))?;
        let c = cur.unwrap_or(ps);
        if c.name != ps.name {
            colorspaces(ops, cfg, c, ps, true)?;
        }
        *cur = Some(ps);
        ops.extend(lops);
    }
    Ok(())
}

/// `BuildDisplayOps`.
#[allow(clippy::too_many_arguments)]
pub fn display_view(
    ops: &mut Vec<Op>,
    cfg: &Config,
    src: &str,
    display: &str,
    view: &str,
    looks_bypass: bool,
    data_bypass: bool,
    inverse: bool,
) -> Result<()> {
    let src_cs = cs(cfg, src)?;
    let d = cfg.display(display).ok_or_else(|| anyhow!("display \"{display}\" not found"))?;
    let v = cfg.view(d, view).ok_or_else(|| anyhow!("display \"{display}\" has no view \"{view}\""))?;
    let (vt, vnt) = match &v.view_transform {
        None => (None, None),
        Some(n) => match cfg.view_transform(n) {
            Some(t) => (Some(t), None),
            None => (
                None,
                Some(cfg.named_transform(n).ok_or_else(|| anyhow!("view transform \"{n}\" not found"))?),
            ),
        },
    };
    let dcs_name = v.colorspace_name(d);
    let dcs = cfg.colorspace(dcs_name);
    let cs_nt = if dcs.is_none() {
        if vt.is_some() || vnt.is_some() {
            bail!("view \"{view}\": display colour space \"{dcs_name}\" not found");
        }
        Some(
            cfg.named_transform(dcs_name)
                .ok_or_else(|| anyhow!("view \"{view}\": \"{dcs_name}\" is neither a colour space nor a named transform"))?,
        )
    } else {
        None
    };
    if data_bypass && (src_cs.is_data || dcs.is_some_and(|c| c.is_data)) {
        return Ok(());
    }
    let looks = if looks_bypass || v.looks.trim().is_empty() {
        Vec::new()
    } else {
        parse_looks(&v.looks)?
    };
    if !inverse {
        let mut cur = Some(src_cs);
        if !looks.is_empty() {
            look_ops(ops, cfg, &mut cur, &looks)?;
        }
        let cur = cur.unwrap();
        if let Some(n) = cs_nt {
            named(ops, cfg, n, false)?;
        } else if let Some(n) = vnt {
            named(ops, cfg, n, false)?;
            from_reference(ops, cfg, dcs.unwrap(), data_bypass)?;
        } else if let Some(vt) = vt {
            to_reference(ops, cfg, cur, data_bypass)?;
            reference_bridge(ops, cfg, cur.reference, vt.reference)?;
            let r = entered("view transform", &vt.name, false, || match (&vt.from_ref, &vt.to_ref) {
                (Some(t), _) => push_transform(ops, cfg, t, false),
                (None, Some(t)) => push_transform(ops, cfg, t, true),
                _ => bail!("view transform \"{}\" has no transform", vt.name),
            });
            r.with_context(|| format!("view transform \"{}\"", vt.name))?;
            from_reference(ops, cfg, dcs.unwrap(), data_bypass)?;
        } else {
            colorspaces(ops, cfg, cur, dcs.unwrap(), data_bypass)?;
        }
    } else {
        // display code values back to the source
        let mut vt_src = src_cs;
        if !looks.is_empty() {
            let mut c: Option<&ColorSpace> = None;
            look_ops(&mut Vec::new(), cfg, &mut c, &looks)?;
            if let Some(c) = c {
                vt_src = c;
            }
        }
        if let Some(n) = cs_nt {
            named(ops, cfg, n, true)?;
        } else if let Some(n) = vnt {
            to_reference(ops, cfg, dcs.unwrap(), data_bypass)?;
            named(ops, cfg, n, true)?;
        } else if let Some(vt) = vt {
            to_reference(ops, cfg, dcs.unwrap(), data_bypass)?;
            entered("view transform", &vt.name, true, || match (&vt.to_ref, &vt.from_ref) {
                (Some(t), _) => push_transform(ops, cfg, t, false),
                (None, Some(t)) => push_transform(ops, cfg, t, true),
                _ => bail!("view transform \"{}\" has no transform", vt.name),
            })?;
            reference_bridge(ops, cfg, vt.reference, vt_src.reference)?;
            from_reference(ops, cfg, vt_src, data_bypass)?;
        } else {
            colorspaces(ops, cfg, dcs.unwrap(), vt_src, data_bypass)?;
        }
        if !looks.is_empty() {
            let rev: Vec<Vec<(String, bool)>> = looks.iter().map(|o| o.iter().rev().map(|(n, i)| (n.clone(), !i)).collect()).collect();
            let mut cur = Some(vt_src);
            look_ops(ops, cfg, &mut cur, &rev)?;
            colorspaces(ops, cfg, cur.unwrap(), src_cs, data_bypass)?;
        }
    }
    Ok(())
}

/// OCIO's lossless optimisation, in its order: drops ops that do nothing, replaces ops by simpler
/// ones (a CDL without a power by matrices, an identity by the clamp it still does), removes an op
/// followed by its inverse, and merges neighbours (matrices in f64, cleaned up as OCIO does;
/// powers; ranges), until nothing changes.
pub fn optimize(ops: Vec<Op>) -> Vec<Op> {
    let Ok(ops) = passes::<std::convert::Infallible>(ops, |_, _| Ok(None));
    ops
}

/// OCIO's default optimisation for its CPU processor: [`optimize`], with neighbouring 1D LUTs
/// merged into one and inverse LUTs resampled into forward ones.
pub fn optimize_cpu(mut ops: Vec<Op>) -> Result<Vec<Op>> {
    // (merging looks into 1D LUTs before the processor does)
    ops.iter().filter(|o| matches!(o, Op::Lut1d(_))).try_for_each(Op::validate)?;
    let luts = |a: &Op, b: &Op| match (a, b) {
        (Op::Lut1d(a), Op::Lut1d(b)) if !a.hue_adjust && !b.hue_adjust => crate::lut::compose(a, b).map(|l| Some(vec![Op::Lut1d(Arc::new(l))])),
        _ => Ok(None),
    };
    loop {
        ops = passes(ops, luts)?;
        let mut inverses = 0;
        for op in ops.iter_mut() {
            match op {
                Op::Lut1d(l) if l.inverse => *op = Op::Lut1d(Arc::new(crate::lut::fast_inverse(l))),
                Op::Lut3d(l) if l.inverse => *op = Op::Lut3d(Arc::new(crate::lut3d_inv::fast_inverse(l))),
                _ => continue,
            }
            inverses += 1;
        }
        if inverses == 0 {
            return Ok(ops);
        }
    }
}

/// The passes of OCIO's `OpRcPtrVec::optimize`; `merge` merges more pairs than `Op::then` does.
fn passes<E>(mut ops: Vec<Op>, merge: impl Fn(&Op, &Op) -> Result<Option<Vec<Op>>, E>) -> Result<Vec<Op>, E> {
    loop {
        let before = ops.len();
        ops.retain(|o| !o.is_identity());
        let mut changed = ops.len() != before;
        ops = ops
            .into_iter()
            .flat_map(|o| match o.simpler() {
                Some(s) => {
                    changed = true;
                    s
                }
                None => vec![o],
            })
            .collect();
        // an op and its inverse, from the inside of a nest (A B B' A') outwards
        let mut i = 0;
        while i + 1 < ops.len() {
            match pair_replacement(&ops[i], &ops[i + 1]) {
                Some(r) => {
                    changed = true;
                    let clamps = !r.is_empty();
                    ops.splice(i..i + 2, r);
                    i = if clamps { i + 1 } else { i.saturating_sub(1) };
                }
                None => i += 1,
            }
        }
        // one merge only, then look for inverses again: removing a pair is better than merging it
        let merged = (1..ops.len()).find_map(|i| {
            let (a, b) = (&ops[i - 1], &ops[i]);
            let r = a.then(b).map(Ok).or_else(|| merge(a, b).transpose())?;
            Some(r.map(|r| (i - 1, r)))
        });
        if let Some((i, r)) = merged.transpose()? {
            changed = true;
            ops.splice(i..i + 2, r);
        }
        if !changed {
            return Ok(ops);
        }
    }
}

/// When `b` undoes `a`: what the pair still does (OCIO's `getIdentityReplacement`).
fn pair_replacement(a: &Op, b: &Op) -> Option<Vec<Op>> {
    let min_clamp = |m: f64| vec![Op::Range(Range::new(Some(m), None, Some(m), None))];
    match (a, b) {
        (Op::Gamma(x), Op::Gamma(y)) if x.style == y.style && x.style != GammaStyle::Exponent && x.params == y.params && x.inverse != y.inverse => {
            Some(if x.style == GammaStyle::Basic { min_clamp(0.0) } else { Vec::new() })
        }
        (Op::Log(x), Op::Log(y)) if *y == x.inverted() => {
            let equal = x.params[0] == x.params[1] && x.params[0] == x.params[2];
            if !equal {
                return None;
            }
            Some(if x.inverse || x.lin_break.is_some() {
                Vec::new()
            } else if x.is_plain() {
                min_clamp(0.0)
            } else {
                min_clamp(-x.params[0][3] / x.params[0][2])
            })
        }
        (Op::Cdl(x), Op::Cdl(y))
            if x.inverse != y.inverse
                && Cdl {
                    inverse: x.inverse,
                    ..y.clone()
                } == *x =>
        {
            Some(if x.clamp { vec![Op::Range(Range::unit())] } else { Vec::new() })
        }
        (Op::Fixed(x), Op::Fixed(y)) if x.style.inverse() == y.style && x.params == y.params => Some(Vec::new()),
        (Op::RgbCurve(x), Op::RgbCurve(y)) if **y == x.inverted() => Some(Vec::new()),
        // (between two of them OpenColorIO looks at bypass_hsy for linear values only)
        (Op::HueCurve(x), Op::HueCurve(y))
            if (HueCurve {
                bypass_hsy: if x.style == GradingStyle::Linear { y.bypass_hsy } else { x.bypass_hsy },
                ..(**y).clone()
            }) == x.inverted() =>
        {
            Some(Vec::new())
        }
        (Op::Tone(x), Op::Tone(y))
            if x.inverse != y.inverse
                && (Tone {
                    inverse: x.inverse,
                    ..(**y).clone()
                }) == **x =>
        {
            Some(Vec::new())
        }
        (Op::Primary(x), Op::Primary(y))
            if x.inverse != y.inverse
                && (Primary {
                    inverse: x.inverse,
                    ..(**y).clone()
                }) == **x =>
        {
            let (lo, hi) = x.clamps();
            Some(if (lo, hi) == (None, None) {
                Vec::new()
            } else {
                vec![Op::Range(Range::new(lo, hi, lo, hi))]
            })
        }
        (Op::ExposureContrast(x), Op::ExposureContrast(y))
            if x.inverse != y.inverse
                && ExposureContrast {
                    inverse: x.inverse,
                    ..y.clone()
                } == *x =>
        {
            Some(Vec::new())
        }
        (Op::Lut1d(x), Op::Lut1d(y))
            if x.inverse != y.inverse
                && x.half_domain == y.half_domain
                && x.hue_adjust == y.hue_adjust
                && (Arc::ptr_eq(x, y) || x.values == y.values) =>
        {
            let (domain, range) = crate::lut::invertible(x)?;
            if x.half_domain {
                return Some(Vec::new());
            }
            // forward first limits to the domain, inverse first to what the LUT can give
            let (lo, hi) = if x.inverse { range } else { domain };
            Some(vec![Op::Range(Range::new(Some(lo), Some(hi), Some(lo), Some(hi)))])
        }
        (Op::Lut3d(x), Op::Lut3d(y)) if x.inverse != y.inverse && x.n == y.n && (Arc::ptr_eq(x, y) || x.values == y.values) => {
            Some(vec![Op::Range(Range::unit())])
        }
        _ => None,
    }
}

/// Ops shared through `Arc`s are cheap to clone; keep the type in sight for callers.
pub type Ops = Arc<Vec<Op>>;
