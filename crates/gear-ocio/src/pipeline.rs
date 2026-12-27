//! What a viewer needs from a config: the ops from a clip's colour space to the processing space
//! (the `scene_linear` role, where exposure applies), and from there through an optional look to
//! a display / view, as OCIO's legacy viewing pipeline builds them.

use crate::build;
use crate::config::{ColorSpace, Config};
use crate::ops::Op;
use anyhow::{Context, Result, anyhow};

/// The processing space: `scene_linear`, else the scene reference itself (the first colour
/// space without transforms), else the first colour space.
pub fn processing_space(cfg: &Config) -> Result<&ColorSpace> {
    cfg.role("scene_linear")
        .or_else(|| {
            cfg.colorspaces
                .iter()
                .find(|c| c.to_ref.is_none() && c.from_ref.is_none() && !c.is_data && c.reference == crate::config::Reference::Scene)
        })
        .or_else(|| cfg.colorspaces.first())
        .ok_or_else(|| anyhow!("config has no colour spaces"))
}

/// Clip colour space → processing space (data spaces pass through).
pub fn input_ops(cfg: &Config, src: &str) -> Result<Vec<Op>> {
    let ps = processing_space(cfg)?;
    let mut ops = Vec::new();
    build::colorspace_names(&mut ops, cfg, src, &ps.name, true).with_context(|| format!("\"{src}\" to \"{}\"", ps.name))?;
    Ok(build::optimize(ops))
}

/// Processing space → `look` (a look name or OCIO look string, empty for none) → `display` /
/// `view` (the view's own looks included).
pub fn view_ops(cfg: &Config, display: &str, view: &str, look: &str) -> Result<Vec<Op>> {
    let ps = processing_space(cfg)?.name.clone();
    let mut ops = Vec::new();
    if !look.trim().is_empty() {
        let t = crate::transform::Transform::new(crate::transform::Kind::Look {
            src: ps.clone(),
            dst: ps.clone(),
            looks: look.to_string(),
        });
        ops.extend(build::transform(cfg, &t, false).with_context(|| format!("look \"{look}\""))?);
    }
    build::display_view(&mut ops, cfg, &ps, display, view, false, true, false).with_context(|| format!("\"{display}\" / \"{view}\""))?;
    Ok(build::optimize(ops))
}

/// A clip colour space straight to a display / view (OCIO's DisplayViewTransform), for checks.
pub fn display_view_ops(cfg: &Config, src: &str, display: &str, view: &str) -> Result<Vec<Op>> {
    let mut ops = Vec::new();
    build::display_view(&mut ops, cfg, src, display, view, false, true, false)?;
    Ok(build::optimize(ops))
}

/// Whether the view's display colour space is data (Raw): shown without any transform.
pub fn view_is_data(cfg: &Config, display: &str, view: &str) -> bool {
    let Some(d) = cfg.display(display) else { return false };
    let Some(v) = cfg.view(d, view) else { return false };
    let n = if v.colorspace == "<USE_DISPLAY_NAME>" {
        d.name.clone()
    } else {
        v.colorspace.clone()
    };
    cfg.colorspace(&n).is_some_and(|c| c.is_data)
}

/// Clip colour space → look → display / view in one optimised list (what the viewer runs when
/// nothing happens in the processing space: exposure 0, no luminance or clipping display):
/// matrices merge and inverse pairs cancel across the two halves, as in OCIO's own processor.
pub fn fused_ops(cfg: &Config, src: &str, display: &str, view: &str, look: &str) -> Result<Vec<Op>> {
    if cfg.colorspace(src).is_some_and(|c| c.is_data) {
        return Ok(Vec::new());
    }
    let mut ops = input_ops(cfg, src)?;
    ops.extend(view_ops(cfg, display, view, look)?);
    Ok(build::optimize(ops))
}
