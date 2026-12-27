//! OCIO's GradingRGBCurve op: B-spline curves per channel and a master curve (ACES 1.x output
//! transforms use it for their tone scales).
//!
//! Ported from OpenColorIO 2.5 (`ops/gradingrgbcurve`), BSD-3-Clause, Copyright Contributors to the
//! OpenColorIO Project.

use anyhow::{Result, bail};

#[path = "curve_impl.rs"]
mod imp;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GradingStyle {
    Log,
    Linear,
    Video,
}

/// One B-spline curve: control points (x, y) and optional slopes at them (empty: computed).
#[derive(Clone, Debug, PartialEq)]
pub struct BSpline {
    pub points: Vec<[f32; 2]>,
    pub slopes: Vec<f32>,
}

impl BSpline {
    /// `rises_from`: the points may not go down, the first not below this.
    pub(crate) fn validate(&self, rises_from: Option<f32>) -> Result<()> {
        if self.points.len() < 2 {
            bail!("a grading curve needs at least 2 control points");
        }
        if self.points[0][0] < -f32::MAX || self.points.windows(2).any(|p| p[1][0] < p[0][0]) {
            bail!("a grading curve's control points must go from left to right: {:?}", self.points);
        }
        if let Some(mut last) = rises_from {
            for [_, y] in &self.points {
                if *y < last {
                    bail!("a grading curve's control points may not go down: {:?}", self.points);
                }
                last = *y;
            }
        }
        if !self.slopes.is_empty() && self.slopes.len() != self.points.len() {
            bail!("{} slopes for {} control points", self.slopes.len(), self.points.len());
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RgbCurve {
    pub style: GradingStyle,
    /// Red, green, blue, master.
    pub curves: [BSpline; 4],
    pub bypass_lin_to_log: bool,
    pub inverse: bool,
}

impl RgbCurve {
    /// All four curves are straight lines through y = x.
    pub fn is_identity(&self) -> bool {
        self.curves.iter().all(imp::is_identity)
    }

    /// No change: a straight line through the points the style's axis is usually drawn with.
    pub fn neutral(style: GradingStyle) -> BSpline {
        let points = match style {
            GradingStyle::Linear => vec![[-7.0, -7.0], [0.0, 0.0], [7.0, 7.0]],
            _ => vec![[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]],
        };
        BSpline { points, slopes: Vec::new() }
    }

    pub fn validate(&self) -> Result<()> {
        for c in &self.curves {
            c.validate(Some(-f32::MAX))?;
        }
        check_size(&pack(self), self.curves.len())
    }

    pub fn inverted(&self) -> RgbCurve {
        RgbCurve {
            inverse: !self.inverse,
            ..self.clone()
        }
    }
}

/// The parameter block the shader's `ocio_rgb_curve` reads.
pub fn pack(c: &RgbCurve) -> Vec<f32> {
    imp::pack(c)
}

/// f32 mirror of the shader's `ocio_rgb_curve(p, v)`.
pub fn eval(p: &[f32], v: [f32; 3]) -> [f32; 3] {
    imp::eval(p, v)
}

pub(crate) use imp::*;
