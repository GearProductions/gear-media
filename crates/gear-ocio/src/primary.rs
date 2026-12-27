//! OCIO's GradingPrimary op: brightness, contrast, gamma and the rest on log, linear or video
//! values.
//!
//! Ported from OpenColorIO 2.5 (`ops/gradingprimary`), BSD-3-Clause, Copyright Contributors to the
//! OpenColorIO Project.

use crate::curve::GradingStyle;
use anyhow::{Result, bail};

/// A control's red, green, blue and master values.
pub type Rgbm = [f64; 4];

#[derive(Clone, Debug, PartialEq)]
pub struct Primary {
    pub style: GradingStyle,
    pub brightness: Rgbm,
    pub contrast: Rgbm,
    pub gamma: Rgbm,
    pub offset: Rgbm,
    pub exposure: Rgbm,
    pub lift: Rgbm,
    pub gain: Rgbm,
    pub saturation: f64,
    pub pivot: f64,
    pub pivot_black: f64,
    pub pivot_white: f64,
    pub clamp_black: f64,
    pub clamp_white: f64,
    pub inverse: bool,
}

/// What runs on pixels, in this order (backwards when `inverse`): `v + offset`, `* exposure`,
/// a contrast, a gamma, saturation, the clamp.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Prepared {
    pub inverse: bool,
    pub offset: [f32; 3],
    pub exposure: Option<[f32; 3]>,
    /// `(v - pivot) * k + pivot`.
    pub contrast: Option<([f32; 3], f32)>,
    /// A power around 0 (linear), or between the black and white pivots: exponents, start, extent.
    pub linear_power: Option<([f32; 3], f32)>,
    pub power: Option<([f32; 3], f32, f32)>,
    pub saturation: Option<f32>,
    pub clamp: [f32; 2],
}

impl Primary {
    pub fn new(style: GradingStyle) -> Primary {
        Primary {
            style,
            brightness: [0.0; 4],
            contrast: [1.0; 4],
            gamma: [1.0; 4],
            offset: [0.0; 4],
            exposure: [0.0; 4],
            lift: [0.0; 4],
            gain: [1.0; 4],
            saturation: 1.0,
            pivot: if style == GradingStyle::Log { -0.2 } else { 0.18 },
            pivot_black: 0.0,
            pivot_white: 1.0,
            clamp_black: -f64::MAX,
            clamp_white: f64::MAX,
            inverse: false,
        }
    }

    pub fn validate(&self) -> Result<()> {
        const MIN: f64 = 0.01 - 0.000001;
        let linear = self.style == GradingStyle::Linear;
        if !linear && self.gamma.iter().any(|v| *v < MIN) {
            bail!("GradingPrimary gamma {:?} is below 0.01", self.gamma);
        }
        if linear && self.contrast.iter().any(|v| *v < MIN) {
            bail!("GradingPrimary contrast {:?} is below 0.01", self.contrast);
        }
        if self.pivot_white - self.pivot_black < MIN {
            bail!("GradingPrimary: the black pivot should be smaller than the white pivot");
        }
        if self.clamp_black > self.clamp_white {
            bail!("GradingPrimary: the black clamp should be smaller than the white clamp");
        }
        Ok(())
    }

    pub fn is_identity(&self) -> bool {
        let same = |a: Rgbm, v: f64| a == [v; 4];
        self.clamps() == (None, None)
            && self.saturation == 1.0
            && match self.style {
                GradingStyle::Log if (self.pivot_black, self.pivot_white) != (0.0, 1.0) => false,
                GradingStyle::Log => same(self.brightness, 0.0) && same(self.contrast, 1.0) && same(self.gamma, 1.0),
                GradingStyle::Linear => same(self.offset, 0.0) && same(self.exposure, 0.0) && same(self.contrast, 1.0),
                GradingStyle::Video => same(self.offset, 0.0) && same(self.lift, 0.0) && same(self.gain, 1.0) && same(self.gamma, 1.0),
            }
    }

    /// The clamp's bounds, where it has them.
    pub(crate) fn clamps(&self) -> (Option<f64>, Option<f64>) {
        (
            Some(self.clamp_black).filter(|v| *v != -f64::MAX),
            Some(self.clamp_white).filter(|v| *v != f64::MAX),
        )
    }

    pub fn mixes_channels(&self) -> bool {
        self.saturation != 1.0
    }

    /// None when it does nothing at all.
    pub(crate) fn prepare(&self) -> Option<Prepared> {
        let inv = self.inverse;
        let each = |f: &dyn Fn(usize) -> f64| [0, 1, 2].map(|c| f(c) as f32);
        let sum = |v: Rgbm, c: usize| v[3] + v[c];
        let product = |v: Rgbm, c: usize| v[3] * v[c];
        // the inverse of a control at 0 leaves the value alone
        let safe = |v: f64| if v == 0.0 { 1.0 } else { v };
        let signed = |v: [f32; 3]| if inv { v.map(|v| -v) } else { v };
        let inverse_if = |on: bool, v: f64| if on { 1.0 / v } else { v };
        let not_one = |v: [f32; 3]| (v != [1.0; 3]).then_some(v);
        let mut p = Prepared {
            inverse: inv,
            offset: [0.0; 3],
            exposure: None,
            contrast: None,
            linear_power: None,
            power: None,
            // (saturation 0 has no inverse and is left out)
            saturation: (self.saturation != 1.0 && !(inv && self.saturation == 0.0)).then(|| inverse_if(inv, self.saturation) as f32),
            clamp: [self.clamp_black, self.clamp_white].map(|v| v as f32),
        };
        let gamma = not_one(each(&|c| inverse_if(!inv, product(self.gamma, c))));
        let power = gamma.map(|g| (g, self.pivot_black as f32, self.pivot_white as f32 - self.pivot_black as f32));
        let moved = match self.style {
            GradingStyle::Log => {
                p.offset = signed(each(&|c| sum(self.brightness, c) * 6.25 / 1023.0));
                let k = each(&|c| {
                    if inv {
                        1.0 / safe(product(self.contrast, c))
                    } else {
                        product(self.contrast, c)
                    }
                });
                p.contrast = Some((k, (0.5 + self.pivot * 0.5) as f32));
                p.power = power;
                k != [1.0; 3] || power.is_some()
            }
            GradingStyle::Linear => {
                p.offset = signed(each(&|c| sum(self.offset, c)));
                let e = each(&|c| sum(self.exposure, c)).map(|e| 2f32.powf(e));
                let e = if inv { e.map(|e| 1.0 / e) } else { e };
                p.exposure = Some(e);
                let k = not_one(each(&|c| inverse_if(inv, product(self.contrast, c))));
                p.linear_power = k.map(|k| (k, (0.18 * 2f64.powf(self.pivot)) as f32));
                e != [1.0; 3] || k.is_some()
            }
            GradingStyle::Video => {
                p.offset = signed(each(&|c| self.offset[3] + self.offset[c] + self.lift[3] + self.lift[c]));
                let (black, white) = (self.pivot_black, self.pivot_white);
                let k = each(&|c| {
                    let gain = safe(product(self.gain, c));
                    if inv {
                        (white / gain + (self.lift[3] + self.lift[c] - black)) / (white - black)
                    } else {
                        (white - black) / safe(white / gain + self.lift[3] + self.lift[c] - black)
                    }
                });
                p.contrast = Some((k, black as f32));
                p.power = power;
                k != [1.0; 3] || power.is_some()
            }
        };
        (moved || self.clamps() != (None, None) || self.saturation != 1.0 || p.offset != [0.0; 3]).then_some(p)
    }

    /// Linear exposure is a slope about zero and linear contrast a signed power about zero.
    /// This gives all three styles the same steps on the shader.
    pub(crate) fn pack(&self) -> Option<Vec<f32>> {
        let p = self.prepare()?;
        let (slope, pivot) = p.contrast.unwrap_or_else(|| (p.exposure.unwrap(), 0.0));
        let (power, start, extent) = match p.linear_power {
            Some((e, pivot)) => (e, 0.0, pivot),
            None => p.power.unwrap_or(([1.0; 3], 0.0, 1.0)),
        };
        let mut d = vec![p.inverse as u32 as f32, p.saturation.unwrap_or(1.0)];
        d.extend(p.clamp.map(|x| x.clamp(-f32::MAX, f32::MAX)));
        d.extend(p.offset);
        d.extend(slope);
        d.push(pivot);
        d.extend(power);
        d.extend([start, extent]);
        Some(d)
    }
}

/// Mirror of `ocio_primary`, with the constants from [`Primary::pack`].
pub(crate) fn eval(p: &[f32], v: [f32; 3]) -> [f32; 3] {
    let (sat, pivot, start, extent) = (p[1], p[10], p[14], p[15]);
    let clamp = |v: [f32; 3]| v.map(|x| x.max(p[2]).min(p[3]));
    let saturate = |v: [f32; 3]| {
        if sat == 1.0 {
            return v;
        }
        let luma = v[0] * 0.2126 + v[1] * 0.7152 + v[2] * 0.0722;
        v.map(|x| luma + sat * (x - luma))
    };
    let power = |v: [f32; 3]| {
        if p[11..14] == [1.0; 3] {
            return v;
        }
        std::array::from_fn(|c| {
            let x = v[c] - start;
            (x.abs() / extent).powf(p[11 + c]).copysign(x) * extent + start
        })
    };
    if p[0] == 0.0 {
        let v = std::array::from_fn(|c| (v[c] + p[4 + c] - pivot) * p[7 + c] + pivot);
        clamp(saturate(power(v)))
    } else {
        let v = power(saturate(clamp(v)));
        std::array::from_fn(|c| (v[c] - pivot) * p[7 + c] + pivot + p[4 + c])
    }
}
