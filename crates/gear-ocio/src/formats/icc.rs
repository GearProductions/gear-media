//! ICC display profiles of the matrix and curve kind (`.icc`, `.icm`, `.pf`): from CIE XYZ (D65) to
//! the display's code values.
//!
//! Follows OpenColorIO 2.5's reader (`FileFormatICC.cpp`), BSD-3-Clause, Copyright Contributors to
//! the OpenColorIO Project, which reads them with the ICC's SampleICC (see NOTICE).

use super::cube::text::lut1d;
use crate::ops::{BitDepth, Gamma, GammaStyle, Matrix, Op};
use anyhow::{Context, Result, bail};

#[rustfmt::skip]
const D50_TO_D65: [f64; 16] = [
     0.955509474537, -0.023074829492, 0.063312392987, 0.0,
    -0.028327238868,  1.00994465504,  0.021055592145, 0.0,
     0.012329273379, -0.020536209966, 1.33072998567,  0.0,
     0.0,             0.0,            0.0,            1.0,
];

enum Curve {
    /// `para`: the function's number and its parameters.
    Parametric(u16, Vec<f32>),
    Table(Vec<u16>),
}

pub fn read(b: &[u8]) -> Result<Vec<Op>> {
    let u16_at = |p: usize| b.get(p..p + 2).map(|v| u16::from_be_bytes([v[0], v[1]]));
    let u32_at = |p: usize| b.get(p..p + 4).map(|v| u32::from_be_bytes([v[0], v[1], v[2], v[3]]));
    if b.get(36..40) != Some(b"acsp") {
        bail!("not an ICC profile");
    }
    let tags = u32_at(128).filter(|n| *n <= 100).context("ICC tag table")? as usize;
    let tag = |sig: &[u8; 4]| {
        let e = (0..tags).map(|i| 132 + i * 12).find(|&e| b.get(e..e + 4) == Some(sig))?;
        let (at, len) = (u32_at(e + 4)? as usize, u32_at(e + 8)? as usize);
        b.get(at..at.checked_add(len)?).map(|t| (at, t))
    };
    let fixed = |p: usize| u32_at(p).map(|v| v as i32);
    let mut m = Matrix::IDENTITY;
    for (c, sig) in [b"rXYZ", b"gXYZ", b"bXYZ"].into_iter().enumerate() {
        let (at, _) = tag(sig)
            .filter(|(_, t)| t.starts_with(b"XYZ "))
            .context("only ICC profiles made of a matrix and curves are supported")?;
        for r in 0..3 {
            m[r * 4 + c] = fixed(at + 8 + r * 4).context("ICC matrix")? as f64 / 65536.0;
        }
    }
    let curve = |sig| {
        let (at, t) = tag(sig)?;
        if t.starts_with(b"para") {
            let f = u16_at(at + 8)?;
            let n = *[1, 3, 4, 5, 7].get(f as usize)?;
            let p = (0..n).map(|i| fixed(at + 12 + i * 4).map(|v| (v as f64 / 65536.0) as f32));
            Some(Curve::Parametric(f, p.collect::<Option<_>>()?))
        } else if t.starts_with(b"curv") {
            let n = u32_at(at + 8)? as usize;
            let v = b.get(at + 12..at.checked_add(12)?.checked_add(n.checked_mul(2)?)?)?;
            Some(Curve::Table(v.as_chunks::<2>().0.iter().map(|v| u16::from_be_bytes(*v)).collect()))
        } else {
            None
        }
    };
    let mut curves = Vec::new();
    for sig in [b"rTRC", b"gTRC", b"bTRC"] {
        curves.push(curve(sig).context("ICC curve")?);
    }
    let gamma = |g: [f32; 3]| {
        let g = g.map(|g| [g as f64, 0.0]);
        Op::Gamma(Gamma {
            style: GammaStyle::BasicMirror,
            params: [g[0], g[1], g[2], [1.0, 0.0]],
            inverse: true,
        })
    };
    let last = match &curves[..] {
        [Curve::Parametric(f, r), Curve::Parametric(f1, g), Curve::Parametric(f2, b)] if f == f1 && f == f2 => {
            for p in [r, g, b] {
                check(*f, p)?;
            }
            if *f == 0 {
                gamma([r[0], g[0], b[0]])
            } else {
                let v = |i: usize| i as f32 / 1023.0;
                lut1d((0..1024).map(|i| [r, g, b].map(|p| parametric(v(i), *f, p))).collect(), BitDepth::F32)?.inverse()?
            }
        }
        [Curve::Table(r), Curve::Table(g), Curve::Table(b)] if r.len() == g.len() && r.len() == b.len() => match r.len() {
            0 => bail!("ICC curves with no values"),
            // one value is a gamma, as an 8.8 fixed-point number
            1 => gamma([r[0], g[0], b[0]].map(|v| v as f32 / 65535.0 * 65535.0 / 256.0)),
            n => lut1d((0..n).map(|i| [r[i], g[i], b[i]].map(|v| v as f32 / 65535.0)).collect(), BitDepth::U16)?.inverse()?,
        },
        _ => bail!("the ICC profile's three curves are not of the same kind"),
    };
    let inverse = |m: [f64; 16]| Matrix::new(m, [0.0; 4]).inverse().map(Op::Matrix).context("singular ICC matrix");
    Ok(vec![inverse(D50_TO_D65)?, inverse(m)?, last])
}

/// Refuses curves that go down or are not defined everywhere.
fn check(f: u16, p: &[f32]) -> Result<()> {
    let round = |v: f32| (v * 1023.0).round();
    let bad = p[0] <= 0.0
        || f != 0 && p[1] <= 0.0
        || f >= 3 && {
            let (g, a, b, c, d) = (p[0], p[1], p[2], p[3], p[4]);
            let (e, f) = if f == 4 { (p[5], p[6]) } else { (0.0, 0.0) };
            c < 0.0 || a * d + b < 0.0 || round(c * d + f) > round((a * d + b).powf(g) + e)
        };
    if bad {
        bail!("ICC parametric curve {p:?} is not one that rises");
    }
    Ok(())
}

fn parametric(v: f32, f: u16, p: &[f32]) -> f32 {
    let (g, a, b) = (p[0], p[1], p[2]);
    let v = v.clamp(0.0, 1.0);
    let power = || (a * v + b).powf(g);
    let y = match f {
        1 => {
            if v >= -b / a {
                power()
            } else {
                0.0
            }
        }
        2 => {
            if v >= -b / a {
                power() + p[3]
            } else {
                p[3]
            }
        }
        3 => {
            if v >= p[4] {
                power()
            } else {
                p[3] * v
            }
        }
        _ => {
            if v >= p[4] {
                power() + p[5]
            } else {
                p[3] * v + p[6]
            }
        }
    };
    y.clamp(0.0, 1.0)
}
