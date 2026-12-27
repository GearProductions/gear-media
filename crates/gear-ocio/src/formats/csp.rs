//! cineSpace `.csp` LUTs: a per-channel pre-LUT (shaper) given as input / output points, then a 1D
//! or 3D LUT (red fastest). As OpenColorIO, a pre-LUT that is not an identity is resampled through
//! cineSpace's cubic spline into a 65536-entry 1D LUT over each channel's input range, with a
//! Matrix mapping that range to [0, 1] before it.
//!
//! Ported from OpenColorIO 2.5 (`FileFormatCSP.cpp`, including the cineSpace interpolator),
//! BSD-3-Clause, Copyright Contributors to the OpenColorIO Project.

use super::cube::text::*;
use crate::ops::{BitDepth, Op};
use anyhow::{Result, anyhow, bail};

const PRELUT_SAMPLES: usize = 65536;

/// cineSpace's 1D interpolator: a cubic per interval, slopes from the neighbours (f32 throughout,
/// operations in the original order).
struct Spline {
    stims: Vec<f32>,
    /// 1/delta, a, b, c, d per interval.
    params: Vec<[f32; 5]>,
    min_value: f32,
    max_value: f32,
}

impl Spline {
    fn new(stims: &[f32], values: &[f32]) -> Spline {
        let n = stims.len();
        let mut params = Vec::with_capacity(n - 1);
        if n == 2 {
            params.push([1.0 / (stims[1] - stims[0]), values[0], values[1] - values[0], 0.0, 0.0]);
        } else {
            for i in 0..n - 1 {
                let (f0, f1) = (values[i], values[i + 1]);
                let inv = 1.0f32 / (stims[i + 1] - stims[i]);
                let p = if i == 0 {
                    let delta = stims[i + 1] - stims[i];
                    let delta2 = (stims[i + 2] - stims[i + 1]) / delta;
                    let f2 = values[i + 2];
                    let dfdx1 = (f2 - f0) / (1.0 + delta2);
                    [
                        inv,
                        1.0 * f0 + 0.0 * f1 + 0.0 * dfdx1,
                        -2.0 * f0 + 2.0 * f1 - 1.0 * dfdx1,
                        1.0 * f0 - 1.0 * f1 + 1.0 * dfdx1,
                        0.0,
                    ]
                } else if i == n - 2 {
                    let delta = stims[i + 1] - stims[i];
                    let delta1 = (stims[i] - stims[i - 1]) / delta;
                    let fn1 = values[i - 1];
                    let dfdx0 = (f1 - fn1) / (1.0 + delta1);
                    [
                        inv,
                        1.0 * f0 + 0.0 * f1 + 0.0 * dfdx0,
                        0.0 * f0 + 0.0 * f1 + 1.0 * dfdx0,
                        -f0 + 1.0 * f1 - 1.0 * dfdx0,
                        0.0,
                    ]
                } else {
                    let delta = stims[i + 1] - stims[i];
                    let fn1 = values[i - 1];
                    let delta1 = (stims[i] - stims[i - 1]) / delta;
                    let f2 = values[i + 2];
                    let delta2 = (stims[i + 2] - stims[i + 1]) / delta;
                    let dfdx0 = (f1 - fn1) / (1.0 + delta1);
                    let dfdx1 = (f2 - f0) / (1.0 + delta2);
                    [
                        inv,
                        1.0 * f0 + 0.0 * dfdx0 + 0.0 * f1 + 0.0 * dfdx1,
                        0.0 * f0 + 1.0 * dfdx0 + 0.0 * f1 + 0.0 * dfdx1,
                        -3.0 * f0 - 2.0 * dfdx0 + 3.0 * f1 - 1.0 * dfdx1,
                        2.0 * f0 + 1.0 * dfdx0 - 2.0 * f1 + 1.0 * dfdx1,
                    ]
                };
                params.push(p);
            }
        }
        Spline {
            stims: stims.to_vec(),
            params,
            min_value: values[0],
            max_value: values[n - 1],
        }
    }

    fn eval(&self, x: f32) -> f32 {
        let n = self.stims.len();
        if x.is_nan() {
            return x;
        }
        if x < self.stims[0] {
            return self.min_value;
        }
        if x > self.stims[n - 1] {
            return self.max_value;
        }
        // binary search as the original's recursion
        let (mut lo, mut hi) = (0, n - 1);
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if x < self.stims[mid] {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        let [inv, a, b, c, d] = self.params[lo];
        let z = (x - self.stims[lo]) * inv;
        a + z * (b + z * (c + d * z))
    }
}

/// `std::stoi`: leading spaces, a sign, digits; anything may follow.
fn stoi(s: &str) -> Option<i64> {
    let v = Scan::new(s).int()?;
    i32::try_from(v).ok().map(i64::from)
}

fn floats(line: &str) -> Option<Vec<f32>> {
    split_ws(line).map(parse_f32).collect()
}

pub fn read(text: &str) -> Result<Vec<Op>> {
    let mut lines = NextLines::new(text);
    let mut next = || lines.next().unwrap_or("");
    let upper_starts = |l: &str, p: &str| trim(l).to_ascii_uppercase().starts_with(p);
    let line = next();
    if line.is_empty() {
        bail!("empty file");
    }
    if !upper_starts(line, "CSPLUTV100") {
        bail!("not a csp LUT: expected 'CSPLUTV100', found '{line}'");
    }
    let csptype = next();
    if !upper_starts(csptype, "1D") && !upper_starts(csptype, "3D") {
        bail!("unsupported CSP LUT type '{csptype}': 1D or 3D required");
    }
    let mut line = next();
    let mut update = false;
    if upper_starts(line, "BEGIN METADATA") {
        // (OCIO loops forever on a file that ends inside the metadata)
        loop {
            line = next();
            if upper_starts(line, "END METADATA") {
                break;
            }
            if line.is_empty() {
                bail!("metadata block not closed");
            }
        }
        update = true;
    }

    let mut prelut_in: [Vec<f32>; 3] = Default::default();
    let mut prelut_out: [Vec<f32>; 3] = Default::default();
    let mut use_prelut = [false; 3];
    for c in 0..3 {
        if update {
            line = next();
        }
        let points = string_to_int(line, false)
            .filter(|&p| p >= 0)
            .ok_or_else(|| anyhow!("pre-LUT channel {c}: invalid size '{line}'"))?;
        if points >= 2 {
            let (i, o) = (next(), next());
            let (ip, op): (Vec<&str>, Vec<&str>) = (split_ws(trim(i)).collect(), split_ws(trim(o)).collect());
            if ip.len() != points as usize || op.len() != points as usize {
                bail!("pre-LUT channel {c}: expected {points} points, found {} and {}", ip.len(), op.len());
            }
            let (Some(iv), Some(ov)) = (floats(i), floats(o)) else {
                bail!("pre-LUT channel {c}: malformed numbers")
            };
            // an identity (outputs within 1e-6 relative of the inputs) is not used
            use_prelut[c] = !iv
                .iter()
                .zip(&ov)
                .all(|(&x1, &x2)| (if x1 > x2 { x1 - x2 } else { x2 - x1 }) <= 1e-6 * if x1 > 0.0 { x1 } else { -x1 });
            (prelut_in[c], prelut_out[c]) = (iv, ov);
        } else {
            (prelut_in[c], prelut_out[c]) = (vec![0.0, 1.0], vec![0.0, 1.0]);
        }
        update = true;
    }

    // OCIO compares the type line exactly ("1D " reads no LUT)
    let mut lut = None;
    if csptype == "1D" {
        let l = next();
        let points = stoi(l).ok_or_else(|| anyhow!("invalid 1D LUT size '{l}'"))?;
        if !(2..=1024 * 1024).contains(&points) {
            bail!("invalid 1D LUT size {points}");
        }
        let mut values = Vec::with_capacity(points as usize);
        for _ in 0..points {
            let l = next();
            let v = floats(l)
                .filter(|v| v.len() == 3)
                .ok_or_else(|| anyhow!("malformed 1D LUT line '{l}': three numbers required"))?;
            values.push([v[0], v[1], v[2]]);
        }
        lut = Some(lut1d(values, BitDepth::F32)?);
    } else if csptype == "3D" {
        let l = next();
        let sizes: Option<Vec<i32>> = split_ws(l).map(|t| string_to_int(t, true)).collect();
        let s = sizes.filter(|s| s.len() == 3).ok_or_else(|| anyhow!("malformed 3D LUT size '{l}'"))?;
        if s[0] != s[1] || s[0] != s[2] {
            bail!("3D LUT with nonuniform sizes ({l}) not supported");
        }
        if s[0] <= 0 {
            bail!("invalid 3D LUT size {}", s[0]);
        }
        if s[0] > 129 {
            bail!("3D LUT size {} above 129", s[0]);
        }
        let n = s[0] as usize;
        let mut values = Vec::with_capacity(n * n * n);
        for i in 0..n * n * n {
            let l = next();
            let v = floats(l)
                .filter(|v| v.len() == 3)
                .ok_or_else(|| anyhow!("malformed 3D LUT row {i}: '{l}'"))?;
            values.push([v[0], v[1], v[2]]);
        }
        lut = Some(lut3d_red_fastest(n as i64, values, BitDepth::F32)?);
    }

    let mut ops = Vec::new();
    if use_prelut.iter().any(|&u| u) {
        let mut values = vec![[0f32; 3]; PRELUT_SAMPLES];
        let mut min = [0f64; 3];
        let mut max = [0f64; 3];
        for c in 0..3 {
            let (from_min, from_max) = (prelut_in[c][0], *prelut_in[c].last().unwrap());
            let spline = Spline::new(&prelut_in[c], &prelut_out[c]);
            (min[c], max[c]) = (from_min as f64, from_max as f64);
            for (i, v) in values.iter_mut().enumerate() {
                let t = i as f32 / (PRELUT_SAMPLES - 1) as f32;
                v[c] = spline.eval((from_max - from_min) * t + from_min);
            }
        }
        ops.extend(min_max(min, max));
        ops.push(lut1d(values, BitDepth::F32)?);
    }
    ops.extend(lut);
    if ops.is_empty() {
        bail!("no LUT in the file");
    }
    Ok(ops)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_prelut_3d() {
        let mut t = String::from("CSPLUTV100\n3D\n\nBEGIN METADATA\nfoo\nEND METADATA\n2\n0 1\n0 1\n2\n0 1\n0 1\n2\n0 1\n0 1\n\n2 2 2\n");
        for b in 0..2 {
            for g in 0..2 {
                for r in 0..2 {
                    t += &format!("{r} {g} {b}\n");
                }
            }
        }
        let ops = read(&t).unwrap();
        assert_eq!(ops.len(), 1);
        let Op::Lut3d(l) = &ops[0] else { panic!() };
        assert_eq!((l.n, l.values[1], l.values[2]), (2, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]));
    }

    #[test]
    fn prelut_1d() {
        let t = "CSPLUTV100\n1D\n3\n0 0.5 2\n0 0.25 1\n0\n2\n0 1\n0 1\n2\n0 0 0\n1 1 1\n";
        let ops = read(t).unwrap();
        assert_eq!(ops.len(), 3);
        let Op::Matrix(m) = &ops[0] else { panic!() };
        assert_eq!((m.m[0], m.m[5]), (0.5, 1.0));
        let Op::Lut1d(p) = &ops[1] else { panic!() };
        assert_eq!(p.len(), PRELUT_SAMPLES);
        assert_eq!((p.values[0][0], p.values[65535][0]), (0.0, 1.0));
        assert_eq!(p.values[65535][1], 1.0);
        let Op::Lut1d(l) = &ops[2] else { panic!() };
        assert_eq!(l.len(), 2);
    }

    #[test]
    fn spline_through_points() {
        let s = Spline::new(&[0.0, 0.5, 2.0], &[0.0, 0.25, 1.0]);
        assert_eq!(s.eval(0.0), 0.0);
        assert!((s.eval(0.5) - 0.25).abs() < 1e-7);
        assert_eq!((s.eval(-1.0), s.eval(3.0)), (0.0, 1.0));
    }

    #[test]
    fn malformed() {
        assert!(read("CSPLUTV100\n2D\n").is_err());
        assert!(read("CSP\n1D\n").is_err());
        assert!(read("CSPLUTV100\n1D\n2\n0 1\n0 1\n2\n0 1\n0 1\n2\n0 1\n0 1\n2\n0 0 0\n").is_err());
    }
}
