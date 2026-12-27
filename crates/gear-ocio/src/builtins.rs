//! OCIO's built-in transforms (`BuiltinTransform {style: ...}`): ACES (ACEScc / ACEScct / ACEScg,
//! ADX, ACES 1.x and 2.0 output transforms, LMTs), camera log curves and gamuts, display
//! encodings. `data/builtins.ctfs` holds each as the op list OpenColorIO 2.5.1 builds for it
//! (exported with PyOpenColorIO), except for the 1D LUTs OCIO samples from functions: those are
//! named there and made here by the same functions (`GEN name`), bit for bit.
//!
//! The functions are ported from OpenColorIO 2.5 (`transforms/builtins`), BSD-3-Clause, Copyright
//! Contributors to the OpenColorIO Project.

use crate::ops::{Interp, Op};
use anyhow::{Result, anyhow};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

const DATA: &str = include_str!("../data/builtins.ctfs");

fn index() -> &'static HashMap<String, &'static str> {
    static I: OnceLock<HashMap<String, &'static str>> = OnceLock::new();
    I.get_or_init(|| {
        let mut m = HashMap::new();
        for block in DATA.split("@@ ").filter(|b| !b.trim().is_empty()) {
            let (name, ctf) = block.split_once('\n').unwrap_or((block, ""));
            m.insert(name.trim().to_ascii_lowercase(), ctf);
        }
        m
    })
}

/// Names of all built-in transforms.
pub fn names() -> Vec<String> {
    DATA.split("@@ ")
        .filter_map(|b| b.split_once('\n').map(|x| x.0.trim().to_string()))
        .filter(|n| !n.is_empty())
        .collect()
}

/// The ops of a built-in transform (forward), by style (case-insensitive).
pub fn ops(style: &str) -> Result<Arc<Vec<Op>>> {
    static CACHE: Mutex<Option<HashMap<String, Arc<Vec<Op>>>>> = Mutex::new(None);
    let key = style.trim().to_ascii_lowercase();
    if let Some(o) = CACHE.lock().unwrap().as_ref().and_then(|c| c.get(&key).cloned()) {
        return Ok(o);
    }
    let ctf = index().get(&key).ok_or_else(|| anyhow!("unknown built-in transform \"{style}\""))?;
    let ops = Arc::new(
        crate::formats::ctf::Reader {
            clf: false,
            interp: Interp::Linear,
            refer: &|_| Err(anyhow!("a built-in transform refers to no file")),
            generate: &generate,
        }
        .read(ctf)?,
    );
    CACHE.lock().unwrap().get_or_insert_with(HashMap::new).insert(key, ops.clone());
    Ok(ops)
}

/// A generated 1D LUT: `n` entries over [0, 1], or the 65536 half-float codes.
pub fn generate(name: &str, n: usize, half: bool) -> Option<Vec<f32>> {
    let f: fn(f64) -> f64 = match name {
        "pq_to_lin" => pq_to_lin,
        "lin_to_pq" => lin_to_pq,
        "hlg_to_lin" => hlg_to_lin,
        "lin_to_hlg" => lin_to_hlg,
        "apple_log" => apple_log,
        "clog2" => clog2,
        "clog3" => clog3,
        "acescc" => acescc,
        "adx" => adx,
        "roll_white_d60" => |x| roll_white(0.918, x),
        "roll_white_d65" => |x| roll_white(0.908, x),
        _ => return None,
    };
    Some(if half {
        (0..65536u32).map(|i| f(crate::lut::half_value(i as u16) as f64) as f32).collect()
    } else {
        (0..n).map(|i| f(i as f64 / (n as f64 - 1.0)) as f32).collect()
    })
}

const M1: f64 = 0.25 * 2610. / 4096.;
const M2: f64 = 128. * 2523. / 4096.;
const C2: f64 = 32. * 2413. / 4096.;
const C3: f64 = 32. * 2392. / 4096.;
const C1: f64 = C3 - C2 + 1.;

/// ST 2084 code value → nits / 100, mirrored about 0.
fn pq_to_lin(x: f64) -> f64 {
    let n = x.abs();
    let p = n.powf(1. / M2);
    let l = ((p - C1).max(0.) / (C2 - C3 * p)).powf(1. / M1) * 100.;
    l.copysign(x)
}

fn lin_to_pq(x: f64) -> f64 {
    let l = (x * 0.01).abs();
    let y = l.powf(M1);
    let r = (C1 + C2 * y) / (1. + C3 * y);
    r.max(0.).powf(M2).copysign(x)
}

const HLG_A: f64 = 0.17883277;
const HLG_EMAX: f64 = 3.;
const HLG_B: f64 = (1. - 4. * HLG_A) * HLG_EMAX / 12.;

fn hlg_c() -> f64 {
    let c0 = 0.5 - HLG_A * (4. * HLG_A).ln();
    (12. / HLG_EMAX).ln() * HLG_A + c0
}

fn hlg_to_lin(x: f64) -> f64 {
    let e = x.abs();
    let o = if e < 0.5 {
        e * e / (3. / HLG_EMAX)
    } else {
        HLG_B + ((e - hlg_c()) / HLG_A).exp()
    };
    o.copysign(x)
}

fn lin_to_hlg(x: f64) -> f64 {
    let e = x.abs();
    let o = if e < HLG_EMAX / 12. {
        (e * (3. / HLG_EMAX)).sqrt()
    } else {
        HLG_A * (e - HLG_B).ln() + hlg_c()
    };
    o.copysign(x)
}

fn apple_log(x: f64) -> f64 {
    let (r0, rt, c, beta, gamma, delta) = (-0.05641088, 0.01, 47.28711236, 0.00964052, 0.08550479, 0.69336945);
    let pt = c * (rt - r0) * (rt - r0);
    if x >= pt {
        2f64.powf((x - delta) / gamma) - beta
    } else if x >= 0.0 {
        (x / c).sqrt() + r0
    } else {
        r0
    }
}

fn clog2(x: f64) -> f64 {
    let o = if x < 0.092864125 {
        -(10f64.powf((0.092864125 - x) / 0.24136077) - 1.) / 87.099375
    } else {
        (10f64.powf((x - 0.092864125) / 0.24136077) - 1.) / 87.099375
    };
    o * 0.9
}

fn clog3(x: f64) -> f64 {
    let o = if x < 0.097465473 {
        -(10f64.powf((0.12783901 - x) / 0.36726845) - 1.) / 14.98325
    } else if x <= 0.15277891 {
        (x - 0.12512219) / 1.9754798
    } else {
        (10f64.powf((x - 0.12240537) / 0.36726845) - 1.) / 14.98325
    };
    o * 0.9
}

fn acescc(input: f64) -> f64 {
    let x = input * (1.50 + 0.36) - 0.36;
    if x < (9.72 - 15.0) / 17.52 {
        (2f64.powf(x * 17.52 - 9.72) - 2f64.powf(-16.)) * 2.0
    } else {
        2f64.powf(x * 17.52 - 9.72)
    }
}

/// ADX: channel independent density → relative log exposure (the CTL's table).
const ADX: [f64; 22] = [
    -0.19,
    -6.0,
    0.01,
    -2.721718645,
    0.028,
    -2.521718645,
    0.054,
    -2.321718645,
    0.095,
    -2.121718645,
    0.145,
    -1.921718645,
    0.22,
    -1.721718645,
    0.3,
    -1.521718645,
    0.4,
    -1.321718645,
    0.5,
    -1.121718645,
    0.6,
    -0.926545676714876,
];

fn adx(x: f64) -> f64 {
    let n = ADX.len() / 2;
    if x < ADX[0] {
        let s = (ADX[3] - ADX[1]) / (ADX[2] - ADX[0]);
        return (ADX[1] - s * (ADX[0] - x)).max(-10.);
    }
    if x <= ADX[2 * (n - 1)] {
        if x >= ADX[2 * (n - 1)] {
            return ADX[2 * (n - 1) + 1];
        }
        for i in 1..n {
            if x < ADX[2 * i] {
                let t = (x - ADX[2 * i - 2]) / (ADX[2 * i] - ADX[2 * i - 2]);
                return ADX[2 * i - 1] * (1.0 - t) + ADX[2 * i + 1] * t;
            }
        }
    }
    let r = (7120. - 1520.) / 8000. * (100. / 55.) - 0.18f64.log10();
    ((100. / 55.) * x - r).min(4.8162678)
}

/// ACES 1.0 cinema D60 / D65 simulation: roll-off of the white.
fn roll_white(new_wht: f64, x: f64) -> f64 {
    let width = 0.5;
    let x0 = -1.0;
    let x1 = x0 + width;
    let y0 = -new_wht;
    let y1 = x1;
    let m1 = x1 - x0;
    let a = y0 - y1 + m1;
    let b = 2. * (y1 - y0) - m1;
    let c = y0;
    let t = (-x - x0) / (x1 - x0);
    if t < 0.0 {
        -(t * b + c)
    } else if t > 1.0 {
        x
    } else {
        -((t * a + b) * t + c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_builtins_read() {
        let n = names();
        assert!(n.len() > 90);
        for s in &n {
            // fixed functions may still be missing their GPU packing; the lists must read
            ops(s).unwrap_or_else(|e| panic!("{s}: {e:#}"));
        }
    }
}
