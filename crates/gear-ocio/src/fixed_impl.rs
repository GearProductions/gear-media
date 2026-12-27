//! The fixed functions' parameter blocks and the f32 mirror of `shaders/fixed.wgsl`.
//!
//! Ported from OpenColorIO 2.6 (`ops/fixedfunction`, `FixedFunctionOpCPU.cpp`, `ACES2/Transform.cpp`),
//! BSD-3-Clause, Copyright Contributors to the OpenColorIO Project.

use anyhow::{Result, bail};
use gear_aces::aces2::{
    AP0_XY as AP0, AP1_XY as AP1, ChromaCompressParams, GamutCompressParams, JMhParams, SharedCompressionParams, ToneScaleParams,
    init_chroma_compress_params, init_gamut_compress_params, init_shared_compression_params, init_tonescale_params,
};

use crate::fixed::{Fixed, FixedStyle, FixedStyle::*};

/// Checks the parameters as OCIO's `FixedFunctionOpData::validate` does.
pub fn validate(style: FixedStyle, params: &[f64]) -> Result<()> {
    let want = match style {
        AcesGamutComp13Fwd | AcesGamutComp13Inv => 7,
        AcesOutputTransform20Fwd | AcesOutputTransform20Inv | AcesGamutCompress20Fwd | AcesGamutCompress20Inv => 9,
        AcesRgbToJmh20 | AcesJmhToRgb20 | AcesRgbToHmj20 | AcesHmjToRgb20 => 8,
        AcesTonescaleCompress20Fwd | AcesTonescaleCompress20Inv | Rec2100SurroundFwd | Rec2100SurroundInv => 1,
        LinToDoubleLog | DoubleLogToLin => 13,
        LinToGammaLog | GammaLogToLin => 10,
        _ => 0,
    };
    if params.len() != want {
        bail!("fixed function {style:?} takes {want} parameters, {} given", params.len());
    }
    let within = |name: &str, v: f64, lo: f64, hi: f64| -> Result<()> {
        if !(lo..=hi).contains(&v) {
            bail!("fixed function {style:?}: {name} {v} is outside [{lo}, {hi}]");
        }
        Ok(())
    };
    match style {
        AcesGamutComp13Fwd | AcesGamutComp13Inv => {
            for k in 0..3 {
                within("limit", params[k], 1.001, 65504.0)?;
                within("threshold", params[3 + k], 0.0, 0.9995)?;
            }
            within("power", params[6], 1.0, 65504.0)?;
        }
        AcesOutputTransform20Fwd
        | AcesOutputTransform20Inv
        | AcesGamutCompress20Fwd
        | AcesGamutCompress20Inv
        | AcesTonescaleCompress20Fwd
        | AcesTonescaleCompress20Inv => {
            within("peak luminance", params[0], 1.0, 10000.0)?;
            if params[0].fract() != 0.0 {
                bail!("fixed function {style:?}: peak luminance {} is not a whole number", params[0]);
            }
        }
        Rec2100SurroundFwd | Rec2100SurroundInv => within("gamma", params[0], 0.01, 100.0)?,
        LinToDoubleLog | DoubleLogToLin => {
            if params[0] <= 0.0 {
                bail!("fixed function {style:?}: log base {} is not above zero", params[0]);
            }
            if params[1] > params[2] {
                bail!("fixed function {style:?}: first break {} is above the second {}", params[1], params[2]);
            }
        }
        LinToGammaLog | GammaLogToLin => {
            if params[5] <= 0.0 {
                bail!("fixed function {style:?}: log base {} is not above zero", params[5]);
            }
            if params[0] >= params[1] {
                bail!(
                    "fixed function {style:?}: mirror point {} is not below the break {}",
                    params[0],
                    params[1]
                );
            }
            if params[2] == 0.0 {
                bail!("fixed function {style:?}: gamma power is zero");
            }
        }
        _ => {}
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------------
// Style ids in the GPU program (`ocio_fixed`'s switch in shaders/fixed.wgsl).

const REDMOD_FWD: u32 = 0;
const REDMOD_INV: u32 = 1;
const GLOW_FWD: u32 = 2;
const GLOW_INV: u32 = 3;
const SURROUND: u32 = 4;
const GAMUT13_FWD: u32 = 5;
const GAMUT13_INV: u32 = 6;
const RGB_TO_HSV: u32 = 7;
const HSV_TO_RGB: u32 = 8;
const XYZ_TO_XYY: u32 = 9;
const XYY_TO_XYZ: u32 = 10;
const XYZ_TO_UVY: u32 = 11;
const UVY_TO_XYZ: u32 = 12;
const XYZ_TO_LUV: u32 = 13;
const LUV_TO_XYZ: u32 = 14;
const LIN_TO_PQ: u32 = 15;
const PQ_TO_LIN: u32 = 16;
const LIN_TO_GLOG: u32 = 17;
const GLOG_TO_LIN: u32 = 18;
const LIN_TO_DLOG: u32 = 19;
const DLOG_TO_LIN: u32 = 20;
const RGB_TO_HSY: u32 = 21;
const HSY_TO_RGB: u32 = 22;
const A2_OUT_FWD: u32 = 23;
const A2_OUT_INV: u32 = 24;
const A2_RGB_TO_JMH: u32 = 25;
const A2_JMH_TO_RGB: u32 = 26;
const A2_TS_FWD: u32 = 27;
const A2_TS_INV: u32 = 28;
const A2_GC_FWD: u32 = 29;
const A2_GC_INV: u32 = 30;
const A2_RGB_TO_HMJ: u32 = 31;
const A2_HMJ_TO_RGB: u32 = 32;

// ACES 2.0 block: four 3x3 matrices (row-major), scalars, then for the styles that compress
// chroma or the gamut, the hue table (hue, cusp J, cusp M, 1 / upper hull gamma per entry) and
// reach M per degree. The same offsets are in fixed.wgsl.
const A2_IN_CAM: usize = 0; // RGB -> adapted CAM16 cone response, on the side the pixel comes from
const A2_IN_AAB: usize = 9; // compressed cone response -> Aab
const A2_OUT_CONE: usize = 18; // Aab -> compressed cone response, on the side the pixel goes to
const A2_OUT_RGB: usize = 27; // cone response -> RGB
const A2_CZ: usize = 36;
const A2_INV_CZ: usize = 37;
const A2_A_W_J: usize = 38;
const A2_INV_A_W_J: usize = 39;
const A2_F_L_N: usize = 40;
const A2_M2: usize = 41;
const A2_S2: usize = 42;
const A2_G: usize = 43;
const A2_T1: usize = 44;
const A2_INV_LIMIT: usize = 45;
const A2_N_R: usize = 46;
const A2_SAT: usize = 47;
const A2_SAT_THR: usize = 48;
const A2_COMPR: usize = 49;
const A2_CC_SCALE: usize = 50;
const A2_LJM: usize = 51;
const A2_MGI: usize = 52;
const A2_MID_J: usize = 53;
const A2_FOCUS_DIST: usize = 54;
const A2_LOWER_GI: usize = 55;
const A2_RANGE0: usize = 56;
const A2_RANGE1: usize = 57;
const A2_TAB: usize = 60;
const A2_TABLE: usize = 363;
const A2_REACH: usize = A2_TAB + A2_TABLE * 4;
const A2_LEN: usize = A2_REACH + A2_TABLE;

// Chromaticities r, g, b, w as OCIO holds them (doubles).
type Prims = gear_aces::aces2::Chroma64;

// primaries from the parameters: OCIO reads them as floats
fn prims_at(p: &[f64], k: usize) -> Prims {
    let f = |i: usize| p[k + i] as f32 as f64;
    [[f(0), f(1)], [f(2), f(3)], [f(4), f(5)], [f(6), f(7)]]
}

/// OCIO's `init_JMhParams` (the RGB to XYZ matrices made in doubles and rounded once; their products
/// and all after them in f32, in its order): shared with the
/// built-in ACES 2.0 view.
fn jmh_params(prims: &Prims) -> JMhParams {
    gear_aces::aces2::init_jmh_params_xy(prims)
}

/// Everything OCIO's ACES 2.0 renderers set up for a peak luminance and limiting primaries.
struct A2 {
    p_in: JMhParams,
    p_out: JMhParams,
    ts: ToneScaleParams,
    chroma: ChromaCompressParams,
    shared: SharedCompressionParams,
    gamut: GamutCompressParams,
}

fn a2_params(peak: f32, limit: &Prims) -> A2 {
    let p_in = jmh_params(&AP0);
    let p_out = jmh_params(limit);
    let reach = jmh_params(&AP1);
    let ts = init_tonescale_params(peak);
    let shared = init_shared_compression_params(peak, &p_in, &reach);
    let chroma = init_chroma_compress_params(peak, &ts);
    let gamut = init_gamut_compress_params(peak, &p_in, &p_out, &ts, &shared, &reach);
    A2 {
        p_in,
        p_out,
        ts,
        chroma,
        shared,
        gamut,
    }
}

/// The ACES 2.0 block: `from` gives the RGB -> Aab matrices, `to` the Aab -> RGB ones.
fn a2_block(from: &JMhParams, to: &JMhParams, t: Option<&A2>) -> Vec<f32> {
    let mut v = vec![0.0f32; if t.is_some() { A2_LEN } else { A2_RANGE1 + 1 }];
    v[A2_IN_CAM..A2_IN_CAM + 9].copy_from_slice(&from.rgb_to_cam16_c.0);
    v[A2_IN_AAB..A2_IN_AAB + 9].copy_from_slice(&from.cone_response_to_aab.0);
    v[A2_OUT_CONE..A2_OUT_CONE + 9].copy_from_slice(&to.aab_to_cone_response.0);
    v[A2_OUT_RGB..A2_OUT_RGB + 9].copy_from_slice(&to.cam16_c_to_rgb.0);
    v[A2_CZ] = from.cz;
    v[A2_INV_CZ] = from.inv_cz;
    v[A2_A_W_J] = from.a_w_j;
    v[A2_INV_A_W_J] = from.inv_a_w_j;
    v[A2_F_L_N] = from.f_l_n;
    if let Some(t) = t {
        let (ts, c, s, g) = (&t.ts, &t.chroma, &t.shared, &t.gamut);
        v[A2_M2] = ts.m_2;
        v[A2_S2] = ts.s_2;
        v[A2_G] = ts.g;
        v[A2_T1] = ts.t_1;
        v[A2_INV_LIMIT] = ts.inverse_limit;
        v[A2_N_R] = ts.n_r;
        v[A2_SAT] = c.sat;
        v[A2_SAT_THR] = c.sat_thr;
        v[A2_COMPR] = c.compr;
        v[A2_CC_SCALE] = c.chroma_compress_scale;
        v[A2_LJM] = s.limit_j_max;
        v[A2_MGI] = s.model_gamma_inv;
        v[A2_MID_J] = g.mid_j;
        v[A2_FOCUS_DIST] = g.focus_dist;
        v[A2_LOWER_GI] = g.lower_hull_gamma_inv;
        v[A2_RANGE0] = g.hue_linearity_search_range[0] as f32;
        v[A2_RANGE1] = g.hue_linearity_search_range[1] as f32;
        for i in 0..A2_TABLE {
            let e = g.gamut_cusp_table[i];
            v[A2_TAB + i * 4..A2_TAB + i * 4 + 4].copy_from_slice(&[g.hue_table[i], e[0], e[1], e[2]]);
            v[A2_REACH + i] = s.reach_m_table[i];
        }
    }
    v
}

/// The style's id in the GPU program and its parameter block.
pub fn pack(f: &Fixed) -> Result<(u32, Vec<f32>)> {
    let p = &f.params;
    validate(f.style, p)?;
    let pf = |i: usize| p[i] as f32;
    Ok(match f.style {
        // 1 - scale, pivot, 4 / hue width (radians), whether the hue is restored (0.3 only)
        AcesRedMod03Fwd => (REDMOD_FWD, vec![1.0f32 - 0.85, 0.03, 1.9098593171027443, 1.0]),
        AcesRedMod03Inv => (REDMOD_INV, vec![1.0f32 - 0.85, 0.03, 1.9098593171027443, 1.0]),
        AcesRedMod10Fwd => (REDMOD_FWD, vec![1.0f32 - 0.82, 0.03, 1.6976527263135504, 0.0]),
        AcesRedMod10Inv => (REDMOD_INV, vec![1.0f32 - 0.82, 0.03, 1.6976527263135504, 0.0]),
        // glow gain, glow mid
        AcesGlow03Fwd => (GLOW_FWD, vec![0.075, 0.1]),
        AcesGlow03Inv => (GLOW_INV, vec![0.075, 0.1]),
        AcesGlow10Fwd => (GLOW_FWD, vec![0.05, 0.08]),
        AcesGlow10Inv => (GLOW_INV, vec![0.05, 0.08]),
        // luminance weights, minimum luminance, gamma - 1, whether luminance is mirrored
        AcesDarkToDim10Fwd => (
            SURROUND,
            vec![
                0.27222871678091454,
                0.67408176581114831,
                0.053689517407937051,
                1e-10,
                0.9811f32 - 1.0,
                0.0,
            ],
        ),
        AcesDarkToDim10Inv => (
            SURROUND,
            vec![
                0.27222871678091454,
                0.67408176581114831,
                0.053689517407937051,
                1e-10,
                1.0192640913260627f32 - 1.0,
                0.0,
            ],
        ),
        Rec2100SurroundFwd | Rec2100SurroundInv => {
            let fwd = f.style == Rec2100SurroundFwd;
            let gamma = pf(0);
            let min_lum = if fwd { 1e-4f32 } else { 1e-4f32.powf(gamma) };
            let gamma = if fwd { gamma } else { 1.0 / gamma };
            (SURROUND, vec![0.2627, 0.6780, 0.0593, min_lum, gamma - 1.0, 1.0])
        }
        // thresholds, scales (cyan, magenta, yellow), power, 1 / power
        AcesGamutComp13Fwd | AcesGamutComp13Inv => {
            let power = pf(6);
            let scale = |lim: f32, thr: f32| (lim - thr) / (((1.0 - thr) / (lim - thr)).powf(-power) - 1.0).powf(1.0 / power);
            let id = if f.style == AcesGamutComp13Fwd { GAMUT13_FWD } else { GAMUT13_INV };
            (
                id,
                vec![
                    pf(3),
                    pf(4),
                    pf(5),
                    scale(pf(0), pf(3)),
                    scale(pf(1), pf(4)),
                    scale(pf(2), pf(5)),
                    power,
                    1.0 / power,
                ],
            )
        }
        RgbToHsv => (RGB_TO_HSV, vec![]),
        HsvToRgb => (HSV_TO_RGB, vec![]),
        XyzToXyy => (XYZ_TO_XYY, vec![]),
        XyyToXyz => (XYY_TO_XYZ, vec![]),
        XyzToUvy => (XYZ_TO_UVY, vec![]),
        UvyToXyz => (UVY_TO_XYZ, vec![]),
        XyzToLuv => (XYZ_TO_LUV, vec![]),
        LuvToXyz => (LUV_TO_XYZ, vec![]),
        LinToPq => (LIN_TO_PQ, vec![]),
        PqToLin => (PQ_TO_LIN, vec![]),
        // mirror, break, power, slope, offset, log slope (natural log), log offset, linear slope,
        // linear offset, then the break and mirror on the encoded side
        LinToGammaLog | GammaLogToLin => {
            let (mirror, brk, power, slope, off) = (pf(0), pf(1), pf(2), pf(3), pf(4));
            let log_slope = (p[6] / p[5].ln()) as f32;
            let prime_break = slope * (brk + off).powf(power);
            let prime_mirror = slope * (mirror + off).powf(power);
            let id = if f.style == LinToGammaLog { LIN_TO_GLOG } else { GLOG_TO_LIN };
            (
                id,
                vec![mirror, brk, power, slope, off, log_slope, pf(7), pf(8), pf(9), prime_break, prime_mirror],
            )
        }
        // breaks, two log segments (log slope for the natural log, log offset, linear slope,
        // linear offset), the linear segment (slope, offset), the breaks on the log side
        LinToDoubleLog | DoubleLogToLin => {
            let ln_base = pf(0).ln();
            let (ls1, lo1, ms1, mo1) = (pf(3) / ln_base, pf(4), pf(5), pf(6));
            let (ls2, lo2, ms2, mo2) = (pf(7) / ln_base, pf(8), pf(9), pf(10));
            let (brk1, brk2) = (pf(1), pf(2));
            let brk1_log = ls1 * (ms1 * brk1 + mo1).ln() + lo1;
            let brk2_log = ls2 * (ms2 * brk2 + mo2).ln() + lo2;
            let id = if f.style == LinToDoubleLog { LIN_TO_DLOG } else { DLOG_TO_LIN };
            (
                id,
                vec![brk1, brk2, ls1, lo1, ms1, mo1, ls2, lo2, ms2, mo2, pf(11), pf(12), brk1_log, brk2_log],
            )
        }
        // 0 lin, 1 log, 2 video
        RgbToHsyLin => (RGB_TO_HSY, vec![0.0]),
        RgbToHsyLog => (RGB_TO_HSY, vec![1.0]),
        RgbToHsyVid => (RGB_TO_HSY, vec![2.0]),
        HsyLinToRgb => (HSY_TO_RGB, vec![0.0]),
        HsyLogToRgb => (HSY_TO_RGB, vec![1.0]),
        HsyVidToRgb => (HSY_TO_RGB, vec![2.0]),
        AcesOutputTransform20Fwd | AcesOutputTransform20Inv | AcesGamutCompress20Fwd | AcesGamutCompress20Inv => {
            let t = a2_params(pf(0), &prims_at(p, 1));
            match f.style {
                AcesOutputTransform20Fwd => (A2_OUT_FWD, a2_block(&t.p_in, &t.p_out, Some(&t))),
                AcesOutputTransform20Inv => (A2_OUT_INV, a2_block(&t.p_out, &t.p_in, Some(&t))),
                AcesGamutCompress20Fwd => (A2_GC_FWD, a2_block(&t.p_in, &t.p_in, Some(&t))),
                _ => (A2_GC_INV, a2_block(&t.p_in, &t.p_in, Some(&t))),
            }
        }
        AcesTonescaleCompress20Fwd | AcesTonescaleCompress20Inv => {
            // the limiting primaries play no part in the tone scale or the chroma compression
            let t = a2_params(pf(0), &prims_at(&[0.64, 0.33, 0.30, 0.60, 0.15, 0.06, 0.3127, 0.3290], 0));
            let id = if f.style == AcesTonescaleCompress20Fwd { A2_TS_FWD } else { A2_TS_INV };
            (id, a2_block(&t.p_in, &t.p_in, Some(&t)))
        }
        AcesRgbToJmh20 | AcesJmhToRgb20 | AcesRgbToHmj20 | AcesHmjToRgb20 => {
            let jp = jmh_params(&prims_at(p, 0));
            let id = match f.style {
                AcesRgbToJmh20 => A2_RGB_TO_JMH,
                AcesJmhToRgb20 => A2_JMH_TO_RGB,
                AcesRgbToHmj20 => A2_RGB_TO_HMJ,
                _ => A2_HMJ_TO_RGB,
            };
            (id, a2_block(&jp, &jp, None))
        }
    })
}

// ------------------------------------------------------------------------------------------------
// f32 mirror of shaders/fixed.wgsl, statement for statement.

/// The block as the shader sees it.
struct B<'a>(&'a [f32]);

impl B<'_> {
    fn f(&self, k: usize) -> f32 {
        self.0[k]
    }
    // the 3x3 matrix at k times v (the shader's `ff_mul`)
    fn m(&self, k: usize, v: [f32; 3]) -> [f32; 3] {
        let a = &self.0[k..k + 9];
        [
            a[0] * v[0] + a[1] * v[1] + a[2] * v[2],
            a[3] * v[0] + a[4] * v[1] + a[5] * v[2],
            a[6] * v[0] + a[7] * v[1] + a[8] * v[2],
        ]
    }
}

/// `std::max(a, b)`: a NaN in `a` stays, one in `b` is dropped.
pub fn max(a: f32, b: f32) -> f32 {
    if a < b { b } else { a }
}

/// `std::min(a, b)`, as [`max`].
pub fn min(a: f32, b: f32) -> f32 {
    if b < a { b } else { a }
}

fn clamp01(v: f32) -> f32 {
    v.clamp(0.0, 1.0)
}

// ---- ACES 1.x

fn sat_weight(r: f32, g: f32, b: f32, noise: f32) -> f32 {
    let mn = min(r, min(g, b));
    let mx = max(r, max(g, b));
    (max(1e-10, mx) - max(1e-10, mn)) / max(noise, mx)
}

// quadratic B-spline basis for knot interval j
fn hue_coefs(j: i32) -> [f32; 4] {
    match j {
        0 => [0.25, 0.0, 0.0, 0.0],
        1 => [-0.75, 0.75, 0.75, 0.25],
        2 => [0.75, -1.5, 0.0, 1.0],
        _ => [-0.25, 0.75, -0.75, 0.25],
    }
}

fn hue_weight(r: f32, g: f32, b: f32, inv_width: f32) -> f32 {
    let a = 2.0 * r - (g + b);
    let bb = 1.7320508075688772 * (g - b);
    let hue = bb.atan2(a);
    let knot = hue * inv_width + 2.0;
    let j = knot as i32;
    let mut f_h = 0.0;
    if (0..4).contains(&j) {
        let t = knot - j as f32;
        let c = hue_coefs(j);
        f_h = c[3] + t * (c[2] + t * (c[1] + t * c[0]));
    }
    f_h
}

fn redmod(b: &B, p: usize, v: [f32; 3], inv: bool) -> [f32; 3] {
    let (oms, pivot, inv_width, restore) = (b.f(p), b.f(p + 1), b.f(p + 2), b.f(p + 3));
    let [mut red, mut grn, mut blu] = v;
    let f_h = hue_weight(red, grn, blu, inv_width);
    if f_h > 0.0 {
        let new_red = if inv {
            let min_chan = if grn < blu { grn } else { blu };
            let a = f_h * oms - 1.0;
            let bq = red - f_h * (pivot + min_chan) * oms;
            let c = f_h * pivot * min_chan * oms;
            (-bq - (bq * bq - 4.0 * a * c).sqrt()) / (2.0 * a)
        } else {
            let f_s = sat_weight(red, grn, blu, 0.01);
            red + f_h * f_s * (pivot - red) * oms
        };
        if restore != 0.0 {
            if grn >= blu {
                let hue_fac = (grn - blu) / (red - blu).max(1e-10);
                grn = hue_fac * (new_red - blu) + blu;
            } else {
                let hue_fac = (blu - grn) / (red - grn).max(1e-10);
                blu = hue_fac * (new_red - grn) + grn;
            }
        }
        red = new_red;
    }
    [red, grn, blu]
}

fn glow(b: &B, p: usize, v: [f32; 3], inv: bool) -> [f32; 3] {
    let [red, grn, blu] = v;
    let chroma = (blu * (blu - grn) + grn * (grn - red) + red * (red - blu)).sqrt();
    let yc = (blu + grn + red + 1.75 * chroma) / 3.0;
    let sat = sat_weight(red, grn, blu, 0.01);
    let x = (sat - 0.4) * 5.0;
    let sign = if x >= 0.0 { 1.0 } else { -1.0 };
    let t = (1.0 - 0.5 * sign * x).max(0.0);
    let s = (1.0 + sign * (1.0 - t * t)) * 0.5;
    let gain = b.f(p) * s;
    let mid = b.f(p + 1);
    let out_gain = if yc >= mid * 2.0 {
        0.0
    } else if inv {
        if yc <= (1.0 + gain) * mid * 2.0 / 3.0 {
            -gain / (1.0 + gain)
        } else {
            gain * (mid / yc - 0.5) / (gain * 0.5 - 1.0)
        }
    } else if yc <= mid * 2.0 / 3.0 {
        gain
    } else {
        gain * (mid / yc - 0.5)
    };
    let k = 1.0 + out_gain;
    [red * k, grn * k, blu * k]
}

fn surround(b: &B, p: usize, v: [f32; 3]) -> [f32; 3] {
    let mut y = b.f(p) * v[0] + b.f(p + 1) * v[1] + b.f(p + 2) * v[2];
    if b.f(p + 5) != 0.0 {
        y = y.abs();
    }
    y = y.max(b.f(p + 3));
    let k = y.powf(b.f(p + 4));
    [v[0] * k, v[1] * k, v[2] * k]
}

fn gamut13_ch(val: f32, ach: f32, thr: f32, scale: f32, power: f32, inv_power: f32, inv: bool) -> f32 {
    if ach == 0.0 {
        return 0.0;
    }
    let dist = (ach - val) / ach.abs();
    if dist < thr {
        return val;
    }
    let nd = (dist - thr) / scale;
    let q = nd.powf(power);
    let mut cd = thr + scale * nd / (1.0 + q).powf(inv_power);
    if inv {
        cd = dist;
        if dist < thr + scale {
            cd = thr + scale * (-(q / (q - 1.0))).powf(inv_power);
        }
    }
    ach - cd * ach.abs()
}

fn gamut13(b: &B, p: usize, v: [f32; 3], inv: bool) -> [f32; 3] {
    let ach = max(v[0], max(v[1], v[2]));
    let (power, inv_power) = (b.f(p + 6), b.f(p + 7));
    [
        gamut13_ch(v[0], ach, b.f(p), b.f(p + 3), power, inv_power, inv),
        gamut13_ch(v[1], ach, b.f(p + 1), b.f(p + 4), power, inv_power, inv),
        gamut13_ch(v[2], ach, b.f(p + 2), b.f(p + 5), power, inv_power, inv),
    ]
}

// ---- HSV, HSY, CIE

fn rgb_to_hsv(v: [f32; 3]) -> [f32; 3] {
    let [red, grn, blu] = v;
    let mn = min(min(red, grn), blu);
    let mx = max(max(red, grn), blu);
    let mut val = mx;
    let mut sat = 0.0;
    let mut hue = 0.0;
    if mn != mx {
        let delta = mx - mn;
        if mx != 0.0 {
            sat = delta / mx;
        }
        if red == mx {
            hue = (grn - blu) / delta;
        } else if grn == mx {
            hue = 2.0 + (blu - red) / delta;
        } else {
            hue = 4.0 + (red - grn) / delta;
        }
        if hue < 0.0 {
            hue += 6.0;
        }
        hue *= 0.16666666666666666;
    }
    if mn < 0.0 {
        val += mn;
    }
    if -mn > mx {
        sat = (mx - mn) / -mn;
    }
    [hue, sat, val]
}

fn hsv_to_rgb(v: [f32; 3]) -> [f32; 3] {
    let hue = (v[0] - v[0].floor()) * 6.0;
    // (NaN becomes 0)
    let clamp = |v: f32, hi: f32| min(max(0.0, v), hi);
    let sat = clamp(v[1], 1.999);
    let val = v[2];
    let red = clamp((hue - 3.0).abs() - 1.0, 1.0);
    let grn = clamp(2.0 - (hue - 2.0).abs(), 1.0);
    let blu = clamp(2.0 - (hue - 4.0).abs(), 1.0);
    let mut mx = val;
    let mut mn = val * (1.0 - sat);
    if sat > 1.0 {
        mn = val * (1.0 - sat) / (2.0 - sat);
        mx = val - mn;
    }
    if val < 0.0 {
        mn = val / (2.0 - sat);
        mx = val - mn;
    }
    let delta = mx - mn;
    [red * delta + mn, grn * delta + mn, blu * delta + mn]
}

#[inline(always)]
pub fn rgb_to_hsy(v: [f32; 3], mode: f32) -> [f32; 3] {
    let [red, grn, blu] = v;
    let mn = min(min(red, grn), blu);
    let mx = max(max(red, grn), blu);
    let luma = 0.2126 * red + 0.7152 * grn + 0.0722 * blu;
    let dist = (red - luma).abs() + (grn - luma).abs() + (blu - luma).abs();
    let mut sat = dist * 1.25;
    if mode == 0.0 {
        let sum = red + grn + blu;
        let sat_hi = dist / max(0.07 * dist + 1e-6, 0.15 + sum);
        let sat_lo = dist * 5.0;
        let alpha = clamp01((luma - 0.001) / (0.01 - 0.001));
        sat = sat_lo + alpha * (sat_hi - sat_lo);
        sat *= 1.4;
    } else if mode == 1.0 {
        sat = dist * 4.0;
    }
    let mut hue = 0.0;
    if mn != mx {
        let delta = mx - mn;
        if red == mx {
            hue = 1.0 + (grn - blu) / delta;
        } else if grn == mx {
            hue = 3.0 + (blu - red) / delta;
        } else {
            hue = 5.0 + (red - grn) / delta;
        }
        hue *= 0.16666666666666666;
    }
    [hue, sat, luma]
}

#[inline(always)]
pub fn hsy_to_rgb(v: [f32; 3], mode: f32) -> [f32; 3] {
    let mut hue = v[0] - 1.0 / 6.0;
    let mut sat = v[1];
    let luma = v[2];
    if luma < 0.0 {
        hue += 0.5;
    }
    hue = (hue - hue.floor()) * 6.0;
    let mut red = clamp01((hue - 3.0).abs() - 1.0);
    let mut grn = clamp01(2.0 - (hue - 2.0).abs());
    let mut blu = clamp01(2.0 - (hue - 4.0).abs());
    let curr_y = 0.2126 * red + 0.7152 * grn + 0.0722 * blu;
    red *= luma / curr_y;
    grn *= luma / curr_y;
    blu *= luma / curr_y;
    let dist = (red - luma).abs() + (grn - luma).abs() + (blu - luma).abs();
    let mut gain_s = sat / (dist * 1.25).max(1e-10);
    if mode == 0.0 {
        let sum = red + grn + blu;
        let k = 0.15;
        sat /= 1.4;
        let tmp = (-sat * sum + sat * 3.0 * luma + dist).max(1e-6);
        let s1 = min(sat * (k + 3.0 * luma) / tmp, 50.0);
        let s0 = sat / (dist * 5.0).max(1e-10);
        let alpha = clamp01((luma - 0.001) / (0.01 - 0.001));
        if alpha == 1.0 {
            gain_s = s1;
        } else if alpha == 0.0 {
            gain_s = s0;
        } else {
            let a = dist * 5.0 * (1.0 - alpha) * (sum - 3.0 * luma);
            let bq = dist * 5.0 * (1.0 - alpha) * (k + 3.0 * luma) + dist * alpha - sat * (sum - 3.0 * luma);
            let c = -sat * (k + 3.0 * luma);
            let discrim = (bq * bq - 4.0 * a * c).sqrt();
            let denom = -discrim - bq;
            gain_s = (2.0 * c) / denom;
            gain_s = if gain_s >= 0.0 { gain_s } else { (2.0 * c) / (denom + discrim * 2.0) };
        }
    } else if mode == 1.0 {
        gain_s = sat / (dist * 4.0).max(1e-10);
    }
    [luma + gain_s * (red - luma), luma + gain_s * (grn - luma), luma + gain_s * (blu - luma)]
}

fn xyz_to_xyy(v: [f32; 3]) -> [f32; 3] {
    let mut d = v[0] + v[1] + v[2];
    d = if d == 0.0 { 0.0 } else { 1.0 / d };
    [v[0] * d, v[1] * d, v[1]]
}

fn xyy_to_xyz(v: [f32; 3]) -> [f32; 3] {
    let d = if v[1] == 0.0 { 0.0 } else { 1.0 / v[1] };
    [v[2] * v[0] * d, v[2], v[2] * (1.0 - v[0] - v[1]) * d]
}

fn xyz_to_uvy(v: [f32; 3]) -> [f32; 3] {
    let mut d = v[0] + 15.0 * v[1] + 3.0 * v[2];
    d = if d == 0.0 { 0.0 } else { 1.0 / d };
    [4.0 * v[0] * d, 9.0 * v[1] * d, v[1]]
}

fn uvy_to_xyz(v: [f32; 3]) -> [f32; 3] {
    let [u, vv, y] = v;
    let d = if vv == 0.0 { 0.0 } else { 1.0 / vv };
    [(9.0 / 4.0) * y * u * d, y, (3.0 / 4.0) * y * (4.0 - u - 6.666666666666667 * vv) * d]
}

fn xyz_to_luv(v: [f32; 3]) -> [f32; 3] {
    let uvy = xyz_to_uvy(v);
    let y = v[1];
    let l = if y <= 0.008856451679 {
        9.0329629629629608 * y
    } else {
        1.16 * y.powf(0.333333333) - 0.16
    };
    [l, 13.0 * l * (uvy[0] - 0.19783001), 13.0 * l * (uvy[1] - 0.46831999)]
}

fn luv_to_xyz(v: [f32; 3]) -> [f32; 3] {
    let l = v[0];
    let d = if l == 0.0 { 0.0 } else { 0.076923076923076927 / l };
    let u = v[1] * d + 0.19783001;
    let vv = v[2] * d + 0.46831999;
    let tmp = (l + 0.16) * 0.86206896551724144;
    let y = if l <= 0.08 { 0.11070564598794539 * l } else { tmp * tmp * tmp };
    let dd = if vv == 0.0 { 0.0 } else { 0.25 / vv };
    [9.0 * y * u * dd, y, y * (12.0 - 3.0 * u - 20.0 * vv) * dd]
}

// ---- PQ, gamma-log, double-log (per channel)

const PQ_M1: f32 = (0.25 * 2610. / 4096.) as f32;
const PQ_M2: f32 = (128. * 2523. / 4096.) as f32;
const PQ_C2: f32 = (32. * 2413. / 4096.) as f32;
const PQ_C3: f32 = (32. * 2392. / 4096.) as f32;
const PQ_C1: f32 = (32. * 2392. / 4096. - 32. * 2413. / 4096. + 1.) as f32;

fn lin_to_pq(v: f32) -> f32 {
    let l = (v * 0.01).abs();
    let y = l.powf(PQ_M1);
    let ratpoly = (PQ_C1 + PQ_C2 * y) / (1.0 + PQ_C3 * y);
    ratpoly.powf(PQ_M2).copysign(v)
}

fn pq_to_lin(v: f32) -> f32 {
    let x = v.abs().powf(1.0 / PQ_M2);
    let nits = ((x - PQ_C1).max(0.0) / (PQ_C2 - PQ_C3 * x)).powf(1.0 / PQ_M1);
    (100.0 * nits).copysign(v)
}

fn lin_to_glog(b: &B, p: usize, x: f32) -> f32 {
    let mirror_in = x - b.f(p);
    let e = mirror_in.abs() + b.f(p);
    let mut ep = b.f(p + 5) * (b.f(p + 7) * e + b.f(p + 8)).ln() + b.f(p + 6);
    if e < b.f(p + 1) {
        ep = b.f(p + 3) * (e + b.f(p + 4)).powf(b.f(p + 2));
    }
    ep * 1.0f32.copysign(mirror_in)
}

fn glog_to_lin(b: &B, p: usize, x: f32) -> f32 {
    let mirror_in = x - b.f(p + 10);
    let ep = mirror_in.abs() + b.f(p + 10);
    let mut e = (((ep - b.f(p + 6)) / b.f(p + 5)).exp() - b.f(p + 8)) / b.f(p + 7);
    if ep < b.f(p + 9) {
        e = (ep / b.f(p + 3)).powf(1.0 / b.f(p + 2)) - b.f(p + 4);
    }
    e * 1.0f32.copysign(mirror_in)
}

fn lin_to_dlog(b: &B, p: usize, x: f32) -> f32 {
    if x <= b.f(p) {
        return b.f(p + 2) * (b.f(p + 4) * x + b.f(p + 5)).ln() + b.f(p + 3);
    }
    if x < b.f(p + 1) {
        return b.f(p + 10) * x + b.f(p + 11);
    }
    b.f(p + 6) * (b.f(p + 8) * x + b.f(p + 9)).ln() + b.f(p + 7)
}

fn dlog_to_lin(b: &B, p: usize, y: f32) -> f32 {
    if y <= b.f(p + 12) {
        return (((y - b.f(p + 3)) / b.f(p + 2)).exp() - b.f(p + 5)) / b.f(p + 4);
    }
    if y < b.f(p + 13) {
        return (y - b.f(p + 11)) / b.f(p + 10);
    }
    (((y - b.f(p + 7)) / b.f(p + 6)).exp() - b.f(p + 9)) / b.f(p + 8)
}

// ---- ACES 2.0

const CAM_NL_OFFSET: f32 = 0.2713 * 100.0;
// OCIO's 3.14159265358979f, the same f32
const PI: f32 = std::f32::consts::PI;

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    (b - a) * t + a
}

fn cone_fwd(v: f32) -> f32 {
    let f = v.abs().powf(0.42);
    (f / (CAM_NL_OFFSET + f)).copysign(v)
}

fn cone_inv(v: f32) -> f32 {
    let r = min(v.abs(), 0.99);
    let f = CAM_NL_OFFSET * r / (1.0 - r);
    f.powf(1.0 / 0.42).copysign(v)
}

fn a2_rgb_to_aab(b: &B, p: usize, v: [f32; 3]) -> [f32; 3] {
    let c = b.m(p + A2_IN_CAM, v);
    b.m(p + A2_IN_AAB, [cone_fwd(c[0]), cone_fwd(c[1]), cone_fwd(c[2])])
}

fn a2_aab_to_rgb(b: &B, p: usize, aab: [f32; 3]) -> [f32; 3] {
    let c = b.m(p + A2_OUT_CONE, aab);
    b.m(p + A2_OUT_RGB, [cone_inv(c[0]), cone_inv(c[1]), cone_inv(c[2])])
}

// achromatic response -> luminance -> J (non-negative inputs)
fn a2_a_to_y(b: &B, p: usize, a: f32) -> f32 {
    let ra = min(b.f(p + A2_A_W_J) * a, 0.99);
    (CAM_NL_OFFSET * ra / (1.0 - ra)).powf(1.0 / 0.42) / b.f(p + A2_F_L_N)
}

fn a2_y_to_j(b: &B, p: usize, y: f32) -> f32 {
    let fly = (y * b.f(p + A2_F_L_N)).powf(0.42);
    let ra = fly / (CAM_NL_OFFSET + fly);
    100.0 * (ra * b.f(p + A2_INV_A_W_J)).powf(b.f(p + A2_CZ))
}

fn a2_j_to_a(b: &B, p: usize, j: f32) -> f32 {
    (j * 0.01).powf(b.f(p + A2_INV_CZ))
}

// the tone scale on luminance, in nits
fn a2_tonescale_y(b: &B, p: usize, y: f32, inv: bool) -> f32 {
    let (m2, s2, g, t1) = (b.f(p + A2_M2), b.f(p + A2_S2), b.f(p + A2_G), b.f(p + A2_T1));
    if inv {
        let z = (y / 100.0).min(b.f(p + A2_INV_LIMIT)).max(0.0);
        let f = (z + (z * (4.0 * t1 + z)).sqrt()) / 2.0;
        if f <= 0.0 {
            return 0.0;
        }
        return s2 / ((m2 / f).powf(1.0 / g) - 1.0);
    }
    let f = m2 * (y / (y + s2)).powf(g);
    (f * f / (f + t1)).max(0.0) * b.f(p + A2_N_R)
}

fn a2_tonescale_j(b: &B, p: usize, j: f32, inv: bool) -> f32 {
    let y = a2_a_to_y(b, p, a2_j_to_a(b, p, j.abs()));
    a2_y_to_j(b, p, a2_tonescale_y(b, p, y, inv)).copysign(j)
}

fn a2_hue(a: f32, bb: f32) -> f32 {
    let h = 180.0 * bb.atan2(a) / PI;
    if h < 0.0 { h + 360.0 } else { h }
}

fn a2_wrap_hue(h: f32) -> f32 {
    let y = h % 360.0;
    if y < 0.0 { y + 360.0 } else { y }
}

// reach gamut M at limit J max, one entry per degree
fn a2_reach_m(b: &B, p: usize, h: f32) -> f32 {
    let hb = (h as u32).min(359) as usize;
    lerp(b.f(p + A2_REACH + hb + 1), b.f(p + A2_REACH + hb + 2), h - hb as f32)
}

fn a2_chroma_norm(b: &B, p: usize, c1: f32, s1: f32) -> f32 {
    let c2 = 2.0 * c1 * c1 - 1.0;
    let s2 = 2.0 * c1 * s1;
    let c3 = 4.0 * c1 * c1 * c1 - 3.0 * c1;
    let s3 = 3.0 * s1 - 4.0 * s1 * s1 * s1;
    let m = 11.34072 * c1 + 16.46899 * c2 + 7.88380 * c3 + 14.66441 * s1 + -6.37224 * s2 + 9.19364 * s3 + 77.12896;
    m * b.f(p + A2_CC_SCALE)
}

fn a2_toe(x: f32, limit: f32, k1_in: f32, k2_in: f32, inv: bool) -> f32 {
    if x > limit {
        return x;
    }
    let k2 = max(k2_in, 0.001);
    let k1 = (k1_in * k1_in + k2 * k2).sqrt();
    let k3 = (limit + k1) / (limit + k2);
    if inv {
        return (x * x + k1 * x) / (k3 * (x + k2));
    }
    let mb = k3 * x - k1;
    let mac = k2 * k3 * x;
    0.5 * (mb + (mb * mb + 4.0 * mac).sqrt())
}

// chroma compression of M; j is the untoned J, jt the tone-mapped one (fwd: m is the input M,
// inv: m is the compressed M)
fn a2_chroma(b: &B, p: usize, j: f32, jt: f32, m: f32, mnorm: f32, reach_m: f32, inv: bool) -> f32 {
    if m == 0.0 {
        return m;
    }
    let (ljm, mgi) = (b.f(p + A2_LJM), b.f(p + A2_MGI));
    let (sat, sat_thr, compr) = (b.f(p + A2_SAT), b.f(p + A2_SAT_THR), b.f(p + A2_COMPR));
    let nj = jt / ljm;
    let snj = (1.0 - nj).max(0.0);
    let limit = nj.powf(mgi) * reach_m / mnorm;
    let mut mm;
    if inv {
        mm = m / mnorm;
        mm = a2_toe(mm, limit, nj * compr, snj, true);
        mm = limit - a2_toe(limit - mm, limit - 0.001, snj * sat, (nj * nj + sat_thr).sqrt(), true);
        mm *= mnorm;
        mm *= (jt / j).powf(-mgi);
    } else {
        mm = m * (jt / j).powf(mgi);
        mm /= mnorm;
        mm = limit - a2_toe(limit - mm, limit - 0.001, snj * sat, (nj * nj + sat_thr).sqrt(), false);
        mm = a2_toe(mm, limit, nj * compr, snj, false);
        mm *= mnorm;
    }
    mm
}

fn a2_solve_j(j: f32, m: f32, focus_j: f32, max_j: f32, slope_gain: f32) -> f32 {
    let ms = m / slope_gain;
    let a = ms / focus_j;
    if j < focus_j {
        let bq = 1.0 - ms;
        let c = -j;
        let det = bq * bq - 4.0 * a * c;
        return -2.0 * c / (bq + det.sqrt());
    }
    let bq = -(1.0 + ms + max_j * a);
    let c = max_j * ms + j;
    let det = bq * bq - 4.0 * a * c;
    -2.0 * c / (bq - det.sqrt())
}

fn a2_boundary_m(j_axis: f32, slope: f32, inv_gamma: f32, j_max: f32, m_max: f32, j_ref: f32) -> f32 {
    let shifted = j_ref * (j_axis / j_ref).powf(inv_gamma);
    shifted * m_max / (j_max - slope * m_max)
}

// a NaN of one boundary is dropped, not kept as by OCIO's `std::min`: it comes from a highlight a
// rounding above the peak, which OCIO turns black
fn a2_smin(a: f32, bb: f32, s_ref: f32) -> f32 {
    let s = 0.12 * s_ref;
    let h = (s - (a - bb).abs()).max(0.0) / s;
    a.min(bb) - h * h * h * s * (1.0 / 6.0)
}

// the hue table entry above h (entries are not evenly spaced: a short search around h's degree)
fn a2_hue_interval(b: &B, p: usize, h: f32) -> usize {
    let mut i = 1 + (h as u32).min(359) as i32;
    let mut lo = (i + b.f(p + A2_RANGE0) as i32).max(0);
    let mut hi = (i + b.f(p + A2_RANGE1) as i32).min(361);
    for _ in 0..16 {
        if lo + 1 >= hi {
            break;
        }
        if h > b.f(p + A2_TAB + i as usize * 4) {
            lo = i;
        } else {
            hi = i;
        }
        i = (lo + hi) / 2;
    }
    hi.max(1) as usize
}

// one pass of OCIO's compressGamut: (J, M) -> (J, M); jx sets the focus gain.
// cusp: cusp J, cusp M, 1 / upper hull gamma, focus J, analytical threshold
fn a2_compress(b: &B, p: usize, j: f32, m: f32, jx: f32, cusp: [f32; 5], reach_m: f32, inv: bool) -> [f32; 2] {
    let [cusp_j, cusp_m, top_gi, focus_j, thr] = cusp;
    let (ljm, mgi) = (b.f(p + A2_LJM), b.f(p + A2_MGI));
    let mut gain = ljm * b.f(p + A2_FOCUS_DIST);
    if jx > thr {
        // the shader has no log10 and takes log2 * log10(2); here OCIO's log10, as the inverse
        // near J max is sensitive enough to show the last bit
        let mut adj = ((ljm - thr) / (ljm - jx).max(0.0001)).log10();
        adj = adj * adj + 1.0;
        gain *= adj;
    }
    let j_is = a2_solve_j(j, m, focus_j, ljm, gain);
    let ds = if j_is < focus_j { j_is } else { ljm - j_is };
    let slope = ds * (j_is - focus_j) / (focus_j * gain);
    let j_ic = a2_solve_j(cusp_j, cusp_m, focus_j, ljm, gain);
    let m_lower = a2_boundary_m(j_is, slope, b.f(p + A2_LOWER_GI), cusp_j, cusp_m, j_ic);
    let m_upper = a2_boundary_m(ljm - j_is, -slope, top_gi, ljm - cusp_j, cusp_m, ljm - j_ic);
    let gb = a2_smin(m_lower, m_upper, cusp_m);
    if gb <= 0.0 {
        return [j, 0.0];
    }
    let rb = a2_boundary_m(j_is, slope, mgi, ljm, reach_m, ljm);
    let prop = max(gb / rb, 0.75);
    let thr_m = prop * gb;
    let mut mr = m;
    if !(m <= thr_m || prop >= 1.0) {
        let go = gb - thr_m;
        let ro = rb - thr_m;
        let scale = ro / ((ro / go) - 1.0);
        let nd = (m - thr_m) / scale;
        mr = thr_m + scale * nd / (1.0 + nd);
        if inv {
            mr = thr_m + scale;
            if nd < 1.0 {
                mr = thr_m + scale * -(nd / (nd - 1.0));
            }
        }
    }
    [j_is + mr * slope, mr]
}

fn a2_gamut(b: &B, p: usize, j: f32, m: f32, h: f32, reach_m: f32, inv: bool) -> [f32; 2] {
    if j <= 0.0 {
        return [0.0, 0.0];
    }
    let ljm = b.f(p + A2_LJM);
    if m <= 0.0 || j > ljm {
        return [j, 0.0];
    }
    let i_hi = a2_hue_interval(b, p, h);
    let e0 = p + A2_TAB + (i_hi - 1) * 4;
    let e1 = p + A2_TAB + i_hi * 4;
    let t = (h - b.f(e0)) / (b.f(e1) - b.f(e0));
    let cusp_j = lerp(b.f(e0 + 1), b.f(e1 + 1), t);
    let cusp_m = lerp(b.f(e0 + 2), b.f(e1 + 2), t);
    let top_gi = lerp(b.f(e0 + 3), b.f(e1 + 3), t);
    let focus_j = lerp(cusp_j, b.f(p + A2_MID_J), (1.3 - cusp_j / ljm).min(1.0));
    let thr = lerp(cusp_j, ljm, 0.3);
    let cusp = [cusp_j, cusp_m, top_gi, focus_j, thr];
    let mut jx = j;
    if inv && jx > thr {
        jx = a2_compress(b, p, j, m, jx, cusp, reach_m, true)[0];
    }
    a2_compress(b, p, j, m, jx, cusp, reach_m, inv)
}

fn a2_output(b: &B, p: usize, v: [f32; 3], inv: bool) -> [f32; 3] {
    let aab = a2_rgb_to_aab(b, p, v);
    if aab[0] <= 0.0 {
        return [0.0; 3];
    }
    let j = 100.0 * aab[0].powf(b.f(p + A2_CZ));
    let m = (aab[1] * aab[1] + aab[2] * aab[2]).sqrt();
    let h = a2_hue(aab[1], aab[2]);
    let hr = PI * h / 180.0;
    let (cos_h, sin_h) = (hr.cos(), hr.sin());
    let reach_m = a2_reach_m(b, p, h);
    let mnorm = a2_chroma_norm(b, p, cos_h, sin_h);
    let jm = if inv {
        let g = a2_gamut(b, p, j, m, h, reach_m, true);
        let jo = a2_tonescale_j(b, p, g[0], true);
        [jo, a2_chroma(b, p, jo, g[0], g[1], mnorm, reach_m, true)]
    } else {
        let jt = a2_y_to_j(b, p, a2_tonescale_y(b, p, a2_a_to_y(b, p, aab[0]), false));
        let mt = a2_chroma(b, p, j, jt, m, mnorm, reach_m, false);
        a2_gamut(b, p, jt, mt, h, reach_m, false)
    };
    a2_aab_to_rgb(b, p, [a2_j_to_a(b, p, jm[0]), jm[1] * cos_h, jm[1] * sin_h])
}

// the JMh styles: J, M, hue in degrees
fn a2_jmh(b: &B, p: usize, style: u32, v: [f32; 3]) -> [f32; 3] {
    if style == A2_RGB_TO_JMH {
        let aab = a2_rgb_to_aab(b, p, v);
        if aab[0] <= 0.0 {
            return [0.0; 3];
        }
        return [
            100.0 * aab[0].powf(b.f(p + A2_CZ)),
            (aab[1] * aab[1] + aab[2] * aab[2]).sqrt(),
            a2_hue(aab[1], aab[2]),
        ];
    }
    let h = a2_wrap_hue(v[2]);
    let hr = PI * h / 180.0;
    let (cos_h, sin_h) = (hr.cos(), hr.sin());
    if style == A2_JMH_TO_RGB {
        return a2_aab_to_rgb(b, p, [a2_j_to_a(b, p, v[0]), v[1] * cos_h, v[1] * sin_h]);
    }
    let reach_m = a2_reach_m(b, p, h);
    if style == A2_TS_FWD {
        let jt = a2_tonescale_j(b, p, v[0], false);
        return [jt, a2_chroma(b, p, v[0], jt, v[1], a2_chroma_norm(b, p, cos_h, sin_h), reach_m, false), h];
    }
    if style == A2_TS_INV {
        let j = a2_tonescale_j(b, p, v[0], true);
        return [j, a2_chroma(b, p, j, v[0], v[1], a2_chroma_norm(b, p, cos_h, sin_h), reach_m, true), h];
    }
    let jm = a2_gamut(b, p, v[0], v[1], h, reach_m, style == A2_GC_INV);
    [jm[0], jm[1], h]
}

/// f32 mirror of the shader's `ocio_fixed(style, p, v)`, reading the same block.
pub fn eval(style: u32, p: &[f32], v: [f32; 3]) -> [f32; 3] {
    let b = B(p);
    match style {
        REDMOD_FWD | REDMOD_INV => redmod(&b, 0, v, style == REDMOD_INV),
        GLOW_FWD | GLOW_INV => glow(&b, 0, v, style == GLOW_INV),
        SURROUND => surround(&b, 0, v),
        GAMUT13_FWD | GAMUT13_INV => gamut13(&b, 0, v, style == GAMUT13_INV),
        RGB_TO_HSV => rgb_to_hsv(v),
        HSV_TO_RGB => hsv_to_rgb(v),
        XYZ_TO_XYY => xyz_to_xyy(v),
        XYY_TO_XYZ => xyy_to_xyz(v),
        XYZ_TO_UVY => xyz_to_uvy(v),
        UVY_TO_XYZ => uvy_to_xyz(v),
        XYZ_TO_LUV => xyz_to_luv(v),
        LUV_TO_XYZ => luv_to_xyz(v),
        LIN_TO_PQ => v.map(lin_to_pq),
        PQ_TO_LIN => v.map(pq_to_lin),
        LIN_TO_GLOG => v.map(|x| lin_to_glog(&b, 0, x)),
        GLOG_TO_LIN => v.map(|x| glog_to_lin(&b, 0, x)),
        LIN_TO_DLOG => v.map(|x| lin_to_dlog(&b, 0, x)),
        DLOG_TO_LIN => v.map(|x| dlog_to_lin(&b, 0, x)),
        RGB_TO_HSY => rgb_to_hsy(v, b.f(0)),
        HSY_TO_RGB => hsy_to_rgb(v, b.f(0)),
        A2_OUT_FWD | A2_OUT_INV => a2_output(&b, 0, v, style == A2_OUT_INV),
        A2_RGB_TO_JMH..=A2_GC_INV => a2_jmh(&b, 0, style, v),
        A2_RGB_TO_HMJ => {
            let [j, m, h] = a2_jmh(&b, 0, A2_RGB_TO_JMH, v);
            [h / 360.0, m / 200.0, j / 100.0]
        }
        A2_HMJ_TO_RGB => a2_jmh(&b, 0, A2_JMH_TO_RGB, [v[2] * 100.0, v[1] * 200.0, v[0] * 360.0]),
        _ => v,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::curve::{self, BSpline, RgbCurve};

    // fixed.wgsl and curve.wgsl parse and validate with the storage buffer the including shader declares
    #[test]
    fn shaders_validate() {
        let src = format!(
            "@group(0) @binding(0) var<storage, read> OP: array<f32>;
{}
{}
             @group(0) @binding(1) var<storage, read_write> OUT: array<vec4<f32>>;
             @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
             let v = ocio_fixed(id.x, id.y, vec3<f32>(0.18));
             OUT[id.x] = vec4<f32>(ocio_rgb_curve(id.z, v), 1.0);
}}
",
            include_str!("shaders/fixed.wgsl"),
            include_str!("shaders/curve.wgsl")
        );
        let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
    }

    fn run(style: FixedStyle, params: &[f64], v: [f32; 3]) -> [f32; 3] {
        let (id, block) = pack(&Fixed::new(style, params.to_vec()).unwrap()).unwrap();
        eval(id, &block, v)
    }

    const P3: [f64; 9] = [1000.0, 0.68, 0.32, 0.265, 0.69, 0.15, 0.06, 0.3127, 0.329];

    // ACES 2.0 at 1000 nits: grey lands near 15 nits, the inverse brings scene values back
    #[test]
    fn aces2_round_trip() {
        let g = run(FixedStyle::AcesOutputTransform20Fwd, &P3, [0.18; 3]);
        assert!((g[1] - 0.15).abs() < 0.02, "{g:?}");
        let mut worst = 0.0f32;
        for c in [
            [0.18, 0.18, 0.18],
            [0.5, 0.2, 0.05],
            [0.02, 0.05, 0.3],
            [4.0, 3.0, 1.0],
            [0.01, 0.01, 0.012],
        ] {
            let d = run(FixedStyle::AcesOutputTransform20Fwd, &P3, c);
            let back = run(FixedStyle::AcesOutputTransform20Inv, &P3, d);
            for k in 0..3 {
                worst = worst.max((back[k] - c[k]).abs() / c[k].max(0.01));
            }
        }
        assert!(worst < 2e-3, "{worst}");
    }

    // Values of OpenColorIO 2.5.2's CPU processor where the last bit of the CAM16 matrices decides
    // most: with their products made in doubles these came out up to 0.8 % away.
    #[test]
    fn aces2_inverse_matches_ocio() {
        let rec709 = [100.0, 0.64, 0.33, 0.30, 0.60, 0.15, 0.06, 0.3127, 0.329];
        let p3 = [100.0, 0.68, 0.32, 0.265, 0.69, 0.15, 0.06, 0.3127, 0.329];
        let (out, gamut) = (FixedStyle::AcesOutputTransform20Inv, FixedStyle::AcesGamutCompress20Inv);
        for (style, params, v, want) in [
            (out, &rec709, [0.9976008, 0.8298207, 0.30676782], [4.311806, 3.9247394, 0.48435175]),
            (out, &p3, [0.9950167, 0.74435526, 0.32284355], [3.5250406, 2.8076568, 0.4577834]),
            (gamut, &rec709, [88.778244, 29.015213, 167.70454], [149.87134, 1562.9684, 167.70454]),
            (gamut, &p3, [42.931343, 26.236027, 200.15933], [-1343.5525, 16120.894, 200.15933]),
        ] {
            let got = run(style, params, v);
            for c in 0..3 {
                assert!((got[c] - want[c]).abs() <= 5e-5 * f32::abs(want[c]), "{v:?}: {got:?}, OCIO {want:?}");
            }
        }
    }

    #[test]
    fn params_checked() {
        assert!(Fixed::new(FixedStyle::AcesOutputTransform20Fwd, vec![100.0]).is_err());
        assert!(Fixed::new(FixedStyle::Rec2100SurroundFwd, vec![0.001]).is_err());
        assert!(Fixed::new(FixedStyle::AcesRedMod10Fwd, vec![1.0]).is_err());
        assert!(Fixed::new(FixedStyle::AcesGamutComp13Fwd, vec![1.147, 1.264, 1.312, 0.815, 0.803, 0.880, 1.2]).is_ok());
    }

    // ACES 1.x RRT shaper: forward then inverse comes back
    #[test]
    fn curve_round_trip() {
        let id = BSpline {
            points: vec![[0.0, 0.0], [1.0, 1.0]],
            slopes: vec![],
        };
        let m = BSpline {
            points: vec![
                [-5.26017743, -4.0],
                [-3.75502745, -3.57868829],
                [-2.24987747, -1.82131329],
                [-0.74472749, 0.68124124],
                [1.06145248, 2.87457742],
                [2.86763245, 3.83406206],
                [4.67381243, 4.0],
            ],
            slopes: vec![0.0, 0.55982688, 1.77532247, 1.55, 0.8787017, 0.18374463, 0.0],
        };
        let c = RgbCurve {
            style: curve::GradingStyle::Log,
            curves: [id.clone(), id.clone(), id, m],
            bypass_lin_to_log: false,
            inverse: false,
        };
        let (f, i) = (curve::pack(&c), curve::pack(&c.inverted()));
        for x in [-4.0f32, -2.0, 0.0, 1.5, 3.9] {
            let y = curve::eval(&f, [x, x, x]);
            let b = curve::eval(&i, y);
            assert!((b[0] - x).abs() < 1e-4, "{x} -> {y:?} -> {b:?}");
        }
    }
}
