//! ACES 2.0 Output Transform (display rendering), ported from OpenColorIO's
//! `ops/fixedfunction/ACES2/Transform.cpp`.
//!
//! SPDX-License-Identifier: BSD-3-Clause
//! Copyright Contributors to the OpenColorIO Project.
//!
//! The transform takes ACES2065-1 (AP0) linear input and produces linear
//! display RGB in the limiting primaries, normalised so that
//! `peak_luminance / 100` is display white.

use crate::primaries::{Mat3, Primaries};

type F3 = [f32; 3];

const PI: f32 = std::f32::consts::PI;
const HUE_LIMIT: f32 = 360.0;

// CAM
const REFERENCE_LUMINANCE: f32 = 100.0;
const L_A: f32 = 100.0;
const Y_B: f32 = 20.0;
const SURROUND: F3 = [0.9, 0.59, 0.9]; // dim surround
const J_SCALE: f32 = 100.0;
const CAM_NL_Y_REFERENCE: f32 = 100.0;
const CAM_NL_OFFSET: f32 = 0.2713 * CAM_NL_Y_REFERENCE;
const CAM_NL_SCALE: f32 = 4.0 * CAM_NL_Y_REFERENCE;

// Chroma compression
const CHROMA_COMPRESS: f32 = 2.4;
const CHROMA_COMPRESS_FACT: f32 = 3.3;
const CHROMA_EXPAND: f32 = 1.3;
const CHROMA_EXPAND_FACT: f32 = 0.69;
const CHROMA_EXPAND_THR: f32 = 0.5;

// Gamut compression
const SMOOTH_CUSPS: f32 = 0.12;
const SMOOTH_M: f32 = 0.27;
const CUSP_MID_BLEND: f32 = 1.3;
const FOCUS_GAIN_BLEND: f32 = 0.3;
const FOCUS_DISTANCE: f32 = 1.35;
const FOCUS_DISTANCE_SCALING: f32 = 1.75;
const COMPRESSION_THRESHOLD: f32 = 0.75;

// Table generation
const GAMMA_MINIMUM: f32 = 0.0;
const GAMMA_MAXIMUM: f32 = 5.0;
const GAMMA_SEARCH_STEP: f32 = 0.4;
const GAMMA_ACCURACY: f32 = 1e-5;
const CUSP_CORNER_COUNT: usize = 6;
const TOTAL_CORNER_COUNT: usize = CUSP_CORNER_COUNT + 2;
const MAX_SORTED_CORNERS: usize = 2 * CUSP_CORNER_COUNT;
const REACH_CUSP_TOLERANCE: f32 = 1e-3;
const DISPLAY_CUSP_TOLERANCE: f32 = 1e-7;

// Tables: 360 nominal entries plus one lower and two upper wrap entries.
const TABLE_NOMINAL: usize = 360;
const TABLE_BASE: usize = 1;
const TABLE_TOTAL: usize = TABLE_NOMINAL + 3;
const LOWER_WRAP: usize = 0;
const UPPER_WRAP: usize = TABLE_BASE + TABLE_NOMINAL;
const FIRST_NOMINAL: usize = TABLE_BASE;
const LAST_NOMINAL: usize = UPPER_WRAP - 1;

type Table1d = [f32; TABLE_TOTAL];
type Table3d = [F3; TABLE_TOTAL];

#[inline]
fn lerpf(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn lerp3(a: &F3, b: &F3, t: f32) -> F3 {
    [lerpf(a[0], b[0], t), lerpf(a[1], b[1], t), lerpf(a[2], b[2], t)]
}

#[inline]
fn to_radians(v: f32) -> f32 {
    PI * v / 180.0
}

#[inline]
fn from_radians_unwrapped(v: f32) -> f32 {
    let y = 180.0 * v / PI;
    if y < 0.0 { y + HUE_LIMIT } else { y }
}

#[inline]
fn hue_position_in_uniform_table(wrapped_hue: f32) -> usize {
    (wrapped_hue as usize).min(TABLE_NOMINAL - 1)
}

#[inline]
fn base_hue_for_position(i: usize) -> f32 {
    i as f32
}

// ------------------------------------------------------------------ CAM

#[derive(Clone, Copy, Debug)]
pub struct JMhParams {
    pub rgb_to_cam16_c: Mat3,
    pub cam16_c_to_rgb: Mat3,
    pub cone_response_to_aab: Mat3,
    pub aab_to_cone_response: Mat3,
    pub f_l_n: f32,
    pub cz: f32,
    pub inv_cz: f32,
    pub a_w_j: f32,
    pub inv_a_w_j: f32,
}

#[inline]
fn cone_compress_fwd_abs(rc: f32) -> f32 {
    let f_l_y = rc.powf(0.42);
    f_l_y / (CAM_NL_OFFSET + f_l_y)
}

#[inline]
fn cone_compress_inv_abs(ra: f32) -> f32 {
    let ra_lim = ra.min(0.99);
    let f_l_y = (CAM_NL_OFFSET * ra_lim) / (1.0 - ra_lim);
    f_l_y.powf(1.0 / 0.42)
}

#[inline]
fn cone_compress_fwd(v: f32) -> f32 {
    cone_compress_fwd_abs(v.abs()).copysign(v)
}

#[inline]
fn cone_compress_inv(v: f32) -> f32 {
    cone_compress_inv_abs(v.abs()).copysign(v)
}

#[inline]
fn achromatic_n_to_j(a: f32, cz: f32) -> f32 {
    J_SCALE * a.powf(cz)
}

#[inline]
fn j_to_achromatic_n(j: f32, inv_cz: f32) -> f32 {
    (j * (1.0 / J_SCALE)).powf(inv_cz)
}

#[inline]
fn a_to_y(a: f32, p: &JMhParams) -> f32 {
    let ra = p.a_w_j * a;
    cone_compress_inv_abs(ra) / p.f_l_n
}

#[inline]
fn y_to_j_abs(abs_y: f32, p: &JMhParams) -> f32 {
    let ra = cone_compress_fwd_abs(abs_y * p.f_l_n);
    achromatic_n_to_j(ra * p.inv_a_w_j, p.cz)
}

pub fn y_to_j(y: f32, p: &JMhParams) -> f32 {
    y_to_j_abs(y.abs(), p).copysign(y)
}

pub fn rgb_to_aab(rgb: F3, p: &JMhParams) -> F3 {
    let rgb_m = p.rgb_to_cam16_c.mul_vec(rgb);
    let rgb_a = [cone_compress_fwd(rgb_m[0]), cone_compress_fwd(rgb_m[1]), cone_compress_fwd(rgb_m[2])];
    p.cone_response_to_aab.mul_vec(rgb_a)
}

pub fn aab_to_jmh(aab: F3, p: &JMhParams) -> F3 {
    if aab[0] <= 0.0 {
        return [0.0, 0.0, 0.0];
    }
    let j = achromatic_n_to_j(aab[0], p.cz);
    let m = (aab[1] * aab[1] + aab[2] * aab[2]).sqrt();
    let h = from_radians_unwrapped(aab[2].atan2(aab[1]));
    [j, m, h]
}

pub fn rgb_to_jmh(rgb: F3, p: &JMhParams) -> F3 {
    aab_to_jmh(rgb_to_aab(rgb, p), p)
}

#[inline]
fn jmh_to_aab_trig(jmh: F3, cos_hr: f32, sin_hr: f32, p: &JMhParams) -> F3 {
    let a = j_to_achromatic_n(jmh[0], p.inv_cz);
    [a, jmh[1] * cos_hr, jmh[1] * sin_hr]
}

pub fn jmh_to_aab(jmh: F3, p: &JMhParams) -> F3 {
    let h_rad = to_radians(jmh[2]);
    jmh_to_aab_trig(jmh, h_rad.cos(), h_rad.sin(), p)
}

pub fn aab_to_rgb(aab: F3, p: &JMhParams) -> F3 {
    let rgb_a = p.aab_to_cone_response.mul_vec(aab);
    let rgb_m = [cone_compress_inv(rgb_a[0]), cone_compress_inv(rgb_a[1]), cone_compress_inv(rgb_a[2])];
    p.cam16_c_to_rgb.mul_vec(rgb_m)
}

pub fn jmh_to_rgb(jmh: F3, p: &JMhParams) -> F3 {
    aab_to_rgb(jmh_to_aab(jmh, p), p)
}

fn model_gamma() -> f32 {
    SURROUND[1] * (1.48 + (Y_B / REFERENCE_LUMINANCE).sqrt())
}

/// Chromaticities (red, green, blue, white) in doubles, as OpenColorIO holds them.
pub type Chroma64 = [[f64; 2]; 4];

pub const AP0_XY: Chroma64 = [[0.7347, 0.2653], [0.0, 1.0], [0.0001, -0.077], [0.32168, 0.33767]];
pub const AP1_XY: Chroma64 = [[0.713, 0.293], [0.165, 0.830], [0.128, 0.044], [0.32168, 0.33767]];
pub const CAM16_XY: Chroma64 = [[0.8336, 0.1735], [2.3854, -1.4659], [0.087, -0.125], [0.333, 0.333]];

/// `p`'s chromaticities as the decimals they are written with (0.64, not 0.6399999857): what
/// OCIO's matrix builtins are made from.
pub fn chroma_exact(p: &Primaries) -> Chroma64 {
    let d = |v: f32| v.to_string().parse::<f64>().unwrap_or(v as f64);
    [p.red, p.green, p.blue, p.white].map(|c| c.map(d))
}

/// `p`'s chromaticities as OCIO's ACES 2.0 fixed functions take limiting primaries: their f32
/// parameters, widened.
pub fn chroma_f32(p: &Primaries) -> Chroma64 {
    [p.red, p.green, p.blue, p.white].map(|c| c.map(f64::from))
}

type M64 = [[f64; 3]; 3];

/// OCIO's inverse (`MatrixArray::inverse`, Gauss-Jordan with pivoting), step for step: the last bit
/// of these matrices decides where the gamut tables' searches stop.
fn inv64(m: &M64) -> M64 {
    let mut t = *m;
    let mut s = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for i in 0..3 {
        let mut pivot = i;
        for j in i + 1..3 {
            if t[j][i].abs() > t[pivot][i].abs() {
                pivot = j;
            }
        }
        t.swap(i, pivot);
        s.swap(i, pivot);
        for j in i + 1..3 {
            let f = t[j][i] / t[i][i];
            for k in 0..3 {
                t[j][k] -= f * t[i][k];
                s[j][k] -= f * s[i][k];
            }
        }
    }
    for i in (0..3).rev() {
        let f = t[i][i];
        for k in 0..3 {
            t[i][k] /= f;
            s[i][k] /= f;
        }
        for j in 0..i {
            let f = t[j][i];
            for k in 0..3 {
                t[j][k] -= f * t[i][k];
                s[j][k] -= f * s[i][k];
            }
        }
    }
    s
}

fn mul64(a: &M64, b: &M64) -> M64 {
    let mut o = [[0.0; 3]; 3];
    for (r, row) in o.iter_mut().enumerate() {
        for (c, v) in row.iter_mut().enumerate() {
            *v = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    o
}

/// RGB -> XYZ in doubles, white at Y = 1 (OCIO's `rgb2xyz_from_xy`).
fn rgb2xyz64(p: &Chroma64) -> M64 {
    let mut m = [[0.0; 3]; 3];
    for i in 0..3 {
        m[0][i] = p[i][0];
        m[1][i] = p[i][1];
        m[2][i] = 1.0 - p[i][0] - p[i][1];
    }
    let inv = inv64(&m);
    let w = [p[3][0] / p[3][1], 1.0, (1.0 - p[3][0] - p[3][1]) / p[3][1]];
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        let gain = w[0] * inv[i][0] + w[1] * inv[i][1] + w[2] * inv[i][2];
        for j in 0..3 {
            out[j][i] = gain * m[j][i];
        }
    }
    out
}

fn f33(m: &M64) -> Mat3 {
    Mat3([m[0][0], m[0][1], m[0][2], m[1][0], m[1][1], m[1][2], m[2][0], m[2][1], m[2][2]].map(|v| v as f32))
}

fn m64(m: &Mat3) -> M64 {
    let v = m.0.map(f64::from);
    [[v[0], v[1], v[2]], [v[3], v[4], v[5]], [v[6], v[7], v[8]]]
}

/// RGB `src` -> RGB `dst` (no white adaptation), made in doubles and rounded once, as OCIO
/// makes and combines its matrices.
pub fn conversion64(src: &Chroma64, dst: &Chroma64) -> Mat3 {
    if src == dst {
        return Mat3::IDENTITY;
    }
    f33(&mul64(&inv64(&rgb2xyz64(dst)), &rgb2xyz64(src)))
}

/// `a * b` in f32, as OCIO's `mult_f33_f33` makes the CAM16 matrices.
fn mul33(a: &Mat3, b: &Mat3) -> Mat3 {
    let (a, b) = (&a.0, &b.0);
    let e = |r: usize, c: usize| a[r * 3] * b[c] + a[r * 3 + 1] * b[c + 3] + a[r * 3 + 2] * b[c + 6];
    Mat3([e(0, 0), e(0, 1), e(0, 2), e(1, 0), e(1, 1), e(1, 2), e(2, 0), e(2, 1), e(2, 2)])
}

/// The inverse of an f32 matrix, worked out in doubles and rounded once (`invert_f33`).
fn inv33(m: &Mat3) -> Mat3 {
    f33(&inv64(&m64(m)))
}

/// `a * b` of two f32 matrices, multiplied in doubles and rounded once.
pub fn mul_exact(a: &Mat3, b: &Mat3) -> Mat3 {
    f33(&mul64(&m64(a), &m64(b)))
}

/// The CAM16 parameters for `prims`: AP0, AP1 as OCIO's constants, other (limiting) primaries
/// as OCIO's fixed functions read them ([`chroma_f32`]).
pub fn init_jmh_params(prims: &Primaries) -> JMhParams {
    let xy = if *prims == Primaries::AP0 {
        AP0_XY
    } else if *prims == Primaries::AP1 {
        AP1_XY
    } else {
        chroma_f32(prims)
    };
    init_jmh_params_xy(&xy)
}

/// OCIO's `init_JMhParams`: the RGB to XYZ matrices made in doubles and rounded once, everything
/// after them in f32 and in its order. Their products too: made in doubles they differ in the last
/// bit, and the gamut compression turns that into 1 % of a dark channel.
pub fn init_jmh_params_xy(prims: &Chroma64) -> JMhParams {
    let base = Mat3([2.0, 1.0, 1.0 / 20.0, 1.0, -12.0 / 11.0, 1.0 / 11.0, 1.0 / 9.0, 1.0 / 9.0, -2.0 / 9.0]);
    let m16 = f33(&inv64(&rgb2xyz64(&CAM16_XY)));
    let rgb_to_xyz = f33(&rgb2xyz64(prims));
    let xyz_w = rgb_to_xyz.mul_vec([REFERENCE_LUMINANCE; 3]);
    let y_w = xyz_w[1];
    let rgb_w = m16.mul_vec(xyz_w);
    let k = 1.0f32 / (5.0 * L_A + 1.0);
    let k4 = k * k * k * k;
    let f_l = 0.2 * k4 * (5.0 * L_A) + 0.1 * (1.0 - k4).powf(2.0) * (5.0 * L_A).powf(1.0 / 3.0);
    let f_l_n = f_l / REFERENCE_LUMINANCE;
    let cz = model_gamma();
    let d_rgb = [f_l_n * y_w / rgb_w[0], f_l_n * y_w / rgb_w[1], f_l_n * y_w / rgb_w[2]];
    let rgb_aw = [
        cone_compress_fwd(d_rgb[0] * rgb_w[0]),
        cone_compress_fwd(d_rgb[1] * rgb_w[1]),
        cone_compress_fwd(d_rgb[2] * rgb_w[2]),
    ];
    let c = mul33(&Mat3::diag([CAM_NL_SCALE; 3]), &base).0;
    let a_w = c[0] * rgb_aw[0] + c[1] * rgb_aw[1] + c[2] * rgb_aw[2];
    let a_w_j = cone_compress_fwd(f_l);
    let rgb_to_cam16 = mul33(&mul33(&m16, &rgb_to_xyz), &Mat3::diag([REFERENCE_LUMINANCE; 3]));
    let rgb_to_cam16_c = mul33(&Mat3::diag(d_rgb), &rgb_to_cam16);
    let s = |v: f32| v * 43.0 * SURROUND[2];
    let to_aab = Mat3([c[0] / a_w, c[1] / a_w, c[2] / a_w, s(c[3]), s(c[4]), s(c[5]), s(c[6]), s(c[7]), s(c[8])]);
    JMhParams {
        rgb_to_cam16_c,
        cam16_c_to_rgb: inv33(&rgb_to_cam16_c),
        cone_response_to_aab: to_aab,
        aab_to_cone_response: inv33(&to_aab),
        f_l_n,
        cz,
        inv_cz: 1.0 / cz,
        a_w_j,
        inv_a_w_j: 1.0 / a_w_j,
    }
}

// ------------------------------------------------------------- tonescale

#[derive(Clone, Copy, Debug)]
pub struct ToneScaleParams {
    pub n: f32,
    pub n_r: f32,
    pub g: f32,
    pub t_1: f32,
    pub c_t: f32,
    pub s_2: f32,
    pub u_2: f32,
    pub m_2: f32,
    pub forward_limit: f32,
    pub inverse_limit: f32,
    pub log_peak: f32,
}

pub fn init_tonescale_params(peak_luminance: f32) -> ToneScaleParams {
    let n = peak_luminance;
    let n_r = 100.0f32;
    let g = 1.15f32;
    let c = 0.18f32;
    let c_d = 10.013f32;
    let w_g = 0.14f32;
    let t_1 = 0.04f32;
    let r_hit_min = 128.0f32;
    let r_hit_max = 896.0f32;

    let r_hit = r_hit_min + (r_hit_max - r_hit_min) * ((n / n_r).ln() / (10000.0f32 / 100.0).ln());
    let m_0 = n / n_r;
    let m_1 = 0.5 * (m_0 + (m_0 * (m_0 + 4.0 * t_1)).sqrt());
    let u = ((r_hit / m_1) / ((r_hit / m_1) + 1.0)).powf(g);
    let m = m_1 / u;
    let w_i = (n / 100.0).ln() / 2.0f32.ln();
    let c_t = c_d / n_r * (1.0 + w_i * w_g);
    let g_ip = 0.5 * (c_t + (c_t * (c_t + 4.0 * t_1)).sqrt());
    let g_ipp2 = -(m_1 * (g_ip / m).powf(1.0 / g)) / ((g_ip / m).powf(1.0 / g) - 1.0);
    let w_2 = c / g_ipp2;
    let s_2 = w_2 * m_1 * REFERENCE_LUMINANCE;
    let u_2 = ((r_hit / m_1) / ((r_hit / m_1) + w_2)).powf(g);
    let m_2 = m_1 / u_2;
    let inverse_limit = n / (u_2 * n_r);
    let forward_limit = 8.0 * r_hit;
    let log_peak = (n / n_r).log10();

    ToneScaleParams {
        n,
        n_r,
        g,
        t_1,
        c_t,
        s_2,
        u_2,
        m_2,
        forward_limit,
        inverse_limit,
        log_peak,
    }
}

#[inline]
fn aces_tonescale_fwd(y_in: f32, pt: &ToneScaleParams) -> f32 {
    let f = pt.m_2 * (y_in / (y_in + pt.s_2)).powf(pt.g);
    (f * f / (f + pt.t_1)).max(0.0) * pt.n_r
}

#[inline]
fn tonescale_a_to_j_fwd(a: f32, p: &JMhParams, pt: &ToneScaleParams) -> f32 {
    let y_in = a_to_y(a, p);
    let y_out = aces_tonescale_fwd(y_in, pt);
    y_to_j_abs(y_out, p).copysign(a)
}

// ------------------------------------------------------ chroma compression

#[derive(Clone, Copy, Debug)]
pub struct ChromaCompressParams {
    pub sat: f32,
    pub sat_thr: f32,
    pub compr: f32,
    pub chroma_compress_scale: f32,
}

pub fn init_chroma_compress_params(peak_luminance: f32, ts: &ToneScaleParams) -> ChromaCompressParams {
    let compr = CHROMA_COMPRESS + (CHROMA_COMPRESS * CHROMA_COMPRESS_FACT) * ts.log_peak;
    let sat = (CHROMA_EXPAND - (CHROMA_EXPAND * CHROMA_EXPAND_FACT) * ts.log_peak).max(0.2);
    let sat_thr = CHROMA_EXPAND_THR / ts.n;
    let chroma_compress_scale = (0.03379 * peak_luminance).powf(0.30596) - 0.45135;
    ChromaCompressParams {
        sat,
        sat_thr,
        compr,
        chroma_compress_scale,
    }
}

#[inline]
fn chroma_compress_norm(cos_hr1: f32, sin_hr1: f32, scale: f32) -> f32 {
    let cos_hr2 = 2.0 * cos_hr1 * cos_hr1 - 1.0;
    let sin_hr2 = 2.0 * cos_hr1 * sin_hr1;
    let cos_hr3 = 4.0 * cos_hr1 * cos_hr1 * cos_hr1 - 3.0 * cos_hr1;
    let sin_hr3 = 3.0 * sin_hr1 - 4.0 * sin_hr1 * sin_hr1 * sin_hr1;
    let m = 11.34072 * cos_hr1 + 16.46899 * cos_hr2 + 7.88380 * cos_hr3 + 14.66441 * sin_hr1 - 6.37224 * sin_hr2 + 9.19364 * sin_hr3 + 77.12896;
    m * scale
}

#[inline]
fn toe_fwd(x: f32, limit: f32, k1_in: f32, k2_in: f32) -> f32 {
    if x > limit {
        return x;
    }
    let k2 = k2_in.max(0.001);
    let k1 = (k1_in * k1_in + k2 * k2).sqrt();
    let k3 = (limit + k1) / (limit + k2);
    let minus_b = k3 * x - k1;
    let minus_ac = k2 * k3 * x;
    0.5 * (minus_b + (minus_b * minus_b + 4.0 * minus_ac).sqrt())
}

#[derive(Clone, Copy)]
struct ResolvedShared {
    limit_j_max: f32,
    model_gamma_inv: f32,
    reach_max_m: f32,
}

fn chroma_compress_fwd(jmh: F3, j_ts: f32, mnorm: f32, pr: &ResolvedShared, pc: &ChromaCompressParams) -> F3 {
    let (j, m, h) = (jmh[0], jmh[1], jmh[2]);
    let mut m_cp = m;
    if m != 0.0 {
        let nj = j_ts / pr.limit_j_max;
        let snj = (1.0 - nj).max(0.0);
        let limit = nj.powf(pr.model_gamma_inv) * pr.reach_max_m / mnorm;
        m_cp = m * (j_ts / j).powf(pr.model_gamma_inv);
        m_cp /= mnorm;
        m_cp = limit - toe_fwd(limit - m_cp, limit - 0.001, snj * pc.sat, (nj * nj + pc.sat_thr).sqrt());
        m_cp = toe_fwd(m_cp, limit, nj * pc.compr, snj);
        m_cp *= mnorm;
    }
    [j_ts, m_cp, h]
}

// ------------------------------------------------------------ reach table

pub struct SharedCompressionParams {
    pub limit_j_max: f32,
    pub model_gamma_inv: f32,
    pub reach_m_table: Table1d,
}

fn any_below_zero(rgb: &F3) -> bool {
    rgb[0] < 0.0 || rgb[1] < 0.0 || rgb[2] < 0.0
}

fn make_reach_m_table(params: &JMhParams, limit_j_max: f32) -> Table1d {
    let mut t = [0.0f32; TABLE_TOTAL];
    for i in 0..TABLE_NOMINAL {
        let hue = base_hue_for_position(i);
        let search_range = 50.0f32;
        let search_maximum = 1300.0f32;
        let mut low = 0.0f32;
        let mut high = low + search_range;
        let mut outside = false;
        while !outside && high < search_maximum {
            let rgb = jmh_to_rgb([limit_j_max, high, hue], params);
            outside = any_below_zero(&rgb);
            if !outside {
                low = high;
                high += search_range;
            }
        }
        while high - low > 1e-2 {
            let sample_m = (high + low) / 2.0;
            let rgb = jmh_to_rgb([limit_j_max, sample_m, hue], params);
            if any_below_zero(&rgb) {
                high = sample_m;
            } else {
                low = sample_m;
            }
        }
        t[i + TABLE_BASE] = high;
    }
    t[LOWER_WRAP] = t[LAST_NOMINAL];
    t[UPPER_WRAP] = t[FIRST_NOMINAL];
    t[UPPER_WRAP + 1] = t[FIRST_NOMINAL + 1];
    t
}

pub fn init_shared_compression_params(peak_luminance: f32, input: &JMhParams, reach: &JMhParams) -> SharedCompressionParams {
    let limit_j_max = y_to_j(peak_luminance, input);
    SharedCompressionParams {
        limit_j_max,
        model_gamma_inv: 1.0 / model_gamma(),
        reach_m_table: make_reach_m_table(reach, limit_j_max),
    }
}

#[inline]
fn reach_m_from_table(h: f32, rt: &Table1d) -> f32 {
    let base = hue_position_in_uniform_table(h);
    let t = h - base as f32;
    let i_lo = base + FIRST_NOMINAL;
    lerpf(rt[i_lo], rt[i_lo + 1], t)
}

fn resolve_shared(hue: f32, p: &SharedCompressionParams) -> ResolvedShared {
    ResolvedShared {
        limit_j_max: p.limit_j_max,
        model_gamma_inv: p.model_gamma_inv,
        reach_max_m: reach_m_from_table(hue, &p.reach_m_table),
    }
}

// ------------------------------------------------------- gamut compression

pub struct GamutCompressParams {
    pub mid_j: f32,
    pub focus_dist: f32,
    pub lower_hull_gamma_inv: f32,
    pub hue_linearity_search_range: [i32; 2],
    pub hue_table: Table1d,
    pub gamut_cusp_table: Table3d,
}

fn generate_unit_cube_cusp_corners(corner: usize) -> F3 {
    [
        (((corner + 1) % CUSP_CORNER_COUNT) < 3) as u32 as f32,
        (((corner + 5) % CUSP_CORNER_COUNT) < 3) as u32 as f32,
        (((corner + 3) % CUSP_CORNER_COUNT) < 3) as u32 as f32,
    ]
}

fn scale3(s: f32, v: F3) -> F3 {
    [s * v[0], s * v[1], s * v[2]]
}

fn build_limiting_cusp_corners_tables(
    rgb_corners: &mut [F3; TOTAL_CORNER_COUNT],
    jmh_corners: &mut [F3; TOTAL_CORNER_COUNT],
    params: &JMhParams,
    peak_luminance: f32,
) {
    let mut temp_rgb = [[0.0f32; 3]; CUSP_CORNER_COUNT];
    let mut temp_jmh = [[0.0f32; 3]; CUSP_CORNER_COUNT];
    let mut min_index = 0;
    for i in 0..CUSP_CORNER_COUNT {
        temp_rgb[i] = scale3(peak_luminance / REFERENCE_LUMINANCE, generate_unit_cube_cusp_corners(i));
        temp_jmh[i] = rgb_to_jmh(temp_rgb[i], params);
        if temp_jmh[i][2] < temp_jmh[min_index][2] {
            min_index = i;
        }
    }
    for i in 0..CUSP_CORNER_COUNT {
        rgb_corners[i + 1] = temp_rgb[(i + min_index) % CUSP_CORNER_COUNT];
        jmh_corners[i + 1] = temp_jmh[(i + min_index) % CUSP_CORNER_COUNT];
    }
    rgb_corners[0] = rgb_corners[CUSP_CORNER_COUNT];
    rgb_corners[CUSP_CORNER_COUNT + 1] = rgb_corners[1];
    jmh_corners[0] = jmh_corners[CUSP_CORNER_COUNT];
    jmh_corners[CUSP_CORNER_COUNT + 1] = jmh_corners[1];
    jmh_corners[0][2] -= HUE_LIMIT;
    jmh_corners[CUSP_CORNER_COUNT + 1][2] += HUE_LIMIT;
}

fn find_reach_corners_table(jmh_corners: &mut [F3; TOTAL_CORNER_COUNT], params: &JMhParams, limit_j: f32, maximum_source: f32) {
    let mut temp = [[0.0f32; 3]; CUSP_CORNER_COUNT];
    let limit_a = j_to_achromatic_n(limit_j, params.inv_cz);
    let mut min_index = 0;
    for i in 0..CUSP_CORNER_COUNT {
        let rgb_vector = generate_unit_cube_cusp_corners(i);
        let mut lower = 0.0f32;
        let mut upper = maximum_source;
        while upper - lower > REACH_CUSP_TOLERANCE {
            let test = (lower + upper) / 2.0;
            let a = rgb_to_aab(scale3(test, rgb_vector), params)[0];
            if a < limit_a {
                lower = test;
            } else {
                upper = test;
            }
            if a == limit_a {
                break;
            }
        }
        temp[i] = rgb_to_jmh(scale3(upper, rgb_vector), params);
        if temp[i][2] < temp[min_index][2] {
            min_index = i;
        }
    }
    for i in 0..CUSP_CORNER_COUNT {
        jmh_corners[i + 1] = temp[(i + min_index) % CUSP_CORNER_COUNT];
    }
    jmh_corners[0] = jmh_corners[CUSP_CORNER_COUNT];
    jmh_corners[CUSP_CORNER_COUNT + 1] = jmh_corners[1];
    jmh_corners[0][2] -= HUE_LIMIT;
    jmh_corners[CUSP_CORNER_COUNT + 1][2] += HUE_LIMIT;
}

fn extract_sorted_cube_hues(sorted: &mut [f32; MAX_SORTED_CORNERS], reach: &[F3; TOTAL_CORNER_COUNT], display: &[F3; TOTAL_CORNER_COUNT]) -> usize {
    let mut idx = 0;
    let mut ri = 1;
    let mut di = 1;
    while ri < CUSP_CORNER_COUNT + 1 || di < CUSP_CORNER_COUNT + 1 {
        let rh = reach[ri][2];
        let dh = display[di][2];
        if rh == dh {
            sorted[idx] = rh;
            ri += 1;
            di += 1;
        } else if rh < dh {
            sorted[idx] = rh;
            ri += 1;
        } else {
            sorted[idx] = dh;
            di += 1;
        }
        idx += 1;
    }
    idx
}

fn build_hue_sample_interval(samples: usize, lower: f32, upper: f32, hue_table: &mut Table1d, base: usize) {
    let delta = (upper - lower) / samples as f32;
    for i in 0..samples {
        hue_table[base + i] = lower + i as f32 * delta;
    }
}

fn build_hue_table(hue_table: &mut Table1d, sorted: &[f32; MAX_SORTED_CORNERS], unique: usize) {
    let ideal_spacing = TABLE_NOMINAL as f32 / HUE_LIMIT;
    let mut samples_count = [0usize; 2 * CUSP_CORNER_COUNT + 2];
    let mut last_idx = usize::MAX;
    let mut min_index = if sorted[0] == 0.0 { 0 } else { 1 };
    for hue_idx in 0..unique {
        let mut nominal_idx = ((sorted[hue_idx] * ideal_spacing).round() as usize).max(min_index).min(TABLE_NOMINAL - 1);
        if last_idx == nominal_idx {
            if hue_idx > 1 && samples_count[hue_idx - 2] != samples_count[hue_idx - 1] - 1 {
                samples_count[hue_idx - 1] -= 1;
            } else {
                nominal_idx += 1;
            }
        }
        samples_count[hue_idx] = nominal_idx.min(TABLE_NOMINAL - 1);
        last_idx = nominal_idx;
        min_index = nominal_idx;
    }

    let mut total = 0usize;
    let mut i = 0usize;
    build_hue_sample_interval(samples_count[i], 0.0, sorted[i], hue_table, total + 1);
    total += samples_count[i];
    i += 1;
    while i != unique {
        let samples = samples_count[i] - samples_count[i - 1];
        build_hue_sample_interval(samples, sorted[i - 1], sorted[i], hue_table, total + 1);
        total += samples;
        i += 1;
    }
    build_hue_sample_interval(TABLE_NOMINAL - total, sorted[i - 1], HUE_LIMIT, hue_table, total + 1);

    hue_table[LOWER_WRAP] = hue_table[LAST_NOMINAL] - HUE_LIMIT;
    hue_table[UPPER_WRAP] = hue_table[FIRST_NOMINAL] + HUE_LIMIT;
    hue_table[UPPER_WRAP + 1] = hue_table[FIRST_NOMINAL + 1] + HUE_LIMIT;
}

fn find_display_cusp_for_hue(
    hue: f32,
    rgb_corners: &[F3; TOTAL_CORNER_COUNT],
    jmh_corners: &[F3; TOTAL_CORNER_COUNT],
    params: &JMhParams,
    previous: &mut [f32; 2],
) -> [f32; 2] {
    let mut upper_corner = 1;
    for i in 1..TOTAL_CORNER_COUNT {
        if jmh_corners[i][2] > hue {
            upper_corner = i;
            break;
        }
    }
    let lower_corner = upper_corner - 1;
    if jmh_corners[lower_corner][2] == hue {
        return [jmh_corners[lower_corner][0], jmh_corners[lower_corner][1]];
    }
    let cusp_lower = rgb_corners[lower_corner];
    let cusp_upper = rgb_corners[upper_corner];
    let mut lower_t = if upper_corner as f32 == previous[0] { previous[1] } else { 0.0 };
    let mut upper_t = 1.0f32;
    while upper_t - lower_t > DISPLAY_CUSP_TOLERANCE {
        let sample_t = (lower_t + upper_t) / 2.0;
        let sample = lerp3(&cusp_lower, &cusp_upper, sample_t);
        let jmh = rgb_to_jmh(sample, params);
        if jmh[2] < jmh_corners[lower_corner][2] {
            upper_t = sample_t;
        } else if jmh[2] >= jmh_corners[upper_corner][2] {
            lower_t = sample_t;
        } else if jmh[2] > hue {
            upper_t = sample_t;
        } else {
            lower_t = sample_t;
        }
    }
    let sample_t = (lower_t + upper_t) / 2.0;
    let sample = lerp3(&cusp_lower, &cusp_upper, sample_t);
    let jmh = rgb_to_jmh(sample, params);
    previous[0] = upper_corner as f32;
    previous[1] = sample_t;
    [jmh[0], jmh[1]]
}

fn build_cusp_table(
    hue_table: &Table1d,
    rgb_corners: &[F3; TOTAL_CORNER_COUNT],
    jmh_corners: &[F3; TOTAL_CORNER_COUNT],
    params: &JMhParams,
) -> Table3d {
    let mut previous = [0.0f32; 2];
    let mut out = [[0.0f32; 3]; TABLE_TOTAL];
    for i in FIRST_NOMINAL..UPPER_WRAP {
        let hue = hue_table[i];
        let jm = find_display_cusp_for_hue(hue, rgb_corners, jmh_corners, params, &mut previous);
        out[i][0] = jm[0];
        out[i][1] = jm[1] * (1.0 + SMOOTH_M * SMOOTH_CUSPS);
        out[i][2] = hue;
    }
    out[LOWER_WRAP][0] = out[LAST_NOMINAL][0];
    out[LOWER_WRAP][1] = out[LAST_NOMINAL][1];
    out[LOWER_WRAP][2] = hue_table[LOWER_WRAP];
    out[UPPER_WRAP][0] = out[FIRST_NOMINAL][0];
    out[UPPER_WRAP][1] = out[FIRST_NOMINAL][1];
    out[UPPER_WRAP][2] = hue_table[UPPER_WRAP];
    out[UPPER_WRAP + 1][0] = out[FIRST_NOMINAL + 1][0];
    out[UPPER_WRAP + 1][1] = out[FIRST_NOMINAL + 1][1];
    out[UPPER_WRAP + 1][2] = hue_table[UPPER_WRAP + 1];
    out
}

fn make_uniform_hue_gamut_table(
    reach_params: &JMhParams,
    params: &JMhParams,
    peak_luminance: f32,
    forward_limit: f32,
    sp: &SharedCompressionParams,
    hue_table: &mut Table1d,
) -> Table3d {
    let mut reach_jmh = [[0.0f32; 3]; TOTAL_CORNER_COUNT];
    let mut lim_rgb = [[0.0f32; 3]; TOTAL_CORNER_COUNT];
    let mut lim_jmh = [[0.0f32; 3]; TOTAL_CORNER_COUNT];
    let mut sorted = [0.0f32; MAX_SORTED_CORNERS];
    find_reach_corners_table(&mut reach_jmh, reach_params, sp.limit_j_max, forward_limit);
    build_limiting_cusp_corners_tables(&mut lim_rgb, &mut lim_jmh, params, peak_luminance);
    let unique = extract_sorted_cube_hues(&mut sorted, &reach_jmh, &lim_jmh);
    build_hue_table(hue_table, &sorted, unique);
    build_cusp_table(hue_table, &lim_rgb, &lim_jmh, params)
}

#[inline]
fn outside_hull(rgb: &F3, max_val: f32) -> bool {
    rgb[0] > max_val || rgb[1] > max_val || rgb[2] > max_val
}

#[inline]
fn get_focus_gain(j: f32, analytical_threshold: f32, limit_j_max: f32, focus_dist: f32) -> f32 {
    let mut gain = limit_j_max * focus_dist;
    if j > analytical_threshold {
        let mut adj = ((limit_j_max - analytical_threshold) / (limit_j_max - j).max(0.0001)).log10();
        adj = adj * adj + 1.0;
        gain *= adj;
    }
    gain
}

#[inline]
fn solve_j_intersect(j: f32, m: f32, focus_j: f32, max_j: f32, slope_gain: f32) -> f32 {
    let m_scaled = m / slope_gain;
    let a = m_scaled / focus_j;
    if j < focus_j {
        let b = 1.0 - m_scaled;
        let c = -j;
        let det = b * b - 4.0 * a * c;
        let root = det.sqrt();
        -2.0 * c / (b + root)
    } else {
        let b = -(1.0 + m_scaled + max_j * a);
        let c = max_j * m_scaled + j;
        let det = b * b - 4.0 * a * c;
        let root = det.sqrt();
        -2.0 * c / (b - root)
    }
}

#[inline]
fn smin_scaled(a: f32, b: f32, scale_reference: f32) -> f32 {
    let s_scaled = SMOOTH_CUSPS * scale_reference;
    let h = (s_scaled - (a - b).abs()).max(0.0) / s_scaled;
    a.min(b) - h * h * h * s_scaled * (1.0 / 6.0)
}

#[inline]
fn compute_compression_vector_slope(intersect_j: f32, focus_j: f32, limit_j_max: f32, slope_gain: f32) -> f32 {
    let direction_scaler = if intersect_j < focus_j { intersect_j } else { limit_j_max - intersect_j };
    direction_scaler * (intersect_j - focus_j) / (focus_j * slope_gain)
}

#[inline]
fn estimate_line_and_boundary_intersection_m(
    j_axis_intersect: f32,
    slope: f32,
    inv_gamma: f32,
    j_max: f32,
    m_max: f32,
    j_intersection_reference: f32,
) -> f32 {
    let normalised_j = j_axis_intersect / j_intersection_reference;
    let shifted = j_intersection_reference * normalised_j.powf(inv_gamma);
    shifted * m_max / (j_max - slope * m_max)
}

fn find_gamut_boundary_intersection(
    jm_cusp: [f32; 2],
    j_max: f32,
    gamma_top_inv: f32,
    gamma_bottom_inv: f32,
    j_intersect_source: f32,
    slope: f32,
    j_intersect_cusp: f32,
) -> f32 {
    let m_lower = estimate_line_and_boundary_intersection_m(j_intersect_source, slope, gamma_bottom_inv, jm_cusp[0], jm_cusp[1], j_intersect_cusp);
    let f_j_intersect_cusp = j_max - j_intersect_cusp;
    let f_j_intersect_source = j_max - j_intersect_source;
    let f_jm_cusp_j = j_max - jm_cusp[0];
    let m_upper = estimate_line_and_boundary_intersection_m(f_j_intersect_source, -slope, gamma_top_inv, f_jm_cusp_j, jm_cusp[1], f_j_intersect_cusp);
    smin_scaled(m_lower, m_upper, jm_cusp[1])
}

#[inline]
fn remap_m_fwd(m: f32, gamut_boundary_m: f32, reach_boundary_m: f32) -> f32 {
    let boundary_ratio = gamut_boundary_m / reach_boundary_m;
    let proportion = boundary_ratio.max(COMPRESSION_THRESHOLD);
    let threshold = proportion * gamut_boundary_m;
    if m <= threshold || proportion >= 1.0 {
        return m;
    }
    let m_offset = m - threshold;
    let gamut_offset = gamut_boundary_m - threshold;
    let reach_offset = reach_boundary_m - threshold;
    let scale = reach_offset / ((reach_offset / gamut_offset) - 1.0);
    let nd = m_offset / scale;
    threshold + scale * nd / (1.0 + nd)
}

struct HueDependantGamutParams {
    gamma_bottom_inv: f32,
    jm_cusp: [f32; 2],
    gamma_top_inv: f32,
    focus_j: f32,
    analytical_threshold: f32,
}

#[inline]
fn compute_focus_j(cusp_j: f32, mid_j: f32, limit_j_max: f32) -> f32 {
    lerpf(cusp_j, mid_j, (CUSP_MID_BLEND - (cusp_j / limit_j_max)).min(1.0))
}

fn lookup_hue_interval(h: f32, hues: &Table1d, range: [i32; 2]) -> usize {
    let mut i = FIRST_NOMINAL + hue_position_in_uniform_table(h);
    let mut i_lo = (i as i32 + range[0]).max(LOWER_WRAP as i32) as usize;
    let mut i_hi = (i as i32 + range[1]).min(UPPER_WRAP as i32) as usize;
    while i_lo + 1 < i_hi {
        if h > hues[i] {
            i_lo = i;
        } else {
            i_hi = i;
        }
        i = (i_lo + i_hi) / 2;
    }
    i_hi.max(1)
}

fn init_hue_dependant_params(hue: f32, sr: &ResolvedShared, p: &GamutCompressParams) -> HueDependantGamutParams {
    let i_hi = lookup_hue_interval(hue, &p.hue_table, p.hue_linearity_search_range);
    let t = (hue - p.hue_table[i_hi - 1]) / (p.hue_table[i_hi] - p.hue_table[i_hi - 1]);
    let cusp = lerp3(&p.gamut_cusp_table[i_hi - 1], &p.gamut_cusp_table[i_hi], t);
    let jm_cusp = [cusp[0], cusp[1]];
    HueDependantGamutParams {
        gamma_bottom_inv: p.lower_hull_gamma_inv,
        jm_cusp,
        gamma_top_inv: cusp[2],
        focus_j: compute_focus_j(jm_cusp[0], p.mid_j, sr.limit_j_max),
        analytical_threshold: lerpf(jm_cusp[0], sr.limit_j_max, FOCUS_GAIN_BLEND),
    }
}

fn compress_gamut_fwd(jmh: F3, jx: f32, sr: &ResolvedShared, p: &GamutCompressParams, hdp: &HueDependantGamutParams) -> F3 {
    let (j, m, h) = (jmh[0], jmh[1], jmh[2]);
    let slope_gain = get_focus_gain(jx, hdp.analytical_threshold, sr.limit_j_max, p.focus_dist);
    let j_intersect_source = solve_j_intersect(j, m, hdp.focus_j, sr.limit_j_max, slope_gain);
    let gamut_slope = compute_compression_vector_slope(j_intersect_source, hdp.focus_j, sr.limit_j_max, slope_gain);
    let j_intersect_cusp = solve_j_intersect(hdp.jm_cusp[0], hdp.jm_cusp[1], hdp.focus_j, sr.limit_j_max, slope_gain);
    let gamut_boundary_m = find_gamut_boundary_intersection(
        hdp.jm_cusp,
        sr.limit_j_max,
        hdp.gamma_top_inv,
        hdp.gamma_bottom_inv,
        j_intersect_source,
        gamut_slope,
        j_intersect_cusp,
    );
    if gamut_boundary_m <= 0.0 {
        return [j, 0.0, h];
    }
    let reach_boundary_m = estimate_line_and_boundary_intersection_m(
        j_intersect_source,
        gamut_slope,
        sr.model_gamma_inv,
        sr.limit_j_max,
        sr.reach_max_m,
        sr.limit_j_max,
    );
    let remapped_m = remap_m_fwd(m, gamut_boundary_m, reach_boundary_m);
    [j_intersect_source + remapped_m * gamut_slope, remapped_m, h]
}

fn gamut_compress_fwd(jmh: F3, sr: &ResolvedShared, p: &GamutCompressParams) -> F3 {
    let (j, m, h) = (jmh[0], jmh[1], jmh[2]);
    if j <= 0.0 {
        return [0.0, 0.0, h];
    }
    if m <= 0.0 || j > sr.limit_j_max {
        return [j, 0.0, h];
    }
    let hdp = init_hue_dependant_params(h, sr, p);
    compress_gamut_fwd(jmh, j, sr, p, &hdp)
}

// ---- upper hull gamma fitting (table build) ----

const GAMMA_TEST_COUNT: usize = 5;

#[derive(Clone, Copy)]
struct TestData {
    test_jmh: F3,
    j_intersect_source: f32,
    slope: f32,
    j_intersect_cusp: f32,
}

fn generate_gamma_test_data(jm_cusp: [f32; 2], hue: f32, limit_j_max: f32, mid_j: f32, focus_dist: f32) -> [TestData; GAMMA_TEST_COUNT] {
    let positions = [0.01f32, 0.1, 0.5, 0.8, 0.99];
    let analytical_threshold = lerpf(jm_cusp[0], limit_j_max, FOCUS_GAIN_BLEND);
    let focus_j = compute_focus_j(jm_cusp[0], mid_j, limit_j_max);
    let mut out = [TestData {
        test_jmh: [0.0; 3],
        j_intersect_source: 0.0,
        slope: 0.0,
        j_intersect_cusp: 0.0,
    }; GAMMA_TEST_COUNT];
    for (k, pos) in positions.iter().enumerate() {
        let test_j = lerpf(jm_cusp[0], limit_j_max, *pos);
        let slope_gain = get_focus_gain(test_j, analytical_threshold, limit_j_max, focus_dist);
        let j_intersect_source = solve_j_intersect(test_j, jm_cusp[1], focus_j, limit_j_max, slope_gain);
        out[k] = TestData {
            test_jmh: [test_j, jm_cusp[1], hue],
            j_intersect_source,
            slope: compute_compression_vector_slope(j_intersect_source, focus_j, limit_j_max, slope_gain),
            j_intersect_cusp: solve_j_intersect(jm_cusp[0], jm_cusp[1], focus_j, limit_j_max, slope_gain),
        };
    }
    out
}

fn evaluate_gamma_fit(
    jm_cusp: [f32; 2],
    data: &[TestData; GAMMA_TEST_COUNT],
    top_gamma_inv: f32,
    peak_luminance: f32,
    limit_j_max: f32,
    lower_hull_gamma_inv: f32,
    limit_params: &JMhParams,
) -> bool {
    let luminance_limit = peak_luminance / REFERENCE_LUMINANCE;
    for td in data {
        let approx_m = find_gamut_boundary_intersection(
            jm_cusp,
            limit_j_max,
            top_gamma_inv,
            lower_hull_gamma_inv,
            td.j_intersect_source,
            td.slope,
            td.j_intersect_cusp,
        );
        let approx_j = td.j_intersect_source + td.slope * approx_m;
        let rgb = jmh_to_rgb([approx_j, approx_m, td.test_jmh[2]], limit_params);
        if !outside_hull(&rgb, luminance_limit) {
            return false;
        }
    }
    true
}

fn make_upper_hull_gamma(
    hue_table: &Table1d,
    cusp_table: &mut Table3d,
    peak_luminance: f32,
    limit_j_max: f32,
    mid_j: f32,
    focus_dist: f32,
    lower_hull_gamma_inv: f32,
    limit_params: &JMhParams,
) {
    for i in FIRST_NOMINAL..UPPER_WRAP {
        let hue = hue_table[i];
        let jm_cusp = [cusp_table[i][0], cusp_table[i][1]];
        let data = generate_gamma_test_data(jm_cusp, hue, limit_j_max, mid_j, focus_dist);
        let fit = |gamma: f32| {
            evaluate_gamma_fit(
                jm_cusp,
                &data,
                1.0 / gamma,
                peak_luminance,
                limit_j_max,
                lower_hull_gamma_inv,
                limit_params,
            )
        };

        let mut low = GAMMA_MINIMUM;
        let mut high = low + GAMMA_SEARCH_STEP;
        let mut outside = false;
        while !outside && high < GAMMA_MAXIMUM {
            if !fit(high) {
                low = high;
                high += GAMMA_SEARCH_STEP;
            } else {
                outside = true;
            }
        }
        while high - low > GAMMA_ACCURACY {
            let test = (high + low) / 2.0;
            if fit(test) {
                high = test;
            } else {
                low = test;
            }
        }
        cusp_table[i][2] = 1.0 / high;
    }
    cusp_table[LOWER_WRAP][2] = cusp_table[LAST_NOMINAL][2];
    cusp_table[UPPER_WRAP][2] = cusp_table[FIRST_NOMINAL][2];
    cusp_table[UPPER_WRAP + 1][2] = cusp_table[FIRST_NOMINAL + 1][2];
}

fn determine_hue_linearity_search_range(cusp_table: &Table3d) -> [i32; 2] {
    let lower_padding = 0i32;
    let upper_padding = 1i32;
    let mut range = [lower_padding, upper_padding];
    for i in FIRST_NOMINAL..UPPER_WRAP {
        let pos = FIRST_NOMINAL + hue_position_in_uniform_table(cusp_table[i][2]);
        let delta = i as i32 - pos as i32;
        range[0] = range[0].min(delta + lower_padding);
        range[1] = range[1].max(delta + upper_padding);
    }
    range
}

pub fn init_gamut_compress_params(
    peak_luminance: f32,
    input: &JMhParams,
    limit: &JMhParams,
    ts: &ToneScaleParams,
    sh: &SharedCompressionParams,
    reach: &JMhParams,
) -> GamutCompressParams {
    let mid_j = y_to_j(ts.c_t * REFERENCE_LUMINANCE, input);
    let focus_dist = FOCUS_DISTANCE + FOCUS_DISTANCE * FOCUS_DISTANCE_SCALING * ts.log_peak;
    let lower_hull_gamma_inv = 1.0 / (1.14 + 0.07 * ts.log_peak);
    let mut hue_table = [0.0f32; TABLE_TOTAL];
    let mut cusp_table = make_uniform_hue_gamut_table(reach, limit, peak_luminance, ts.forward_limit, sh, &mut hue_table);
    let range = determine_hue_linearity_search_range(&cusp_table);
    make_upper_hull_gamma(
        &hue_table,
        &mut cusp_table,
        peak_luminance,
        sh.limit_j_max,
        mid_j,
        focus_dist,
        lower_hull_gamma_inv,
        limit,
    );
    GamutCompressParams {
        mid_j,
        focus_dist,
        lower_hull_gamma_inv,
        hue_linearity_search_range: range,
        hue_table,
        gamut_cusp_table: cusp_table,
    }
}

// ------------------------------------------------------------ transform

/// A fully initialised ACES 2.0 output transform.
pub struct Aces2OutputTransform {
    pub peak_luminance: f32,
    pub limiting_primaries: Primaries,
    pub p_in: JMhParams,
    pub p_out: JMhParams,
    pub ts: ToneScaleParams,
    pub shared: SharedCompressionParams,
    pub chroma: ChromaCompressParams,
    pub gamut: GamutCompressParams,
    pub ap0_to_ap1: Mat3,
    pub ap1_to_ap0: Mat3,
    pub upper_bound: f32,
}

impl Aces2OutputTransform {
    /// Build the transform for a display with `peak_luminance` nits and the
    /// given limiting primaries (Rec.709 for SDR sRGB, P3-D65 for P3).
    pub fn new(peak_luminance: f32, limiting_primaries: Primaries) -> Self {
        let p_in = init_jmh_params(&Primaries::AP0);
        let p_out = init_jmh_params(&limiting_primaries);
        let ts = init_tonescale_params(peak_luminance);
        let reach = init_jmh_params(&Primaries::AP1);
        let shared = init_shared_compression_params(peak_luminance, &p_in, &reach);
        let chroma = init_chroma_compress_params(peak_luminance, &ts);
        let gamut = init_gamut_compress_params(peak_luminance, &p_in, &p_out, &ts, &shared, &reach);
        // as OCIO's builtin: matrices from the decimal chromaticities, in doubles
        let ap0_to_ap1 = conversion64(&AP0_XY, &AP1_XY);
        let ap1_to_ap0 = conversion64(&AP1_XY, &AP0_XY);
        let upper_bound = 8.0 * (128.0 + 768.0 * ((peak_luminance / 100.0).ln() / (10000.0f32 / 100.0).ln()));
        Self {
            peak_luminance,
            limiting_primaries,
            p_in,
            p_out,
            ts,
            shared,
            chroma,
            gamut,
            ap0_to_ap1,
            ap1_to_ap0,
            upper_bound,
        }
    }

    /// Display white in linear output units (1.0 for SDR 100 nit).
    pub fn normalized_peak(&self) -> f32 {
        self.peak_luminance / 100.0
    }

    /// Core display rendering: AP0 linear → limiting-primaries linear.
    pub fn render(&self, rgb_ap0: F3) -> F3 {
        let aab = rgb_to_aab(rgb_ap0, &self.p_in);
        let jmh = aab_to_jmh(aab, &self.p_in);
        let rp = resolve_shared(jmh[2], &self.shared);
        let h_rad = to_radians(jmh[2]);
        let cos_hr1 = h_rad.cos();
        let sin_hr1 = h_rad.sin();
        let mnorm = chroma_compress_norm(cos_hr1, sin_hr1, self.chroma.chroma_compress_scale);
        let j_ts = tonescale_a_to_j_fwd(aab[0], &self.p_in, &self.ts);
        let tonemapped = chroma_compress_fwd(jmh, j_ts, mnorm, &rp, &self.chroma);
        let compressed = gamut_compress_fwd(tonemapped, &rp, &self.gamut);
        let aab_out = jmh_to_aab_trig(compressed, cos_hr1, sin_hr1, &self.p_out);
        aab_to_rgb(aab_out, &self.p_out)
    }

    /// Full OCIO builtin chain: AP1 clamp, display rendering, post clamp.
    /// Output is linear in the limiting primaries, 0..=normalized_peak.
    pub fn apply(&self, rgb_ap0: F3) -> F3 {
        let ap1 = self.ap0_to_ap1.mul_vec(rgb_ap0);
        // (not `clamp`, which lets a NaN through: `max` takes it for black, as the viewer's shader does)
        let ap1 = ap1.map(|v| v.max(0.0).min(self.upper_bound));
        let ap0 = self.ap1_to_ap0.mul_vec(ap1);
        let out = self.render(ap0);
        let peak = self.normalized_peak();
        [out[0].clamp(0.0, peak), out[1].clamp(0.0, peak), out[2].clamp(0.0, peak)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pixel_that_is_not_a_number_is_black() {
        // As the viewer's shader draws it, whose clamp gives 0; it came out white.
        for t in [
            Aces2OutputTransform::new(100.0, Primaries::REC709),
            Aces2OutputTransform::new(1000.0, Primaries::REC2020),
        ] {
            for c in 0..3 {
                let mut v = [0.5; 3];
                v[c] = f32::NAN;
                assert_eq!(t.apply(v), [0.0; 3], "channel {c}");
            }
            assert_eq!(t.apply([f32::NAN; 3]), [0.0; 3]);
        }
    }

    #[test]
    fn sdr_grey_and_white() {
        let t = Aces2OutputTransform::new(100.0, Primaries::REC709);
        let grey = t.apply([0.18, 0.18, 0.18]);
        // 18% grey lands at ~10 nits = 0.10 on a 100 nit display.
        assert!((grey[1] - 0.10).abs() < 0.015, "grey = {grey:?}");
        assert!((grey[0] - grey[1]).abs() < 2e-3 && (grey[2] - grey[1]).abs() < 2e-3);
        let white = t.apply([1.0, 1.0, 1.0]);
        // ACES 2.0 maps scene white (1.0) to ~45.8 nits on a 100 nit display.
        assert!((white[1] - 0.458).abs() < 0.01, "white = {white:?}");
        let bright = t.apply([16.0, 16.0, 16.0]);
        assert!(bright[1] > 0.9, "bright = {bright:?}");
        let black = t.apply([0.0, 0.0, 0.0]);
        assert!(black[1].abs() < 1e-4);
        // Monotonic in exposure.
        let mut last = 0.0;
        for i in 0..40 {
            let v = 2f32.powf(i as f32 * 0.5 - 10.0);
            let o = t.apply([v, v, v])[1];
            assert!(o >= last - 1e-6, "non-monotonic at {v}");
            last = o;
        }
    }

    #[test]
    fn saturated_red_stays_in_gamut() {
        let t = Aces2OutputTransform::new(100.0, Primaries::REC709);
        // A very saturated AP0 red must map inside [0, 1] without NaNs.
        let o = t.apply([2.0, 0.0, 0.0]);
        assert!(o.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0), "{o:?}");
        assert!(o[0] > o[1] && o[0] > o[2]);
    }
}
