// OCIO fixed functions on the GPU: `ocio_fixed(style, p, v)` with the parameter block at OP[p..].
// The block and the style ids come from `fixed::pack`; `fixed_impl.rs` has the f32 mirror of every
// function here, statement for statement. Keep the two in step.
// Ported from OpenColorIO 2.6 (ops/fixedfunction), BSD-3-Clause, Copyright Contributors to the
// OpenColorIO Project.

const FF_CAM_NL_OFFSET: f32 = 27.13;
const FF_PI: f32 = 3.14159265358979;
const FF_LOG10_2: f32 = 0.301029996;

// ACES 2.0 block offsets (fixed_impl.rs)
const FF_A2_IN_CAM: u32 = 0u;
const FF_A2_IN_AAB: u32 = 9u;
const FF_A2_OUT_CONE: u32 = 18u;
const FF_A2_OUT_RGB: u32 = 27u;
const FF_A2_CZ: u32 = 36u;
const FF_A2_INV_CZ: u32 = 37u;
const FF_A2_A_W_J: u32 = 38u;
const FF_A2_INV_A_W_J: u32 = 39u;
const FF_A2_F_L_N: u32 = 40u;
const FF_A2_M2: u32 = 41u;
const FF_A2_S2: u32 = 42u;
const FF_A2_G: u32 = 43u;
const FF_A2_T1: u32 = 44u;
const FF_A2_INV_LIMIT: u32 = 45u;
const FF_A2_N_R: u32 = 46u;
const FF_A2_SAT: u32 = 47u;
const FF_A2_SAT_THR: u32 = 48u;
const FF_A2_COMPR: u32 = 49u;
const FF_A2_CC_SCALE: u32 = 50u;
const FF_A2_LJM: u32 = 51u;
const FF_A2_MGI: u32 = 52u;
const FF_A2_MID_J: u32 = 53u;
const FF_A2_FOCUS_DIST: u32 = 54u;
const FF_A2_LOWER_GI: u32 = 55u;
const FF_A2_RANGE0: u32 = 56u;
const FF_A2_RANGE1: u32 = 57u;
const FF_A2_TAB: u32 = 60u;
const FF_A2_REACH: u32 = 1512u;

// the 3x3 matrix at OP[k..k+9] (row-major) times v
fn ff_mul(k: u32, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(OP[k] * v.x + OP[k + 1u] * v.y + OP[k + 2u] * v.z,
                     OP[k + 3u] * v.x + OP[k + 4u] * v.y + OP[k + 5u] * v.z,
                     OP[k + 6u] * v.x + OP[k + 7u] * v.y + OP[k + 8u] * v.z);
}

// magnitude of m with the sign bit of s
fn ff_copysign(m: f32, s: f32) -> f32 {
    return bitcast<f32>((bitcast<u32>(m) & 0x7fffffffu) | (bitcast<u32>(s) & 0x80000000u));
}

// ---- ACES 1.x

fn ff_sat_weight(r: f32, g: f32, b: f32, noise: f32) -> f32 {
    let mn = min(r, min(g, b));
    let mx = max(r, max(g, b));
    return (max(mx, 1e-10) - max(mn, 1e-10)) / max(mx, noise);
}

// quadratic B-spline basis for knot interval j
fn ff_hue_coefs(j: i32) -> vec4<f32> {
    switch j {
        case 0: { return vec4<f32>(0.25, 0.0, 0.0, 0.0); }
        case 1: { return vec4<f32>(-0.75, 0.75, 0.75, 0.25); }
        case 2: { return vec4<f32>(0.75, -1.5, 0.0, 1.0); }
        default: { return vec4<f32>(-0.25, 0.75, -0.75, 0.25); }
    }
}

fn ff_hue_weight(r: f32, g: f32, b: f32, inv_width: f32) -> f32 {
    let a = 2.0 * r - (g + b);
    let bb = 1.7320508075688772 * (g - b);
    let hue = atan2(bb, a);
    let knot = hue * inv_width + 2.0;
    let j = i32(knot);
    var f_h = 0.0;
    if (j >= 0 && j < 4) {
        let t = knot - f32(j);
        let c = ff_hue_coefs(j);
        f_h = c.w + t * (c.z + t * (c.y + t * c.x));
    }
    return f_h;
}

fn ff_redmod(p: u32, v: vec3<f32>, inv: bool) -> vec3<f32> {
    let oms = OP[p];
    let pivot = OP[p + 1u];
    var red = v.x;
    var grn = v.y;
    var blu = v.z;
    let f_h = ff_hue_weight(red, grn, blu, OP[p + 2u]);
    if (f_h > 0.0) {
        var new_red: f32;
        if (inv) {
            let min_chan = select(blu, grn, grn < blu);
            let a = f_h * oms - 1.0;
            let bq = red - f_h * (pivot + min_chan) * oms;
            let c = f_h * pivot * min_chan * oms;
            new_red = (-bq - sqrt(bq * bq - 4.0 * a * c)) / (2.0 * a);
        } else {
            let f_s = ff_sat_weight(red, grn, blu, 0.01);
            new_red = red + f_h * f_s * (pivot - red) * oms;
        }
        if (OP[p + 3u] != 0.0) {
            if (grn >= blu) {
                let hue_fac = (grn - blu) / max(red - blu, 1e-10);
                grn = hue_fac * (new_red - blu) + blu;
            } else {
                let hue_fac = (blu - grn) / max(red - grn, 1e-10);
                blu = hue_fac * (new_red - grn) + grn;
            }
        }
        red = new_red;
    }
    return vec3<f32>(red, grn, blu);
}

fn ff_glow(p: u32, v: vec3<f32>, inv: bool) -> vec3<f32> {
    let red = v.x;
    let grn = v.y;
    let blu = v.z;
    let chroma = sqrt(blu * (blu - grn) + grn * (grn - red) + red * (red - blu));
    let yc = (blu + grn + red + 1.75 * chroma) / 3.0;
    let sat = ff_sat_weight(red, grn, blu, 0.01);
    let x = (sat - 0.4) * 5.0;
    let sgn = select(-1.0, 1.0, x >= 0.0);
    let t = max(1.0 - 0.5 * sgn * x, 0.0);
    let s = (1.0 + sgn * (1.0 - t * t)) * 0.5;
    let gain = OP[p] * s;
    let mid = OP[p + 1u];
    var out_gain: f32;
    if (yc >= mid * 2.0) {
        out_gain = 0.0;
    } else if (inv) {
        if (yc <= (1.0 + gain) * mid * 2.0 / 3.0) {
            out_gain = -gain / (1.0 + gain);
        } else {
            out_gain = gain * (mid / yc - 0.5) / (gain * 0.5 - 1.0);
        }
    } else if (yc <= mid * 2.0 / 3.0) {
        out_gain = gain;
    } else {
        out_gain = gain * (mid / yc - 0.5);
    }
    return v * (1.0 + out_gain);
}

fn ff_surround(p: u32, v: vec3<f32>) -> vec3<f32> {
    var y = OP[p] * v.x + OP[p + 1u] * v.y + OP[p + 2u] * v.z;
    if (OP[p + 5u] != 0.0) {
        y = abs(y);
    }
    y = max(y, OP[p + 3u]);
    return v * pow(y, OP[p + 4u]);
}

fn ff_gamut13_ch(val: f32, ach: f32, thr: f32, scale: f32, power: f32, inv_power: f32, inv: bool) -> f32 {
    if (ach == 0.0) {
        return 0.0;
    }
    let dist = (ach - val) / abs(ach);
    if (dist < thr) {
        return val;
    }
    let nd = (dist - thr) / scale;
    let q = pow(nd, power);
    var cd = thr + scale * nd / pow(1.0 + q, inv_power);
    if (inv) {
        cd = dist;
        if (dist < thr + scale) {
            cd = thr + scale * pow(-(q / (q - 1.0)), inv_power);
        }
    }
    return ach - cd * abs(ach);
}

fn ff_gamut13(p: u32, v: vec3<f32>, inv: bool) -> vec3<f32> {
    let ach = max(v.x, max(v.y, v.z));
    let power = OP[p + 6u];
    let inv_power = OP[p + 7u];
    return vec3<f32>(ff_gamut13_ch(v.x, ach, OP[p], OP[p + 3u], power, inv_power, inv),
                     ff_gamut13_ch(v.y, ach, OP[p + 1u], OP[p + 4u], power, inv_power, inv),
                     ff_gamut13_ch(v.z, ach, OP[p + 2u], OP[p + 5u], power, inv_power, inv));
}

// ---- HSV, HSY, CIE

fn ff_rgb_to_hsv(v: vec3<f32>) -> vec3<f32> {
    let red = v.x;
    let grn = v.y;
    let blu = v.z;
    let mn = min(min(red, grn), blu);
    let mx = max(max(red, grn), blu);
    var val = mx;
    var sat = 0.0;
    var hue = 0.0;
    if (mn != mx) {
        let delta = mx - mn;
        if (mx != 0.0) {
            sat = delta / mx;
        }
        if (red == mx) {
            hue = (grn - blu) / delta;
        } else if (grn == mx) {
            hue = 2.0 + (blu - red) / delta;
        } else {
            hue = 4.0 + (red - grn) / delta;
        }
        if (hue < 0.0) {
            hue += 6.0;
        }
        hue *= 0.16666666666666666;
    }
    if (mn < 0.0) {
        val += mn;
    }
    if (-mn > mx) {
        sat = (mx - mn) / -mn;
    }
    return vec3<f32>(hue, sat, val);
}

fn ff_hsv_to_rgb(v: vec3<f32>) -> vec3<f32> {
    let hue = (v.x - floor(v.x)) * 6.0;
    let sat = clamp(v.y, 0.0, 1.999);
    let val = v.z;
    let rgb = clamp(vec3<f32>(abs(hue - 3.0) - 1.0, 2.0 - abs(hue - 2.0), 2.0 - abs(hue - 4.0)), vec3<f32>(0.0), vec3<f32>(1.0));
    var mx = val;
    var mn = val * (1.0 - sat);
    if (sat > 1.0) {
        mn = val * (1.0 - sat) / (2.0 - sat);
        mx = val - mn;
    }
    if (val < 0.0) {
        mn = val / (2.0 - sat);
        mx = val - mn;
    }
    let delta = mx - mn;
    return rgb * delta + mn;
}

fn ff_rgb_to_hsy(v: vec3<f32>, mode: f32) -> vec3<f32> {
    let red = v.x;
    let grn = v.y;
    let blu = v.z;
    let mn = min(min(red, grn), blu);
    let mx = max(max(red, grn), blu);
    let luma = 0.2126 * red + 0.7152 * grn + 0.0722 * blu;
    let dist = abs(red - luma) + abs(grn - luma) + abs(blu - luma);
    var sat = dist * 1.25;
    if (mode == 0.0) {
        let sum = red + grn + blu;
        let sat_hi = dist / max(0.07 * dist + 1e-6, 0.15 + sum);
        let sat_lo = dist * 5.0;
        let alpha = clamp((luma - 0.001) / (0.01 - 0.001), 0.0, 1.0);
        sat = sat_lo + alpha * (sat_hi - sat_lo);
        sat *= 1.4;
    } else if (mode == 1.0) {
        sat = dist * 4.0;
    }
    var hue = 0.0;
    if (mn != mx) {
        let delta = mx - mn;
        if (red == mx) {
            hue = 1.0 + (grn - blu) / delta;
        } else if (grn == mx) {
            hue = 3.0 + (blu - red) / delta;
        } else {
            hue = 5.0 + (red - grn) / delta;
        }
        hue *= 0.16666666666666666;
    }
    return vec3<f32>(hue, sat, luma);
}

fn ff_hsy_to_rgb(v: vec3<f32>, mode: f32) -> vec3<f32> {
    var hue = v.x - 1.0 / 6.0;
    var sat = v.y;
    let luma = v.z;
    if (luma < 0.0) {
        hue += 0.5;
    }
    hue = (hue - floor(hue)) * 6.0;
    var red = clamp(abs(hue - 3.0) - 1.0, 0.0, 1.0);
    var grn = clamp(2.0 - abs(hue - 2.0), 0.0, 1.0);
    var blu = clamp(2.0 - abs(hue - 4.0), 0.0, 1.0);
    let curr_y = 0.2126 * red + 0.7152 * grn + 0.0722 * blu;
    red *= luma / curr_y;
    grn *= luma / curr_y;
    blu *= luma / curr_y;
    let dist = abs(red - luma) + abs(grn - luma) + abs(blu - luma);
    var gain_s = sat / max(dist * 1.25, 1e-10);
    if (mode == 0.0) {
        let sum = red + grn + blu;
        let k = 0.15;
        sat /= 1.4;
        let tmp = max(-sat * sum + sat * 3.0 * luma + dist, 1e-6);
        let s1 = min(sat * (k + 3.0 * luma) / tmp, 50.0);
        let s0 = sat / max(dist * 5.0, 1e-10);
        let alpha = clamp((luma - 0.001) / (0.01 - 0.001), 0.0, 1.0);
        if (alpha == 1.0) {
            gain_s = s1;
        } else if (alpha == 0.0) {
            gain_s = s0;
        } else {
            let a = dist * 5.0 * (1.0 - alpha) * (sum - 3.0 * luma);
            let bq = dist * 5.0 * (1.0 - alpha) * (k + 3.0 * luma) + dist * alpha - sat * (sum - 3.0 * luma);
            let c = -sat * (k + 3.0 * luma);
            let discrim = sqrt(bq * bq - 4.0 * a * c);
            let denom = -discrim - bq;
            gain_s = (2.0 * c) / denom;
            if (gain_s < 0.0) {
                gain_s = (2.0 * c) / (denom + discrim * 2.0);
            }
        }
    } else if (mode == 1.0) {
        gain_s = sat / max(dist * 4.0, 1e-10);
    }
    return vec3<f32>(luma + gain_s * (red - luma), luma + gain_s * (grn - luma), luma + gain_s * (blu - luma));
}

fn ff_xyz_to_xyy(v: vec3<f32>) -> vec3<f32> {
    var d = v.x + v.y + v.z;
    d = select(1.0 / d, 0.0, d == 0.0);
    return vec3<f32>(v.x * d, v.y * d, v.y);
}

fn ff_xyy_to_xyz(v: vec3<f32>) -> vec3<f32> {
    let d = select(1.0 / v.y, 0.0, v.y == 0.0);
    return vec3<f32>(v.z * v.x * d, v.z, v.z * (1.0 - v.x - v.y) * d);
}

fn ff_xyz_to_uvy(v: vec3<f32>) -> vec3<f32> {
    var d = v.x + 15.0 * v.y + 3.0 * v.z;
    d = select(1.0 / d, 0.0, d == 0.0);
    return vec3<f32>(4.0 * v.x * d, 9.0 * v.y * d, v.y);
}

fn ff_uvy_to_xyz(v: vec3<f32>) -> vec3<f32> {
    let d = select(1.0 / v.y, 0.0, v.y == 0.0);
    return vec3<f32>((9.0 / 4.0) * v.z * v.x * d, v.z, (3.0 / 4.0) * v.z * (4.0 - v.x - 6.666666666666667 * v.y) * d);
}

fn ff_xyz_to_luv(v: vec3<f32>) -> vec3<f32> {
    let uvy = ff_xyz_to_uvy(v);
    let y = v.y;
    var l = 1.16 * pow(y, 0.333333333) - 0.16;
    if (y <= 0.008856451679) {
        l = 9.0329629629629608 * y;
    }
    return vec3<f32>(l, 13.0 * l * (uvy.x - 0.19783001), 13.0 * l * (uvy.y - 0.46831999));
}

fn ff_luv_to_xyz(v: vec3<f32>) -> vec3<f32> {
    let l = v.x;
    let d = select(0.076923076923076927 / l, 0.0, l == 0.0);
    let u = v.y * d + 0.19783001;
    let vv = v.z * d + 0.46831999;
    let tmp = (l + 0.16) * 0.86206896551724144;
    let y = select(tmp * tmp * tmp, 0.11070564598794539 * l, l <= 0.08);
    let dd = select(0.25 / vv, 0.0, vv == 0.0);
    return vec3<f32>(9.0 * y * u * dd, y, y * (12.0 - 3.0 * u - 20.0 * vv) * dd);
}

// ---- PQ, gamma-log, double-log (per channel)

const FF_PQ_M1: f32 = 0.1593017578125;
const FF_PQ_M2: f32 = 78.84375;
const FF_PQ_C1: f32 = 0.8359375;
const FF_PQ_C2: f32 = 18.8515625;
const FF_PQ_C3: f32 = 18.6875;

fn ff_lin_to_pq(v: f32) -> f32 {
    let l = abs(v * 0.01);
    let y = pow(l, FF_PQ_M1);
    let ratpoly = (FF_PQ_C1 + FF_PQ_C2 * y) / (1.0 + FF_PQ_C3 * y);
    return ff_copysign(pow(ratpoly, FF_PQ_M2), v);
}

fn ff_pq_to_lin(v: f32) -> f32 {
    let x = pow(abs(v), 1.0 / FF_PQ_M2);
    let nits = pow(max(x - FF_PQ_C1, 0.0) / (FF_PQ_C2 - FF_PQ_C3 * x), 1.0 / FF_PQ_M1);
    return ff_copysign(100.0 * nits, v);
}

fn ff_lin_to_glog(p: u32, x: f32) -> f32 {
    let mirror_in = x - OP[p];
    let e = abs(mirror_in) + OP[p];
    var ep = OP[p + 5u] * log(OP[p + 7u] * e + OP[p + 8u]) + OP[p + 6u];
    if (e < OP[p + 1u]) {
        ep = OP[p + 3u] * pow(e + OP[p + 4u], OP[p + 2u]);
    }
    return ep * ff_copysign(1.0, mirror_in);
}

fn ff_glog_to_lin(p: u32, x: f32) -> f32 {
    let mirror_in = x - OP[p + 10u];
    let ep = abs(mirror_in) + OP[p + 10u];
    var e = (exp((ep - OP[p + 6u]) / OP[p + 5u]) - OP[p + 8u]) / OP[p + 7u];
    if (ep < OP[p + 9u]) {
        e = pow(ep / OP[p + 3u], 1.0 / OP[p + 2u]) - OP[p + 4u];
    }
    return e * ff_copysign(1.0, mirror_in);
}

fn ff_lin_to_dlog(p: u32, x: f32) -> f32 {
    if (x <= OP[p]) {
        return OP[p + 2u] * log(OP[p + 4u] * x + OP[p + 5u]) + OP[p + 3u];
    }
    if (x < OP[p + 1u]) {
        return OP[p + 10u] * x + OP[p + 11u];
    }
    return OP[p + 6u] * log(OP[p + 8u] * x + OP[p + 9u]) + OP[p + 7u];
}

fn ff_dlog_to_lin(p: u32, y: f32) -> f32 {
    if (y <= OP[p + 12u]) {
        return (exp((y - OP[p + 3u]) / OP[p + 2u]) - OP[p + 5u]) / OP[p + 4u];
    }
    if (y < OP[p + 13u]) {
        return (y - OP[p + 11u]) / OP[p + 10u];
    }
    return (exp((y - OP[p + 7u]) / OP[p + 6u]) - OP[p + 9u]) / OP[p + 8u];
}

// ---- ACES 2.0

fn ff_lerp(a: f32, b: f32, t: f32) -> f32 {
    return (b - a) * t + a;
}

fn ff_cone_fwd(v: f32) -> f32 {
    let f = pow(abs(v), 0.42);
    return ff_copysign(f / (FF_CAM_NL_OFFSET + f), v);
}

fn ff_cone_inv(v: f32) -> f32 {
    let r = min(abs(v), 0.99);
    let f = FF_CAM_NL_OFFSET * r / (1.0 - r);
    return ff_copysign(pow(f, 1.0 / 0.42), v);
}

fn ff_a2_rgb_to_aab(p: u32, v: vec3<f32>) -> vec3<f32> {
    let c = ff_mul(p + FF_A2_IN_CAM, v);
    return ff_mul(p + FF_A2_IN_AAB, vec3<f32>(ff_cone_fwd(c.x), ff_cone_fwd(c.y), ff_cone_fwd(c.z)));
}

fn ff_a2_aab_to_rgb(p: u32, aab: vec3<f32>) -> vec3<f32> {
    let c = ff_mul(p + FF_A2_OUT_CONE, aab);
    return ff_mul(p + FF_A2_OUT_RGB, vec3<f32>(ff_cone_inv(c.x), ff_cone_inv(c.y), ff_cone_inv(c.z)));
}

// achromatic response -> luminance -> J (non-negative inputs)
fn ff_a2_a_to_y(p: u32, a: f32) -> f32 {
    let ra = min(OP[p + FF_A2_A_W_J] * a, 0.99);
    return pow(FF_CAM_NL_OFFSET * ra / (1.0 - ra), 1.0 / 0.42) / OP[p + FF_A2_F_L_N];
}

fn ff_a2_y_to_j(p: u32, y: f32) -> f32 {
    let fly = pow(y * OP[p + FF_A2_F_L_N], 0.42);
    let ra = fly / (FF_CAM_NL_OFFSET + fly);
    return 100.0 * pow(ra * OP[p + FF_A2_INV_A_W_J], OP[p + FF_A2_CZ]);
}

fn ff_a2_j_to_a(p: u32, j: f32) -> f32 {
    return pow(j * 0.01, OP[p + FF_A2_INV_CZ]);
}

// the tone scale on luminance, in nits
fn ff_a2_tonescale_y(p: u32, y: f32, inv: bool) -> f32 {
    let m2 = OP[p + FF_A2_M2];
    let s2 = OP[p + FF_A2_S2];
    let g = OP[p + FF_A2_G];
    let t1 = OP[p + FF_A2_T1];
    if (inv) {
        let z = max(min(y / 100.0, OP[p + FF_A2_INV_LIMIT]), 0.0);
        let f = (z + sqrt(z * (4.0 * t1 + z))) / 2.0;
        if (f <= 0.0) {
            return 0.0;
        }
        return s2 / (pow(m2 / f, 1.0 / g) - 1.0);
    }
    let f = m2 * pow(y / (y + s2), g);
    return max(f * f / (f + t1), 0.0) * OP[p + FF_A2_N_R];
}

fn ff_a2_tonescale_j(p: u32, j: f32, inv: bool) -> f32 {
    let y = ff_a2_a_to_y(p, ff_a2_j_to_a(p, abs(j)));
    return ff_copysign(ff_a2_y_to_j(p, ff_a2_tonescale_y(p, y, inv)), j);
}

fn ff_a2_hue(a: f32, bb: f32) -> f32 {
    let h = 180.0 * atan2(bb, a) / FF_PI;
    return select(h, h + 360.0, h < 0.0);
}

fn ff_a2_wrap_hue(h: f32) -> f32 {
    let y = h % 360.0;
    return select(y, y + 360.0, y < 0.0);
}

// reach gamut M at limit J max, one entry per degree
fn ff_a2_reach_m(p: u32, h: f32) -> f32 {
    let hb = min(u32(h), 359u);
    return ff_lerp(OP[p + FF_A2_REACH + hb + 1u], OP[p + FF_A2_REACH + hb + 2u], h - f32(hb));
}

fn ff_a2_chroma_norm(p: u32, c1: f32, s1: f32) -> f32 {
    let c2 = 2.0 * c1 * c1 - 1.0;
    let s2 = 2.0 * c1 * s1;
    let c3 = 4.0 * c1 * c1 * c1 - 3.0 * c1;
    let s3 = 3.0 * s1 - 4.0 * s1 * s1 * s1;
    let m = 11.34072 * c1 + 16.46899 * c2 + 7.88380 * c3 + 14.66441 * s1 + -6.37224 * s2 + 9.19364 * s3 + 77.12896;
    return m * OP[p + FF_A2_CC_SCALE];
}

fn ff_a2_toe(x: f32, limit: f32, k1_in: f32, k2_in: f32, inv: bool) -> f32 {
    if (x > limit) {
        return x;
    }
    let k2 = max(k2_in, 0.001);
    let k1 = sqrt(k1_in * k1_in + k2 * k2);
    let k3 = (limit + k1) / (limit + k2);
    if (inv) {
        return (x * x + k1 * x) / (k3 * (x + k2));
    }
    let mb = k3 * x - k1;
    let mac = k2 * k3 * x;
    return 0.5 * (mb + sqrt(mb * mb + 4.0 * mac));
}

// chroma compression of M; j is the untoned J, jt the tone-mapped one (fwd: m is the input M,
// inv: m is the compressed M)
fn ff_a2_chroma(p: u32, j: f32, jt: f32, m: f32, mnorm: f32, reach_m: f32, inv: bool) -> f32 {
    if (m == 0.0) {
        return m;
    }
    let ljm = OP[p + FF_A2_LJM];
    let mgi = OP[p + FF_A2_MGI];
    let sat = OP[p + FF_A2_SAT];
    let sat_thr = OP[p + FF_A2_SAT_THR];
    let compr = OP[p + FF_A2_COMPR];
    let nj = jt / ljm;
    let snj = max(1.0 - nj, 0.0);
    let limit = pow(nj, mgi) * reach_m / mnorm;
    var mm: f32;
    if (inv) {
        mm = m / mnorm;
        mm = ff_a2_toe(mm, limit, nj * compr, snj, true);
        mm = limit - ff_a2_toe(limit - mm, limit - 0.001, snj * sat, sqrt(nj * nj + sat_thr), true);
        mm *= mnorm;
        mm *= pow(jt / j, -mgi);
    } else {
        mm = m * pow(jt / j, mgi);
        mm /= mnorm;
        mm = limit - ff_a2_toe(limit - mm, limit - 0.001, snj * sat, sqrt(nj * nj + sat_thr), false);
        mm = ff_a2_toe(mm, limit, nj * compr, snj, false);
        mm *= mnorm;
    }
    return mm;
}

fn ff_a2_solve_j(j: f32, m: f32, focus_j: f32, max_j: f32, slope_gain: f32) -> f32 {
    let ms = m / slope_gain;
    let a = ms / focus_j;
    if (j < focus_j) {
        let bq = 1.0 - ms;
        let c = -j;
        let det = bq * bq - 4.0 * a * c;
        return -2.0 * c / (bq + sqrt(det));
    }
    let bq = -(1.0 + ms + max_j * a);
    let c = max_j * ms + j;
    let det = bq * bq - 4.0 * a * c;
    return -2.0 * c / (bq - sqrt(det));
}

fn ff_a2_boundary_m(j_axis: f32, slope: f32, inv_gamma: f32, j_max: f32, m_max: f32, j_ref: f32) -> f32 {
    let shifted = j_ref * pow(j_axis / j_ref, inv_gamma);
    return shifted * m_max / (j_max - slope * m_max);
}

fn ff_a2_smin(a: f32, bb: f32, s_ref: f32) -> f32 {
    let s = 0.12 * s_ref;
    let h = max(s - abs(a - bb), 0.0) / s;
    return min(a, bb) - h * h * h * s * (1.0 / 6.0);
}

// the hue table entry above h (entries are not evenly spaced: a short search around h's degree)
fn ff_a2_hue_interval(p: u32, h: f32) -> u32 {
    var i = 1 + i32(min(u32(h), 359u));
    var lo = max(i + i32(OP[p + FF_A2_RANGE0]), 0);
    var hi = min(i + i32(OP[p + FF_A2_RANGE1]), 361);
    for (var it = 0; it < 16; it++) {
        if (lo + 1 >= hi) {
            break;
        }
        if (h > OP[p + FF_A2_TAB + u32(i) * 4u]) {
            lo = i;
        } else {
            hi = i;
        }
        i = (lo + hi) / 2;
    }
    return u32(max(hi, 1));
}

// one pass of OCIO's compressGamut: (J, M) -> (J, M); jx sets the focus gain.
// cusp: cusp J, cusp M, 1 / upper hull gamma, focus J; thr: the analytical threshold
fn ff_a2_compress(p: u32, j: f32, m: f32, jx: f32, cusp: vec4<f32>, thr: f32, reach_m: f32, inv: bool) -> vec2<f32> {
    let cusp_j = cusp.x;
    let cusp_m = cusp.y;
    let focus_j = cusp.w;
    let ljm = OP[p + FF_A2_LJM];
    let mgi = OP[p + FF_A2_MGI];
    var gain = ljm * OP[p + FF_A2_FOCUS_DIST];
    if (jx > thr) {
        // log10 (the mirror calls log10 itself: near J max the inverse is that sensitive)
        var adj = log2((ljm - thr) / max(ljm - jx, 0.0001)) * FF_LOG10_2;
        adj = adj * adj + 1.0;
        gain *= adj;
    }
    let j_is = ff_a2_solve_j(j, m, focus_j, ljm, gain);
    let ds = select(ljm - j_is, j_is, j_is < focus_j);
    let slope = ds * (j_is - focus_j) / (focus_j * gain);
    let j_ic = ff_a2_solve_j(cusp_j, cusp_m, focus_j, ljm, gain);
    let m_lower = ff_a2_boundary_m(j_is, slope, OP[p + FF_A2_LOWER_GI], cusp_j, cusp_m, j_ic);
    let m_upper = ff_a2_boundary_m(ljm - j_is, -slope, cusp.z, ljm - cusp_j, cusp_m, ljm - j_ic);
    let gb = ff_a2_smin(m_lower, m_upper, cusp_m);
    if (gb <= 0.0) {
        return vec2<f32>(j, 0.0);
    }
    let rb = ff_a2_boundary_m(j_is, slope, mgi, ljm, reach_m, ljm);
    let prop = max(gb / rb, 0.75);
    let thr_m = prop * gb;
    var mr = m;
    if (!(m <= thr_m || prop >= 1.0)) {
        let go = gb - thr_m;
        let ro = rb - thr_m;
        let scale = ro / ((ro / go) - 1.0);
        let nd = (m - thr_m) / scale;
        mr = thr_m + scale * nd / (1.0 + nd);
        if (inv) {
            mr = thr_m + scale;
            if (nd < 1.0) {
                mr = thr_m + scale * -(nd / (nd - 1.0));
            }
        }
    }
    return vec2<f32>(j_is + mr * slope, mr);
}

fn ff_a2_gamut(p: u32, j: f32, m: f32, h: f32, reach_m: f32, inv: bool) -> vec2<f32> {
    if (j <= 0.0) {
        return vec2<f32>(0.0);
    }
    let ljm = OP[p + FF_A2_LJM];
    if (m <= 0.0 || j > ljm) {
        return vec2<f32>(j, 0.0);
    }
    let i_hi = ff_a2_hue_interval(p, h);
    let e0 = p + FF_A2_TAB + (i_hi - 1u) * 4u;
    let e1 = p + FF_A2_TAB + i_hi * 4u;
    let t = (h - OP[e0]) / (OP[e1] - OP[e0]);
    let cusp_j = ff_lerp(OP[e0 + 1u], OP[e1 + 1u], t);
    let cusp_m = ff_lerp(OP[e0 + 2u], OP[e1 + 2u], t);
    let top_gi = ff_lerp(OP[e0 + 3u], OP[e1 + 3u], t);
    let focus_j = ff_lerp(cusp_j, OP[p + FF_A2_MID_J], min(1.3 - cusp_j / ljm, 1.0));
    let thr = ff_lerp(cusp_j, ljm, 0.3);
    let cusp = vec4<f32>(cusp_j, cusp_m, top_gi, focus_j);
    var jx = j;
    if (inv && jx > thr) {
        jx = ff_a2_compress(p, j, m, jx, cusp, thr, reach_m, true).x;
    }
    return ff_a2_compress(p, j, m, jx, cusp, thr, reach_m, inv);
}

fn ff_a2_output(p: u32, v: vec3<f32>, inv: bool) -> vec3<f32> {
    let aab = ff_a2_rgb_to_aab(p, v);
    if (aab.x <= 0.0) {
        return vec3<f32>(0.0);
    }
    let j = 100.0 * pow(aab.x, OP[p + FF_A2_CZ]);
    let m = sqrt(aab.y * aab.y + aab.z * aab.z);
    let h = ff_a2_hue(aab.y, aab.z);
    let hr = FF_PI * h / 180.0;
    let cos_h = cos(hr);
    let sin_h = sin(hr);
    let reach_m = ff_a2_reach_m(p, h);
    let mnorm = ff_a2_chroma_norm(p, cos_h, sin_h);
    var jm: vec2<f32>;
    if (inv) {
        let g = ff_a2_gamut(p, j, m, h, reach_m, true);
        let jo = ff_a2_tonescale_j(p, g.x, true);
        jm = vec2<f32>(jo, ff_a2_chroma(p, jo, g.x, g.y, mnorm, reach_m, true));
    } else {
        let jt = ff_a2_y_to_j(p, ff_a2_tonescale_y(p, ff_a2_a_to_y(p, aab.x), false));
        let mt = ff_a2_chroma(p, j, jt, m, mnorm, reach_m, false);
        jm = ff_a2_gamut(p, jt, mt, h, reach_m, false);
    }
    return ff_a2_aab_to_rgb(p, vec3<f32>(ff_a2_j_to_a(p, jm.x), jm.y * cos_h, jm.y * sin_h));
}

// the JMh styles: J, M, hue in degrees
fn ff_a2_jmh(p: u32, style: u32, v: vec3<f32>) -> vec3<f32> {
    if (style == 25u) {
        let aab = ff_a2_rgb_to_aab(p, v);
        if (aab.x <= 0.0) {
            return vec3<f32>(0.0);
        }
        return vec3<f32>(100.0 * pow(aab.x, OP[p + FF_A2_CZ]), sqrt(aab.y * aab.y + aab.z * aab.z), ff_a2_hue(aab.y, aab.z));
    }
    let h = ff_a2_wrap_hue(v.z);
    let hr = FF_PI * h / 180.0;
    let cos_h = cos(hr);
    let sin_h = sin(hr);
    if (style == 26u) {
        // A fractional power of negative J gives NaN in the processor. WGSL leaves it undefined.
        // (made from v.x: WGSL refuses a constant that is NaN)
        if (v.x < 0.0) { return vec3<f32>(bitcast<f32>(bitcast<u32>(v.x) | 0x7fc00000u)); }
        return ff_a2_aab_to_rgb(p, vec3<f32>(ff_a2_j_to_a(p, v.x), v.y * cos_h, v.y * sin_h));
    }
    let reach_m = ff_a2_reach_m(p, h);
    if (style == 27u) {
        let jt = ff_a2_tonescale_j(p, v.x, false);
        return vec3<f32>(jt, ff_a2_chroma(p, v.x, jt, v.y, ff_a2_chroma_norm(p, cos_h, sin_h), reach_m, false), h);
    }
    if (style == 28u) {
        let j = ff_a2_tonescale_j(p, v.x, true);
        return vec3<f32>(j, ff_a2_chroma(p, j, v.x, v.y, ff_a2_chroma_norm(p, cos_h, sin_h), reach_m, true), h);
    }
    let jm = ff_a2_gamut(p, v.x, v.y, h, reach_m, style == 30u);
    return vec3<f32>(jm, h);
}

// style ids: fixed_impl.rs
fn ocio_fixed(style: u32, p: u32, v: vec3<f32>) -> vec3<f32> {
    switch style {
        case 0u, 1u: { return ff_redmod(p, v, style == 1u); }
        case 2u, 3u: { return ff_glow(p, v, style == 3u); }
        case 4u: { return ff_surround(p, v); }
        case 5u, 6u: { return ff_gamut13(p, v, style == 6u); }
        case 7u: { return ff_rgb_to_hsv(v); }
        case 8u: { return ff_hsv_to_rgb(v); }
        case 9u: { return ff_xyz_to_xyy(v); }
        case 10u: { return ff_xyy_to_xyz(v); }
        case 11u: { return ff_xyz_to_uvy(v); }
        case 12u: { return ff_uvy_to_xyz(v); }
        case 13u: { return ff_xyz_to_luv(v); }
        case 14u: { return ff_luv_to_xyz(v); }
        case 15u: { return vec3<f32>(ff_lin_to_pq(v.x), ff_lin_to_pq(v.y), ff_lin_to_pq(v.z)); }
        case 16u: { return vec3<f32>(ff_pq_to_lin(v.x), ff_pq_to_lin(v.y), ff_pq_to_lin(v.z)); }
        case 17u: { return vec3<f32>(ff_lin_to_glog(p, v.x), ff_lin_to_glog(p, v.y), ff_lin_to_glog(p, v.z)); }
        case 18u: { return vec3<f32>(ff_glog_to_lin(p, v.x), ff_glog_to_lin(p, v.y), ff_glog_to_lin(p, v.z)); }
        case 19u: { return vec3<f32>(ff_lin_to_dlog(p, v.x), ff_lin_to_dlog(p, v.y), ff_lin_to_dlog(p, v.z)); }
        case 20u: { return vec3<f32>(ff_dlog_to_lin(p, v.x), ff_dlog_to_lin(p, v.y), ff_dlog_to_lin(p, v.z)); }
        case 21u: { return ff_rgb_to_hsy(v, OP[p]); }
        case 22u: { return ff_hsy_to_rgb(v, OP[p]); }
        case 23u, 24u: { return ff_a2_output(p, v, style == 24u); }
        case 25u, 26u, 27u, 28u, 29u, 30u: { return ff_a2_jmh(p, style, v); }
        case 31u: { return ff_a2_jmh(p, 25u, v).zyx / vec3<f32>(360.0, 200.0, 100.0); }
        case 32u: { return ff_a2_jmh(p, 26u, v.zyx * vec3<f32>(100.0, 200.0, 360.0)); }
        default: { return v; }
    }
}
