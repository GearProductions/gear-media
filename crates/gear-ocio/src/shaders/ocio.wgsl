// OCIO op program interpreter: walks a program packed by gear_ocio::program (ops one after the
// other, [code, length, params...], 0 at the end, LUT tables after) in the storage array OP,
// which the including shader declares. `program::run` is its f32 mirror, statement for statement:
// keep the two in step. The mirror's loops over the channels are written out here: FXC, the compiler
// Direct3D falls back to, gives up on a loop that takes a vector's channel by its number. Fixed
// functions and RGB curves are in fixed.wgsl and curve.wgsl.

const OCIO_FLT_MIN: f32 = 1.17549435e-38;

fn ocio_lerp_ab(b: f32, a: f32, t: f32) -> f32 {
    return b + t * (a - b);
}

// half code of |x| rounded toward zero, with x's sign (|x| <= 65504)
fn ocio_half_bits(x: f32) -> u32 {
    let a = abs(x);
    let s = select(0u, 0x8000u, x < 0.0 || (x == 0.0 && bitcast<u32>(x) != 0u));
    if (a < 6.1035156e-5) {
        return s | min(u32(a * 16777216.0), 1023u);
    }
    let bits = bitcast<u32>(a);
    let e = i32((bits >> 23u) & 0xffu) - 127 + 15;
    let m = (bits >> 13u) & 0x3ffu;
    return s | (u32(e) << 10u) | m;
}

fn ocio_half_value(h: u32) -> f32 {
    let s = select(1.0, -1.0, (h & 0x8000u) != 0u);
    let e = (h >> 10u) & 0x1fu;
    let m = f32(h & 0x3ffu);
    if (e == 0u) {
        return s * m * (1.0 / 16777216.0);
    }
    return s * (1.0 + m / 1024.0) * exp2(f32(i32(e) - 15));
}

struct OcioEdges {
    a: u32,
    b: u32,
    f: f32,
};

fn ocio_half_index(x_in: f32) -> OcioEdges {
    var o: OcioEdges;
    if (x_in != x_in) {
        o.a = 0x7e00u;
        o.b = 0x7e01u;
        o.f = 0.0;
        return o;
    }
    let x = clamp(x_in, -65504.0, 65504.0);
    o.a = ocio_half_bits(x);
    let fa = ocio_half_value(o.a);
    o.b = select(o.a + 1u, o.a, (o.a & 0x7fffu) == 0x7bffu);
    let fb = ocio_half_value(o.b);
    o.f = select((x - fa) / (fb - fa), 0.0, o.b == o.a);
    return o;
}

fn ocio_lut1_at(base: u32, ch: u32, i: u32, c: u32) -> f32 {
    if (ch == 1u) {
        return OP[base + i];
    }
    return OP[base + i * 3u + c];
}

// channel c of the 1D LUT whose parameters are at p
fn ocio_lut1(p: u32, c: u32, v: f32) -> f32 {
    let ch = u32(OP[p + 3u]);
    let base = u32(OP[p + 4u]);
    if (OP[p + 1u] != 0.0) {
        let e = ocio_half_index(v);
        return ocio_lerp_ab(ocio_lut1_at(base, ch, e.b, c), ocio_lut1_at(base, ch, e.a, c), 1.0 - e.f);
    }
    let m = f32(u32(OP[p]) - 1u);
    let idx = min(max(v * m, 0.0), m);
    let lo = floor(idx);
    let hi = ceil(idx);
    return ocio_lerp_ab(ocio_lut1_at(base, ch, u32(hi), c), ocio_lut1_at(base, ch, u32(lo), c), hi - idx);
}

// a channel that keeps its place md between mn and mx, which became o_mn and o_mx
fn ocio_between(mn: f32, md: f32, mx: f32, o_mn: f32, o_mx: f32) -> f32 {
    let chroma = mx - mn;
    let factor = select((md - mn) / chroma, 0.0, chroma == 0.0);
    return factor * (o_mx - o_mn) + o_mn;
}

fn ocio_lut1d(p: u32, v: vec3<f32>) -> vec3<f32> {
    var o = vec3<f32>(ocio_lut1(p, 0u, v.r), ocio_lut1(p, 1u, v.g), ocio_lut1(p, 2u, v.b));
    if (OP[p + 2u] != 0.0) {
        // DW3: the middle channel keeps its place between min and max
        if (v.r > v.g) {
            if (v.g > v.b) {
                o.g = ocio_between(v.b, v.g, v.r, o.b, o.r);
            } else if (v.r > v.b) {
                o.b = ocio_between(v.g, v.b, v.r, o.g, o.r);
            } else {
                o.r = ocio_between(v.g, v.r, v.b, o.g, o.b);
            }
        } else if (v.g > v.b) {
            if (v.r > v.b) {
                o.r = ocio_between(v.b, v.r, v.g, o.b, o.g);
            } else {
                o.b = ocio_between(v.r, v.b, v.g, o.r, o.g);
            }
        } else {
            o.g = ocio_between(v.r, v.g, v.b, o.r, o.b);
        }
    }
    return o;
}

fn ocio_lut3_at(base: u32, n: u32, r: u32, g: u32, b: u32) -> vec3<f32> {
    let i = base + ((b * n + g) * n + r) * 3u;
    return vec3<f32>(OP[i], OP[i + 1u], OP[i + 2u]);
}

fn ocio_lut3d(p: u32, v: vec3<f32>) -> vec3<f32> {
    let n = u32(OP[p]);
    let tetra = OP[p + 1u] != 0.0;
    let base = u32(OP[p + 2u]);
    let m = f32(n - 1u);
    let idx = min(max(v * m, vec3<f32>(0.0)), vec3<f32>(m));
    let lo = vec3<u32>(floor(idx));
    let hi = vec3<u32>(ceil(idx));
    let f = idx - floor(idx);
    if (tetra) {
        let c000 = ocio_lut3_at(base, n, lo.x, lo.y, lo.z);
        let c111 = ocio_lut3_at(base, n, hi.x, hi.y, hi.z);
        var w = vec4<f32>(0.0);
        var c1 = vec3<f32>(0.0);
        var c2 = vec3<f32>(0.0);
        if (f.x > f.y) {
            if (f.y > f.z) {
                w = vec4<f32>(1.0 - f.x, f.x - f.y, f.y - f.z, f.z);
                c1 = ocio_lut3_at(base, n, hi.x, lo.y, lo.z);
                c2 = ocio_lut3_at(base, n, hi.x, hi.y, lo.z);
            } else if (f.x > f.z) {
                w = vec4<f32>(1.0 - f.x, f.x - f.z, f.z - f.y, f.y);
                c1 = ocio_lut3_at(base, n, hi.x, lo.y, lo.z);
                c2 = ocio_lut3_at(base, n, hi.x, lo.y, hi.z);
            } else {
                w = vec4<f32>(1.0 - f.z, f.z - f.x, f.x - f.y, f.y);
                c1 = ocio_lut3_at(base, n, lo.x, lo.y, hi.z);
                c2 = ocio_lut3_at(base, n, hi.x, lo.y, hi.z);
            }
        } else if (f.z > f.y) {
            w = vec4<f32>(1.0 - f.z, f.z - f.y, f.y - f.x, f.x);
            c1 = ocio_lut3_at(base, n, lo.x, lo.y, hi.z);
            c2 = ocio_lut3_at(base, n, lo.x, hi.y, hi.z);
        } else if (f.z > f.x) {
            w = vec4<f32>(1.0 - f.y, f.y - f.z, f.z - f.x, f.x);
            c1 = ocio_lut3_at(base, n, lo.x, hi.y, lo.z);
            c2 = ocio_lut3_at(base, n, lo.x, hi.y, hi.z);
        } else {
            w = vec4<f32>(1.0 - f.y, f.y - f.x, f.x - f.z, f.z);
            c1 = ocio_lut3_at(base, n, lo.x, hi.y, lo.z);
            c2 = ocio_lut3_at(base, n, hi.x, hi.y, lo.z);
        }
        return w.x * c000 + w.y * c1 + w.z * c2 + w.w * c111;
    }
    // trilinear: along red, then green, then blue
    let a00 = mix(ocio_lut3_at(base, n, lo.x, lo.y, lo.z), ocio_lut3_at(base, n, hi.x, lo.y, lo.z), f.x);
    let a10 = mix(ocio_lut3_at(base, n, lo.x, hi.y, lo.z), ocio_lut3_at(base, n, hi.x, hi.y, lo.z), f.x);
    let a01 = mix(ocio_lut3_at(base, n, lo.x, lo.y, hi.z), ocio_lut3_at(base, n, hi.x, lo.y, hi.z), f.x);
    let a11 = mix(ocio_lut3_at(base, n, lo.x, hi.y, hi.z), ocio_lut3_at(base, n, hi.x, hi.y, hi.z), f.x);
    return mix(mix(a00, a10, f.y), mix(a01, a11, f.y), f.z);
}

fn ocio_cdl_pow1(v: f32, power: f32, clamp01: bool) -> f32 {
    if (clamp01) {
        return pow(clamp(v, 0.0, 1.0), power);
    }
    if (v >= 0.0) {
        return pow(v, power);
    }
    return v;
}

fn ocio_cdl_pow(v: vec3<f32>, power: vec3<f32>, clamp01: bool) -> vec3<f32> {
    return vec3<f32>(ocio_cdl_pow1(v.r, power.r, clamp01), ocio_cdl_pow1(v.g, power.g, clamp01), ocio_cdl_pow1(v.b, power.b, clamp01));
}

fn ocio_saturate(v: vec3<f32>, sat: f32) -> vec3<f32> {
    let luma = v.r * 0.2126 + v.g * 0.7152 + v.b * 0.0722;
    return luma + sat * (v - luma);
}

fn ocio_cdl(p: u32, v: vec3<f32>) -> vec3<f32> {
    let slope = vec3<f32>(OP[p], OP[p + 1u], OP[p + 2u]);
    let offset = vec3<f32>(OP[p + 3u], OP[p + 4u], OP[p + 5u]);
    let power = vec3<f32>(OP[p + 6u], OP[p + 7u], OP[p + 8u]);
    let sat = OP[p + 9u];
    let rev = OP[p + 10u] != 0.0;
    let cl = OP[p + 11u] != 0.0;
    let lo = select(vec3<f32>(-3.4e38), vec3<f32>(0.0), cl);
    let hi = select(vec3<f32>(3.4e38), vec3<f32>(1.0), cl);
    if (!rev) {
        let o = ocio_cdl_pow(v * slope + offset, power, cl);
        return clamp(ocio_saturate(o, sat), lo, hi);
    }
    let o = ocio_cdl_pow(ocio_saturate(clamp(v, lo, hi), sat), power, cl);
    return clamp((o + offset) * slope, lo, hi);
}

fn ocio_primary(p: u32, v: vec3<f32>) -> vec3<f32> {
    let rev = OP[p] != 0.0;
    let sat = OP[p + 1u];
    let lo = vec3<f32>(OP[p + 2u]);
    let hi = vec3<f32>(OP[p + 3u]);
    let offset = vec3<f32>(OP[p + 4u], OP[p + 5u], OP[p + 6u]);
    let slope = vec3<f32>(OP[p + 7u], OP[p + 8u], OP[p + 9u]);
    let pivot = OP[p + 10u];
    let power = vec3<f32>(OP[p + 11u], OP[p + 12u], OP[p + 13u]);
    var o = v;
    if (rev) {
        o = clamp(o, lo, hi);
        if (sat != 1.0) { o = ocio_saturate(o, sat); }
    } else {
        o = (o + offset - pivot) * slope + pivot;
    }
    if (any(power != vec3<f32>(1.0))) {
        let start = OP[p + 14u];
        let extent = OP[p + 15u];
        let x = o - start;
        o = sign(x) * pow(abs(x) / extent, power) * extent + start;
    }
    if (rev) { return (o - pivot) * slope + pivot + offset; }
    if (sat != 1.0) { o = ocio_saturate(o, sat); }
    return clamp(o, lo, hi);
}

// Ops 3 to 9 on one channel, whose own parameters start at `q`.

fn ocio_lin_to_log(q: u32, v: f32) -> f32 {
    return log2(max(v * OP[q] + OP[q + 1u], OCIO_FLT_MIN)) * OP[q + 2u] + OP[q + 3u];
}

fn ocio_log_to_lin(q: u32, v: f32) -> f32 {
    return (exp2((v - OP[q]) * OP[q + 1u]) - OP[q + 2u]) * OP[q + 3u];
}

fn ocio_camera_to_log(q: u32, v: f32) -> f32 {
    if (v < OP[q + 4u]) {
        return OP[q + 5u] * v + OP[q + 6u];
    }
    return ocio_lin_to_log(q, v);
}

fn ocio_camera_to_lin(q: u32, v: f32) -> f32 {
    if (v < OP[q]) {
        return OP[q + 1u] * (v + OP[q + 2u]);
    }
    return (exp2((v + OP[q + 3u]) * OP[q + 4u]) + OP[q + 5u]) * OP[q + 6u];
}

fn ocio_exponent(style: u32, v: f32, g: f32) -> f32 {
    if (style == 0u) {
        return pow(max(v, 0.0), g);
    }
    if (style == 1u) {
        return select(1.0, -1.0, v < 0.0) * pow(abs(v), g);
    }
    if (v > 0.0) {
        return pow(v, g);
    }
    return v;
}

fn ocio_moncurve(q: u32, mirror: bool, v: f32) -> f32 {
    let x = select(v, abs(v), mirror);
    var y = x * OP[q + 4u];
    if (x > OP[q + 3u]) { y = pow(x * OP[q] + OP[q + 1u], OP[q + 2u]); }
    return select(y, select(1.0, -1.0, v < 0.0) * y, mirror);
}

fn ocio_moncurve_rev(q: u32, mirror: bool, v: f32) -> f32 {
    let x = select(v, abs(v), mirror);
    var y = x * OP[q + 4u];
    if (x > OP[q + 3u]) { y = pow(x, OP[q]) * OP[q + 1u] - OP[q + 2u]; }
    return select(y, select(1.0, -1.0, v < 0.0) * y, mirror);
}

// Runs the program starting at `start` on one RGB value.
fn ocio_run(start: u32, v_in: vec3<f32>) -> vec3<f32> {
    var v = v_in;
    var pc = start;
    // not a counted loop: shader compilers would try to unroll it
    loop {
        let code = u32(OP[pc]);
        let p = pc + 2u;
        if (code == 0u) { break; }
        switch code {
            case 1u: { // matrix
                v = vec3<f32>(
                    OP[p] * v.r + OP[p + 1u] * v.g + OP[p + 2u] * v.b + OP[p + 3u],
                    OP[p + 4u] * v.r + OP[p + 5u] * v.g + OP[p + 6u] * v.b + OP[p + 7u],
                    OP[p + 8u] * v.r + OP[p + 9u] * v.g + OP[p + 10u] * v.b + OP[p + 11u]);
            }
            case 2u: { // range
                v = min(max(v * OP[p] + OP[p + 1u], vec3<f32>(OP[p + 2u])), vec3<f32>(OP[p + 3u]));
            }
            case 3u: { // lin to log
                v = vec3<f32>(ocio_lin_to_log(p, v.r), ocio_lin_to_log(p + 4u, v.g), ocio_lin_to_log(p + 8u, v.b));
            }
            case 4u: { // log to lin
                v = vec3<f32>(ocio_log_to_lin(p, v.r), ocio_log_to_lin(p + 4u, v.g), ocio_log_to_lin(p + 8u, v.b));
            }
            case 5u: { // camera lin to log
                v = vec3<f32>(ocio_camera_to_log(p, v.r), ocio_camera_to_log(p + 7u, v.g), ocio_camera_to_log(p + 14u, v.b));
            }
            case 6u: { // camera log to lin
                v = vec3<f32>(ocio_camera_to_lin(p, v.r), ocio_camera_to_lin(p + 7u, v.g), ocio_camera_to_lin(p + 14u, v.b));
            }
            case 7u: { // exponent: clamp, mirror, pass negatives through
                let style = u32(OP[p]);
                v = vec3<f32>(ocio_exponent(style, v.r, OP[p + 1u]), ocio_exponent(style, v.g, OP[p + 2u]), ocio_exponent(style, v.b, OP[p + 3u]));
            }
            case 8u: { // moncurve forward
                let mirror = OP[p] != 0.0;
                v = vec3<f32>(ocio_moncurve(p + 1u, mirror, v.r), ocio_moncurve(p + 6u, mirror, v.g), ocio_moncurve(p + 11u, mirror, v.b));
            }
            case 9u: { // moncurve reverse
                let mirror = OP[p] != 0.0;
                v = vec3<f32>(ocio_moncurve_rev(p + 1u, mirror, v.r), ocio_moncurve_rev(p + 6u, mirror, v.g), ocio_moncurve_rev(p + 11u, mirror, v.b));
            }
            case 10u: { v = ocio_cdl(p, v); }
            case 11u: { v = ocio_lut1d(p, v); }
            case 12u: { v = ocio_lut3d(p, v); }
            case 13u: { v = ocio_fixed(u32(OP[p]), p + 1u, v); }
            case 14u: { v = ocio_rgb_curve(p, v); }
            case 15u: { v = ocio_tone(p, v); }
            case 16u: { v = ocio_hue_curve(p, v); }
            case 17u: { // exposure and contrast
                let e = OP[p];
                v *= OP[p + 1u];
                if (e < 0.0) {
                    v += OP[p + 2u];
                } else {
                    v = pow(max(v, vec3<f32>(0.0)), vec3<f32>(e)) * OP[p + 2u];
                }
            }
            case 18u: { v = ocio_primary(p, v); }
            default: { break; }
        }
        pc += u32(OP[pc + 1u]);
    }
    return v;
}
