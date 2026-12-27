// OCIO's GradingRGBCurve on the GPU: `ocio_rgb_curve(p, v)` with the block from `curve::pack` at
// OP[p..]. `curve_impl.rs` has the f32 mirror, statement for statement. Keep the two in step.
// Ported from OpenColorIO 2.5 (ops/gradingrgbcurve), BSD-3-Clause, Copyright Contributors to the
// OpenColorIO Project.

const RC_XBRK: f32 = 0.0041318374739483946;
const RC_SHIFT: f32 = -0.000157849851665374;
const RC_LOG_M: f32 = 1.0 / (0.18 + RC_SHIFT);
const RC_GAIN: f32 = 363.034608563;
const RC_OFFS: f32 = -7.0;
const RC_YBRK: f32 = -5.5;

fn rc_lin_to_log(x: f32) -> f32 {
    if (x > RC_XBRK) {
        return log2((x + RC_SHIFT) * RC_LOG_M);
    }
    return x * RC_GAIN + RC_OFFS;
}

fn rc_log_to_lin(y: f32) -> f32 {
    if (y > RC_YBRK) {
        return exp2(y) * (0.18 + RC_SHIFT) - RC_SHIFT;
    }
    return (y - RC_OFFS) * (1.0 / RC_GAIN);
}

// curve k (0 red, 1 green, 2 blue, 3 master) at x, or identity when it has no knots
fn rc_eval(p: u32, k: u32, x: f32, identity: f32) -> f32 {
    let h = p + 2u + k * 4u;
    let sets = u32(OP[h + 3u]);
    if (sets == 0u) {
        return identity;
    }
    let ko = p + u32(OP[h]);
    let kc = u32(OP[h + 1u]);
    let co = p + u32(OP[h + 2u]);
    let kn_start = OP[ko];
    let kn_end = OP[ko + kc - 1u];
    if (x <= kn_start) {
        return (x - kn_start) * OP[co + sets] + OP[co + sets * 2u];
    }
    if (x >= kn_end) {
        let a = OP[co + sets - 1u];
        let b = OP[co + sets * 2u - 1u];
        let c = OP[co + sets * 3u - 1u];
        let t = kn_end - OP[ko + kc - 2u];
        let slope = 2.0 * a * t + b;
        let offs = (a * t + b) * t + c;
        return (x - kn_end) * slope + offs;
    }
    var i = 0u;
    loop {
        if (i >= kc - 2u || x < OP[ko + i + 1u]) {
            break;
        }
        i += 1u;
    }
    let t = x - OP[ko + i];
    return (OP[co + i] * t + OP[co + sets + i]) * t + OP[co + sets * 2u + i];
}

// the inverse of curve k at y (the curves are monotonic)
fn rc_eval_rev(p: u32, k: u32, y: f32) -> f32 {
    let h = p + 2u + k * 4u;
    let sets = u32(OP[h + 3u]);
    if (sets == 0u) {
        return y;
    }
    let ko = p + u32(OP[h]);
    let kc = u32(OP[h + 1u]);
    let co = p + u32(OP[h + 2u]);
    let kn_start = OP[ko];
    let kn_end = OP[ko + kc - 1u];
    let kn_start_y = OP[co + sets * 2u];
    let a = OP[co + sets - 1u];
    let b = OP[co + sets * 2u - 1u];
    let c = OP[co + sets * 3u - 1u];
    let t = kn_end - OP[ko + kc - 2u];
    let kn_end_y = (a * t + b) * t + c;
    if (y <= kn_start_y) {
        let b0 = OP[co + sets];
        return select((y - kn_start_y) / b0 + kn_start, kn_start, abs(b0) < 1e-5);
    }
    if (y >= kn_end_y) {
        let slope = 2.0 * a * t + b;
        return select((y - kn_end_y) / slope + kn_end, kn_end, abs(slope) < 1e-5);
    }
    var i = 0u;
    loop {
        if (i >= kc - 2u || y < OP[co + sets * 2u + i + 1u]) {
            break;
        }
        i += 1u;
    }
    return OP[ko + i] + rc_root(OP[co + i], OP[co + sets + i], OP[co + sets * 2u + i] - y);
}

// where (a t + b) t + c is 0
fn rc_root(a: f32, b: f32, c: f32) -> f32 {
    let denom = sqrt(b * b - 4.0 * a * c) + b;
    if (abs(denom) < 1e-5) {
        // a straight line that goes down, or a flat one
        return select(-c / b, 0.0, abs(b) < 1e-5);
    }
    return (-2.0 * c) / denom;
}

fn ocio_rgb_curve(p: u32, v: vec3<f32>) -> vec3<f32> {
    let lin = OP[p] != 0.0;
    var o = v;
    if (lin) {
        o = vec3<f32>(rc_lin_to_log(o.x), rc_lin_to_log(o.y), rc_lin_to_log(o.z));
    }
    if (OP[p + 1u] != 0.0) {
        o = vec3<f32>(rc_eval_rev(p, 3u, o.x), rc_eval_rev(p, 3u, o.y), rc_eval_rev(p, 3u, o.z));
        o = vec3<f32>(rc_eval_rev(p, 0u, o.x), rc_eval_rev(p, 1u, o.y), rc_eval_rev(p, 2u, o.z));
    } else {
        o = vec3<f32>(rc_eval(p, 0u, o.x, o.x), rc_eval(p, 1u, o.y, o.y), rc_eval(p, 2u, o.z, o.z));
        o = vec3<f32>(rc_eval(p, 3u, o.x, o.x), rc_eval(p, 3u, o.y, o.y), rc_eval(p, 3u, o.z, o.z));
    }
    if (lin) {
        o = vec3<f32>(rc_log_to_lin(o.x), rc_log_to_lin(o.y), rc_log_to_lin(o.z));
    }
    return o;
}
