// OCIO's GradingHueCurve on the GPU: `ocio_hue_curve(p, v)` with the block from `HueCurve::pack` at
// OP[p..]. `hue.rs` has the f32 mirror, statement for statement. Keep the two in step.
// Ported from OpenColorIO 2.6 (ops/gradinghuecurve), BSD-3-Clause, Copyright Contributors to the
// OpenColorIO Project.

// the curves: 0 hue-hue, 1 hue-sat, 2 hue-lum, 3 lum-sat, 4 sat-sat, 5 lum-lum, 6 sat-lum, 7 hue-fx

// (not quite `curve.wgsl`'s: OpenColorIO writes them out again here, and so does `hue.rs`)
fn hc_lin_to_log(x: f32) -> f32 {
    if (x < RC_XBRK) {
        return x * RC_GAIN + RC_OFFS;
    }
    return log2((x + RC_SHIFT) * RC_LOG_M);
}

fn hc_log_to_lin(y: f32) -> f32 {
    if (y < RC_YBRK) {
        return (y - RC_OFFS) / RC_GAIN;
    }
    return exp2(y) * (0.18 + RC_SHIFT) - RC_SHIFT;
}

// `std::max(low, v)`, which is `low` when v is NaN, and `std::min(v, high)`, which stays NaN: a curve
// with several points at one x can give one. The shader language leaves the choice for its own `max`
// and `min` to the graphics card.
fn hc_max(low: f32, v: f32) -> f32 {
    return select(low, v, v > low);
}

fn hc_min(v: f32, high: f32) -> f32 {
    return select(v, high, v > high);
}

fn hc_gain(p: u32, k: u32, x: f32) -> f32 {
    return hc_max(0.0, rc_eval(p, k, x, 1.0));
}

// the hue that curve k's value came from (hue-fx: that the hue plus the curve's value came from)
fn hc_hue_before(p: u32, k: u32, hue_in: f32) -> f32 {
    let h = p + 2u + k * 4u;
    let sets = u32(OP[h + 3u]);
    if (sets == 0u) {
        return hue_in;
    }
    let ko = p + u32(OP[h]);
    let kc = u32(OP[h + 1u]);
    let co = p + u32(OP[h + 2u]);
    let own = select(0.0, 1.0, k == 7u);
    let t = OP[ko + kc - 1u] - OP[ko + kc - 2u];
    let start = OP[co + sets * 2u] + own * OP[ko];
    let end = (OP[co + sets - 1u] * t + OP[co + sets * 2u - 1u]) * t + OP[co + sets * 3u - 1u] + own * OP[ko + kc - 1u];
    var hue = hue_in;
    if (hue < start) {
        hue += ceil(start - hue);
    } else if (hue > end) {
        hue -= ceil(hue - end);
    }
    var i = 0u;
    loop {
        if (i >= kc - 2u || hue < OP[co + sets * 2u + i + 1u] + own * OP[ko + i + 1u]) {
            break;
        }
        i += 1u;
    }
    let kn = OP[ko + i];
    return kn + rc_root(OP[co + i], OP[co + sets + i] + own, OP[co + sets * 2u + i] + own * kn - hue);
}

fn hc_forward(p: u32, mode: f32, v: vec3<f32>) -> vec3<f32> {
    let lin = mode == 0.0;
    var y = v.z;
    if (lin) {
        y = hc_lin_to_log(y);
    }
    let hue_sat = hc_gain(p, 1u, v.x);
    var hue_lum = hc_gain(p, 2u, v.x);
    var h = rc_eval(p, 0u, v.x, v.x);
    let s = hc_max(0.0, rc_eval(p, 4u, v.y, v.y)) * (hc_gain(p, 3u, y) * hue_sat);
    let sat_lum = hc_gain(p, 6u, s);
    y = rc_eval(p, 5u, y, y);
    // (less of the hue's gain on greys, which have no hue)
    hue_lum = 1.0 - (1.0 - hue_lum) * hc_min(s, 1.0);
    if (lin) {
        y = hc_log_to_lin(y);
    }
    if (mode == 1.0) {
        y = y + (hue_lum + sat_lum - 2.0) * 0.1;
    } else {
        y = y * hue_lum * sat_lum;
    }
    h = h - floor(h);
    return vec3<f32>(h + rc_eval(p, 7u, h, 0.0), s, y);
}

fn hc_reverse(p: u32, mode: f32, v: vec3<f32>) -> vec3<f32> {
    let lin = mode == 0.0;
    var h = hc_hue_before(p, 0u, hc_hue_before(p, 7u, v.x));
    h = h - floor(h);
    let hue_sat = hc_gain(p, 1u, h);
    var hue_lum = hc_gain(p, 2u, h);
    var s = hc_max(0.0, v.y);
    let sat_lum = hc_gain(p, 6u, s);
    hue_lum = 1.0 - (1.0 - hue_lum) * hc_min(s, 1.0);
    var y = v.z;
    if (mode == 1.0) {
        y = y - (hue_lum + sat_lum - 2.0) * 0.1;
    } else {
        y = y / hc_max(0.01, hue_lum * sat_lum);
    }
    if (lin) {
        y = hc_lin_to_log(y);
    }
    y = rc_eval_rev(p, 5u, y);
    s = s / hc_max(0.01, hc_gain(p, 3u, y) * hue_sat);
    s = hc_max(0.0, rc_eval_rev(p, 4u, s));
    if (lin) {
        y = hc_log_to_lin(y);
    }
    return vec3<f32>(h, s, y);
}

fn ocio_hue_curve(p: u32, v: vec3<f32>) -> vec3<f32> {
    let mode = OP[p];
    var o = v;
    let bypass = OP[p + 1u] != 0.0;
    if (!bypass) {
        o = ff_rgb_to_hsy(o, mode);
    }
    if (OP[p + 2u] != 0.0) {
        o = hc_reverse(p + 1u, mode, o);
    } else {
        o = hc_forward(p + 1u, mode, o);
    }
    if (!bypass) {
        o = ff_hsy_to_rgb(o, mode);
    }
    return o;
}
