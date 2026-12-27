// OCIO's GradingTone on the GPU: `ocio_tone(p, v)` with the block from `Tone::pack` at OP[p..].
// `tone::eval` is the f32 mirror, statement for statement. Keep the two in step.
// Ported from OpenColorIO 2.5 (ops/gradingtone), BSD-3-Clause, Copyright Contributors to the
// OpenColorIO Project.

// a curve of n pieces at v
fn gt_curve(p: u32, n: u32, v: f32) -> f32 {
    var q = p;
    for (var i = 1u; i < n; i++) {
        let next = p + i * 5u;
        if (v < select(OP[next + 1u], OP[next + 4u], OP[next] != 0.0)) {
            break;
        }
        q = next;
    }
    if (OP[q] != 0.0) {
        return OP[q + 1u] + rc_root(OP[q + 2u], OP[q + 3u], OP[q + 4u] - v);
    }
    let u = v - OP[q + 1u];
    return (OP[q + 2u] * u + OP[q + 3u]) * u + OP[q + 4u];
}

fn ocio_tone(p: u32, v: vec3<f32>) -> vec3<f32> {
    let lin = OP[p] != 0.0;
    var o = v;
    if (lin) {
        o = vec3<f32>(rc_lin_to_log(o.x), rc_lin_to_log(o.y), rc_lin_to_log(o.z));
    }
    let count = u32(OP[p + 1u]);
    var q = p + 2u;
    for (var i = 0u; i < count; i++) {
        let channel = u32(OP[q]);
        let n = u32(OP[q + 1u]);
        if (channel == 0u || channel == 3u) { o.x = gt_curve(q + 2u, n, o.x); }
        if (channel == 1u || channel == 3u) { o.y = gt_curve(q + 2u, n, o.y); }
        if (channel == 2u || channel == 3u) { o.z = gt_curve(q + 2u, n, o.z); }
        q += 2u + n * 5u;
    }
    if (lin) {
        o = vec3<f32>(rc_log_to_lin(o.x), rc_log_to_lin(o.y), rc_log_to_lin(o.z));
    }
    return min(o, vec3<f32>(65504.0));
}
