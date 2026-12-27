//! [`gear_ocio::cpu`] against OpenColorIO's default CPU processor: every op, every file format,
//! the built-in transforms, both ways, bit for bit but for the few in `tolerance`.
//! `cargo run --release -p reference -- record` writes the answers.

use gear_ocio::{build, config::Config, cpu, cpu::Processor, program::Programs};

const INPUTS: usize = 24;

#[test]
fn as_opencolorio() {
    compare(0.0);
}

/// What a computer without AVX2 and FMA runs: the same but for the LUTs, whose products and sums it
/// rounds one by one (OpenColorIO does so too there, and then gives these answers to the bit).
#[test]
fn as_opencolorio_without_avx2() {
    cpu::without_avx2(|| compare(1e-6));
}

fn compare(more: f32) {
    let (cfg, inputs, expected) = reference();
    let mut wrong = Vec::new();
    let mut expected = expected.as_chunks::<INPUTS>().0.iter();
    for (from, to, name) in transforms(&cfg) {
        let mut px = inputs.clone();
        processor(&cfg, from, to).apply(&mut px);
        let tolerance = tolerance(name).max(more);
        for ((x, y), want) in inputs.iter().zip(&px).zip(expected.next().unwrap()) {
            let largest = want.iter().fold(0f32, |m, v| m.max(v.abs()));
            // a power that mirrors makes a zero of NaN, with a sign no one decides
            let any_zero = x.iter().any(|v| v.is_nan() || v.abs() > 1e30);
            let ok = (0..3).all(|i| {
                let (a, b) = (y[i], want[i]);
                same(a, b) || any_zero && a == b || tolerance > 0.0 && (a - b).abs() <= tolerance * largest
            });
            if !ok {
                wrong.push(format!("{from} > {to} {x:?}: {y:?}, OpenColorIO {want:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{} differences\n{}", wrong.len(), wrong.join("\n"));
}

/// A pixel comes out the same whatever is beside it, in any place of a block.
#[test]
fn alone_or_among_others() {
    let (cfg, inputs, _) = reference();
    let check = || {
        for (from, to, _) in transforms(&cfg) {
            let p = processor(&cfg, from, to);
            let alone: Vec<[f32; 3]> = inputs.iter().map(|x| p.eval(*x)).collect();
            // two blocks and a part of a third
            let mut px: Vec<[f32; 3]> = inputs.iter().copied().cycle().take(150).collect();
            p.apply(&mut px);
            for (i, y) in px.iter().enumerate() {
                let want = alone[i % INPUTS];
                let ok = (0..3).all(|c| same(y[c], want[c]));
                assert!(ok, "{from} > {to} {:?}: {y:?} as pixel {i}, {want:?} alone", inputs[i % INPUTS]);
            }
        }
    };
    check();
    cpu::without_avx2(check);
}

/// The viewer's program of a grading op, on a ramp: the processor's values, less OpenColorIO's
/// fast powers.
#[test]
fn grading_in_the_viewer() {
    let (cfg, ..) = reference();
    let ramp = |i: usize| i as f32 * 0.00037 - 0.3;
    for (from, to, name) in transforms(&cfg) {
        // (a NaN control is not promised there)
        if !["gt_", "gc_", "hc_", "gp_", "ec_", "ec1_", "ec0_"].iter().any(|k| name.starts_with(k)) || name.contains("nan") {
            continue;
        }
        let mut ops = Vec::new();
        build::colorspace_names(&mut ops, &cfg, from, to, true).unwrap();
        let (p, view) = (Processor::new(&ops).unwrap(), Programs::single(&ops).unwrap());
        for x in (0..5000).map(|i| [ramp(i), ramp(4000 - i % 4000), ramp((i * 7) % 5000)]) {
            let (want, y) = (p.eval(x), view.run(0, x));
            let largest = want.iter().fold(0.1f32, |m, v| m.max(v.abs()));
            // (NaN on one side only is off too: the difference of the two is NaN, never over)
            let off = (0..3).any(|c| y[c].is_nan() != want[c].is_nan() || (y[c] - want[c]).abs() > 2e-3 * largest);
            assert!(!off, "{from} > {to} {x:?}: {y:?}, the processor {want:?}");
        }
    }
}

/// The same bits, or NaN both.
fn same(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan()
}

/// The config, the colours, and OpenColorIO's answers.
fn reference() -> (Config, Vec<[f32; 3]>, Vec<[f32; 3]>) {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/cpu");
    let cfg = Config::load(&format!("{dir}/ops.ocio")).unwrap();
    let bytes = std::fs::read(format!("{dir}/expected.f32")).unwrap();
    let values: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    let (inputs, expected) = values.as_chunks::<3>().0.split_at(INPUTS);
    assert_eq!(expected.len(), (cfg.colorspaces.len() - 1) * 2 * INPUTS);
    (cfg, inputs.to_vec(), expected.to_vec())
}

/// From the first space to each other one and back: from, to, the other one's name.
fn transforms(cfg: &Config) -> impl Iterator<Item = (&str, &str, &str)> {
    let names = cfg.colorspaces[1..].iter().map(|c| c.name.as_str());
    names.flat_map(|n| [("lin", n, n), (n, "lin", n)])
}

fn processor(cfg: &Config, from: &str, to: &str) -> Processor {
    let mut ops = Vec::new();
    build::colorspace_names(&mut ops, cfg, from, to, true).unwrap();
    Processor::new(&ops).unwrap()
}

/// The largest difference allowed, relative to the largest component. OpenColorIO works out the
/// matrices of its built-in displays from primaries, and here they are read from text: one
/// coefficient of these differs in its last bit. The powers and logarithms of version 1 exponents
/// and of generated tables are the platform's own: the answers were recorded on Windows.
fn tolerance(name: &str) -> f32 {
    match name.strip_prefix("bi_DISPLAY - CIE-XYZ-D65_to_") {
        Some("REC.1886-REC.2020" | "G2.6-P3-D65" | "DisplayP3" | "DisplayP3-HDR") => 1e-14,
        _ if cfg!(windows) => 0.0,
        _ => 1e-5,
    }
}
