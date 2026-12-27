//! Every third transform of the built-in configs, and all of the tests' own and of the built-in
//! transforms. `reference check` runs them all.

use reference::{Pair, builtins, check};

fn agrees(config: &str, every: usize) {
    let pair = Pair::load(config).unwrap().unwrap();
    let r = check(&pair, every);
    assert!(r.cases > 100 && r.shaded > 50 && r.passed(), "{r:#?}");
}

fn ours(config: &str, every: usize) {
    agrees(&format!("{}/../crates/gear-ocio/{config}", env!("CARGO_MANIFEST_DIR")), every);
}

#[test]
fn every_op_and_file_format() {
    ours("tests/cpu/ops.ocio", 1);
}

#[test]
fn aces_1_3() {
    ours("configs/studio-config-v1.0.0_aces-v1.3_ocio-v2.1.ocio", 3);
    ours("configs/studio-config-v2.2.0_aces-v1.3_ocio-v2.4.ocio", 3);
}

#[test]
fn aces_2_0() {
    ours("configs/cg-config-v4.0.0_aces-v2.0_ocio-v2.5.ocio", 3);
    ours("configs/studio-config-v4.0.0_aces-v2.0_ocio-v2.5.ocio", 3);
}

#[test]
fn aces_2_1() {
    ours("configs/cg-config-v5.0.0_aces-v2.1_ocio-v2.6.ocio", 3);
    ours("configs/studio-config-v5.0.0_aces-v2.1_ocio-v2.6.ocio", 3);
}

#[test]
fn every_builtin() {
    let registry = ocio::BuiltinTransformRegistry::get();
    let names = gear_ocio::builtins::names();
    assert_eq!(names.len(), registry.num_builtins());
    for i in 0..registry.num_builtins() {
        let style = std::str::from_utf8(registry.builtin_style(i).unwrap()).unwrap();
        assert!(names.iter().any(|n| n == style), "missing {style}");
    }
    let path = concat!(env!("CARGO_TARGET_TMPDIR"), "/builtins.ocio");
    std::fs::write(path, builtins()).unwrap();
    agrees(path, 1);
}
