//! What a config offers and refuses.

use gear_ocio::config::{Config, Reference};
use gear_ocio::cpu::Processor;
use gear_ocio::{build, ops::Op};
use std::io::Write;
use std::path::PathBuf;

/// A folder of this test's own, emptied first.
fn folder(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("gear-ocio-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn ops(cfg: &Config, from: &str, to: &str) -> anyhow::Result<Vec<Op>> {
    let mut o = Vec::new();
    build::colorspace_names(&mut o, cfg, from, to, true)?;
    Ok(o)
}

fn space(transform: &str) -> String {
    format!(
        "ocio_profile_version: 2.5\nsearch_path: luts\nroles: {{default: lin}}\ndisplays: {{d: [!<View> {{name: v, colorspace: lin}}]}}\n\
         colorspaces:\n  - !<ColorSpace> {{name: lin}}\n  - !<ColorSpace>\n    name: x\n    to_scene_reference: {transform}\n"
    )
}

/// A zip of stored files.
fn zip(files: &[(&str, &[u8])]) -> Vec<u8> {
    let (mut out, mut dir) = (Vec::new(), Vec::new());
    let u16 = |v: usize| (v as u16).to_le_bytes();
    let u32 = |v: usize| (v as u32).to_le_bytes();
    for (name, data) in files {
        let at = out.len();
        let sizes = [u32(0), u32(data.len()), u32(data.len())].concat();
        let head = [&[20, 0, 0, 0, 0, 0, 0, 0, 0, 0][..], &sizes, &u16(name.len()), &u16(0)].concat();
        out.extend([b"PK\x03\x04", &head[..], name.as_bytes(), data].concat());
        dir.extend([b"PK\x01\x02\x14\x00", &head[..], &[0; 10], &u32(at), name.as_bytes()].concat());
    }
    let end = [
        &b"PK\x05\x06\0\0\0\0"[..],
        &u16(files.len()),
        &u16(files.len()),
        &u32(dir.len()),
        &u32(out.len()),
        &u16(0),
    ]
    .concat();
    out.write_all(&[dir, end].concat()).unwrap();
    out
}

#[test]
fn archive() {
    let d = folder("archive");
    let config = space("!<FileTransform> {src: a.spi1d}");
    let lut = b"Version 1\nFrom 0 1\nLength 2\nComponents 1\n{\n0\n0.5\n}\n";
    let path = d.join("show.ocioz");
    std::fs::write(&path, zip(&[("config.ocio", config.as_bytes()), ("luts/a.spi1d", lut)])).unwrap();
    let cfg = Config::load(&path.to_string_lossy()).unwrap();
    let p = Processor::new(&ops(&cfg, "x", "lin").unwrap()).unwrap();
    assert_eq!(p.eval([0.0, 0.5, 1.0]), [0.0, 0.25, 0.5]);

    // another LUT in the same place
    let other = b"Version 1\nFrom 0 1\nLength 2\nComponents 1\n{\n0\n0.25\n}\n";
    std::fs::write(&path, zip(&[("config.ocio", config.as_bytes()), ("luts/a.spi1d", other)])).unwrap();
    let cfg = Config::load(&path.to_string_lossy()).unwrap();
    let p = Processor::new(&ops(&cfg, "x", "lin").unwrap()).unwrap();
    assert_eq!(p.eval([0.0, 0.5, 1.0]), [0.0, 0.125, 0.25]);

    // the file a config names is not in it
    std::fs::write(&path, zip(&[("config.ocio", config.as_bytes())])).unwrap();
    let cfg = Config::load(&path.to_string_lossy()).unwrap();
    assert!(ops(&cfg, "x", "lin").is_err());
    std::fs::write(&path, b"not a zip").unwrap();
    assert!(Config::load(&path.to_string_lossy()).is_err());
    std::fs::remove_dir_all(d).unwrap();
}

/// What is not supported is an error that names it, never a transform that does nothing.
#[test]
fn refusals() {
    let d = folder("refusals");
    std::fs::create_dir(d.join("luts")).unwrap();
    for (name, text) in [
        (
            "ref.ctf",
            r#"<ProcessList version="2" id="a"><Reference path="ref.ctf" inBitDepth="32f" outBitDepth="32f"/></ProcessList>"#,
        ),
        (
            "tone.ctf",
            r#"<ProcessList version="1.8" id="a"><GradingTone style="log" inBitDepth="32f" outBitDepth="32f"/></ProcessList>"#,
        ),
        (
            "whites.ctf",
            r#"<ProcessList version="2" id="a"><GradingTone style="log" inBitDepth="32f" outBitDepth="32f"><Whites rgb="1 1 1" master="1" start="0.4"/></GradingTone></ProcessList>"#,
        ),
        (
            "hue.ctf",
            r#"<ProcessList version="2.4" id="a"><GradingHueCurve style="log" inBitDepth="32f" outBitDepth="32f"/></ProcessList>"#,
        ),
        (
            "slopes.ctf",
            r#"<ProcessList version="2.5" id="a"><GradingHueCurve style="log" inBitDepth="32f" outBitDepth="32f"><HueSat><ControlPoints>0 1 0.5 1.2</ControlPoints><Slopes>0</Slopes></HueSat></GradingHueCurve></ProcessList>"#,
        ),
        (
            "alias.ctf",
            r#"<ProcessList version="2" id="a"><Reference alias="currentMonitor" inBitDepth="32f" outBitDepth="32f"/></ProcessList>"#,
        ),
        ("empty.clf", r#"<ProcessList compCLFversion="3" id="a"/>"#),
        (
            "old.clf",
            r#"<ProcessList id="a"><Matrix inBitDepth="32f" outBitDepth="32f"><Array dim="3 3">1 0 0 0 1 0 0 0 1</Array></Matrix></ProcessList>"#,
        ),
        (
            "both.ctf",
            r#"<ProcessList compCLFversion="3" version="2" id="a"><Matrix inBitDepth="32f" outBitDepth="32f"><Array dim="3 3">1 0 0 0 1 0 0 0 1</Array></Matrix></ProcessList>"#,
        ),
        (
            "noid.ctf",
            r#"<ProcessList version="2"><Matrix inBitDepth="32f" outBitDepth="32f"><Array dim="3 3">1 0 0 0 1 0 0 0 1</Array></Matrix></ProcessList>"#,
        ),
        (
            "nodepth.ctf",
            r#"<ProcessList version="2" id="a"><Matrix inBitDepth="32f"><Array dim="3 3">1 0 0 0 1 0 0 0 1</Array></Matrix></ProcessList>"#,
        ),
        (
            "depths.ctf",
            r#"<ProcessList version="2" id="a"><Matrix inBitDepth="32f" outBitDepth="16f"><Array dim="3 3">1 0 0 0 1 0 0 0 1</Array></Matrix><Matrix inBitDepth="8i" outBitDepth="32f"><Array dim="3 3">1 0 0 0 1 0 0 0 1</Array></Matrix></ProcessList>"#,
        ),
        (
            "a.ccc",
            r#"<ColorCorrectionCollection><ColorCorrection id="one"><SatNode><Saturation>0.5</Saturation></SatNode></ColorCorrection></ColorCorrectionCollection>"#,
        ),
        ("a.lut", "a LUT of some kind\n"),
        (
            "halfinv.ctf",
            r#"<ProcessList version="2" id="a"><InverseLUT1D inBitDepth="32f" outBitDepth="32f" halfDomain="true"><Array dim="2 1">0 1</Array></InverseLUT1D></ProcessList>"#,
        ),
        (
            "half.ctf",
            r#"<ProcessList version="2" id="a"><LUT1D inBitDepth="32f" outBitDepth="32f" halfDomain="true"><Array dim="2 1">0 1</Array></LUT1D></ProcessList>"#,
        ),
        ("a.xyz", "0 0 0\n"),
    ] {
        std::fs::write(d.join("luts").join(name), text).unwrap();
    }
    for (transform, says) in [
        ("!<GradingToneTransform> {style: log, s_contrast: 2}", "s-contrast"),
        (
            "!<GradingToneTransform> {style: log, whites: {rgb: [1, 1, 2], master: 1, start: 0.4, width: 0.5}}",
            "whites",
        ),
        (
            "!<GradingToneTransform> {style: log, shadows: {rgb: [1, 1, 1], master: 1, start: 0.4, pivot: 0.5}}",
            "pivot",
        ),
        (
            "!<GradingToneTransform> {style: log, blacks: {rgb: [1, 1, 1], master: 1, start: 0.4}}",
            "blacks",
        ),
        ("!<GradingHueCurveTransform> {style: log, hsy_transform: hsy}", "hsy_transform"),
        (
            "!<GradingHueCurveTransform> {style: log, hue_sat: {control_points: [0.5, 1, 0.4, 1]}}",
            "hue_sat",
        ),
        (
            "!<GradingHueCurveTransform> {style: log, hue_hue: {control_points: [0, 0, 0.5, 1.2]}}",
            "hue_hue",
        ),
        (
            "!<GradingRGBCurveTransform> {style: log, red: {control_points: [0, 0, 0.5, 0.6, 1, 0.5]}}",
            "control point",
        ),
        ("!<GradingPrimaryTransform> {style: log, gamma: {rgb: [0, 1, 1], master: 1}}", "gamma"),
        ("!<ExponentTransform> {value: 0}", "exponent"),
        ("!<LogTransform> {base: 1}", "base"),
        (
            "!<RangeTransform> {min_in_value: 1, max_in_value: 0, min_out_value: 0, max_out_value: 1}",
            "range",
        ),
        (
            "!<RangeTransform> {min_in_value: 0.5, max_in_value: 0.5, min_out_value: 0, max_out_value: 1, direction: inverse}",
            "range",
        ),
        ("!<AllocationTransform> {allocation: uniform, vars: [0.5, 0.5]}", "allocation"),
        ("!<AllocationTransform> {allocation: lg2, vars: [2, 2], direction: inverse}", "allocation"),
        ("!<CDLTransform> {slope: [-1, 1, 1]}", "slope"),
        ("!<FileTransform> {src: a.ccc, cccid: other}", "other"),
        ("!<FileTransform> {src: empty.clf}", "no operation"),
        ("!<FileTransform> {src: none.cube}", "none.cube"),
        ("!<FileTransform> {src: old.clf}", "no compCLFversion"),
        ("!<FileTransform> {src: both.ctf}", "both"),
        ("!<FileTransform> {src: noid.ctf}", "no id"),
        ("!<FileTransform> {src: nodepth.ctf}", "no outBitDepth"),
        ("!<FileTransform> {src: depths.ctf}", "op before"),
        ("!<FileTransform> {src: ref.ctf}", "ref.ctf"),
        ("!<FileTransform> {src: tone.ctf}", "GradingTone"),
        ("!<FileTransform> {src: whites.ctf}", "width"),
        ("!<FileTransform> {src: hue.ctf}", "GradingHueCurve"),
        ("!<FileTransform> {src: slopes.ctf}", "slopes"),
        ("!<FileTransform> {src: alias.ctf}", "currentMonitor"),
        ("!<FileTransform> {src: a.lut}", "Discreet"),
        ("!<FileTransform> {src: a.xyz}", ".xyz"),
        ("!<FileTransform> {src: halfinv.ctf}", "65536"),
        ("!<FileTransform> {src: half.ctf}", "65536"),
    ] {
        let r = Config::parse(&space(transform), &d).and_then(|cfg| ops(&cfg, "x", "lin"));
        let e = r.expect_err(transform);
        assert!(format!("{e:#}").contains(says), "{transform}: {e:#}");
    }
    // OpenColorIO has the hue curves from config version 2.5
    let hue = space("!<GradingHueCurveTransform> {style: log}");
    let at = |version: &str| {
        let text = hue.lines().map(|l| if l.starts_with("ocio_profile_version") { version } else { l });
        let cfg = Config::parse(&text.collect::<Vec<_>>().join("\n"), &d).unwrap();
        ops(&cfg, "x", "lin")
    };
    assert!(at("ocio_profile_version: 2.5").is_ok());
    assert!(format!("{:#}", at("ocio_profile_version: 2.4").unwrap_err()).contains("2.5"));
    std::fs::remove_dir_all(d).unwrap();
}

/// A highlight that lands a rounding above the display's peak. OpenColorIO 2.5.2 takes a power of
/// the small negative number left and gives black for this colour, among white neighbours.
#[test]
fn a_highlight_at_the_peak_is_not_black() {
    let style = "ACES-OUTPUT - ACES2065-1_to_CIE-XYZ-D65 - HDR-108nit-P3-D60-in-P3-D65_2.0";
    let d = folder("peak");
    let cfg = Config::parse(&space(&format!("!<BuiltinTransform> {{style: {style}}}")), &d).unwrap();
    let p = Processor::new(&ops(&cfg, "x", "lin").unwrap()).unwrap();
    let v = p.eval([276.37958, 265.99783, 104.20786]);
    assert!(v.iter().all(|x| (0.98..1.06).contains(x)), "{v:?}");
    std::fs::remove_dir_all(d).unwrap();
}

/// A key without a value is as good as not there: the space keeps its reference, by the list it is
/// in, and a view transform needs a transform of one kind.
#[test]
fn references() {
    let matrix = |r: f32| format!("!<MatrixTransform> {{matrix: [{r},0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]}}");
    let parse = |display: &str, scene: &str, view: &str| {
        let text = space(&matrix(2.0)).replace("colorspaces:\n", &format!("view_transforms:\n  - !<ViewTransform>\n    name: w\n{view}\ndisplay_colorspaces:\n  - !<ColorSpace>\n    name: d\n{display}\ncolorspaces:\n"));
        Config::parse(&format!("{text}{scene}\n"), &PathBuf::new())
    };
    let one = |k: &str| format!("    {k}: {}", matrix(3.0));
    let (display, view) = (one("from_display_reference"), one("from_scene_reference"));

    let cfg = parse(
        "    to_display_reference:",
        "    to_display_reference:",
        &format!("{view}\n    to_display_reference: ~"),
    )
    .unwrap();
    assert_eq!(cfg.colorspace("d").unwrap().reference, Reference::Display);
    assert_eq!(cfg.colorspace("x").unwrap().reference, Reference::Scene);
    assert_eq!(cfg.view_transforms[0].reference, Reference::Scene);
    // the later name for the same
    let cfg = parse(&display, &one("to_reference"), &view).unwrap();
    let p = Processor::new(&ops(&cfg, "x", "lin").unwrap()).unwrap();
    assert_eq!(p.eval([1.0; 3]), [3.0, 1.0, 1.0]);

    for (display, scene, view, says) in [
        (&display, "", "    to_display_reference:", "no transform"),
        (&display, "", &format!("{view}\n{display}")[..], "both"),
        (&view, "", &view, "from_scene_reference"),
        (&display, &display, &view, "from_display_reference"),
    ] {
        let e = parse(display, scene, view).expect_err(says);
        assert!(format!("{e:#}").contains(says), "{e:#}");
    }
}

#[test]
fn linear_spaces() {
    let linear = |t: &str| {
        let cfg = Config::parse(&space(t), &PathBuf::new()).unwrap();
        build::is_linear(&cfg, cfg.colorspace("x").unwrap(), Reference::Scene).unwrap()
    };
    assert!(linear("!<MatrixTransform> {matrix: [0.9,0.1,0,0, 0,1,0,0, 0,0,2,0, 0,0,0,1]}"));
    assert!(!linear("!<MatrixTransform> {offset: [0.1, 0, 0, 0]}"));
    assert!(!linear("!<ExponentTransform> {value: 2.2}"));
    let cfg = Config::load("ocio://cg-config-latest").unwrap();
    let is = |n: &str| build::is_linear(&cfg, cfg.colorspace(n).unwrap(), Reference::Scene).unwrap();
    assert!(is("ACEScg") && !is("ACEScct") && !is("sRGB - Display"));
}
