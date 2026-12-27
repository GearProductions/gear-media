//! A CLF / CTF `<Array>` whose `dim` gives fewer numbers than its op reads (`dim="3"` on a
//! Matrix, an empty one on a LUT) is refused with an error; it panicked, which in the viewer
//! ended the thread building the view: no grade and no message.

use gear_ocio::formats::{ctf, no_reference};

fn clf(op: &str) -> String {
    format!("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<ProcessList id=\"x\" compCLFversion=\"3\">\n{op}\n</ProcessList>\n")
}

fn refused(op: &str) {
    let text = clf(op);
    let r = std::panic::catch_unwind(|| ctf::read(&text, true, Default::default(), &no_reference).map(|_| ()));
    assert!(matches!(r, Ok(Err(_))), "refused, not a panic: {op}");
}

#[test]
fn an_array_dim_too_short_is_refused() {
    refused(r#"<Matrix inBitDepth="32f" outBitDepth="32f"><Array dim="3">0.5 0 0 0 0.5 0 0 0 0.5</Array></Matrix>"#);
    refused(r#"<Matrix inBitDepth="32f" outBitDepth="32f"><Array dim="">0.5 0 0 0 0.5 0 0 0 0.5</Array></Matrix>"#);
    refused(r#"<LUT1D inBitDepth="32f" outBitDepth="32f"><Array dim="">0 0.3 0.6 1</Array></LUT1D>"#);
    refused(r#"<LUT3D inBitDepth="32f" outBitDepth="32f"><Array dim="">0 0 0 1 1 1</Array></LUT3D>"#);
}

#[test]
fn arrays_with_their_dims_are_read() {
    for op in [
        r#"<Matrix inBitDepth="32f" outBitDepth="32f"><Array dim="3 3">0.5 0 0 0 0.5 0 0 0 0.5</Array></Matrix>"#,
        r#"<Matrix inBitDepth="32f" outBitDepth="32f"><Array dim="3 3 3">0.5 0 0 0 0.5 0 0 0 0.5</Array></Matrix>"#,
        r#"<LUT1D inBitDepth="32f" outBitDepth="32f"><Array dim="4 1">0 0.3 0.6 1</Array></LUT1D>"#,
        r#"<LUT1D inBitDepth="32f" outBitDepth="32f"><Array dim="4">0 0.3 0.6 1</Array></LUT1D>"#,
        r#"<LUT3D inBitDepth="32f" outBitDepth="32f"><Array dim="2 2 2 3">0 0 0 0 0 1 0 1 0 0 1 1 1 0 0 1 0 1 1 1 0 1 1 1</Array></LUT3D>"#,
    ] {
        assert!(ctf::read(&clf(op), true, Default::default(), &no_reference).is_ok(), "{op}");
    }
}

/// Sizes whose product wraps, and curves of an odd number of values, are refused, not a panic.
#[test]
fn sizes_past_what_a_number_holds_are_refused() {
    refused(r#"<LUT3D inBitDepth="32f" outBitDepth="32f"><Array dim="4194304 4194304 4194304 3"></Array></LUT3D>"#);
    refused(r#"<LUT1D inBitDepth="32f" outBitDepth="32f"><Array dim="6148914691236517206 3">0 1</Array></LUT1D>"#);
    let curve = r#"<ProcessList version="2" id="a"><GradingRGBCurve inBitDepth="32f" outBitDepth="32f" style="log"><Red><ControlPoints>0 0 0.5</ControlPoints></Red></GradingRGBCurve></ProcessList>"#;
    let r = std::panic::catch_unwind(|| ctf::read(curve, false, Default::default(), &no_reference).map(|_| ()));
    assert!(matches!(r, Ok(Err(_))), "refused, not a panic: {curve}");
}
