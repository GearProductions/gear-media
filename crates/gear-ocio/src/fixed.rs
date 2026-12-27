//! OCIO's FixedFunction ops: ACES 1.x (red modifier, glow, dark to dim, gamut compression 1.3),
//! ACES 2.0 (output transform and its parts), Rec.2100 surround, HSV / HSY, xyY / u'v'Y / LUV,
//! PQ, gamma-log and double-log curves.
//!
//! Ported from OpenColorIO 2.6 (`ops/fixedfunction`), BSD-3-Clause, Copyright Contributors to the
//! OpenColorIO Project.

use anyhow::Result;

#[path = "fixed_impl.rs"]
mod imp;
pub(crate) use imp::{hsy_to_rgb, max, min, rgb_to_hsy};

/// The style of a fixed function, direction included (OCIO's `FixedFunctionOpData::Style`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FixedStyle {
    AcesRedMod03Fwd,
    AcesRedMod03Inv,
    AcesRedMod10Fwd,
    AcesRedMod10Inv,
    AcesGlow03Fwd,
    AcesGlow03Inv,
    AcesGlow10Fwd,
    AcesGlow10Inv,
    AcesDarkToDim10Fwd,
    AcesDarkToDim10Inv,
    AcesGamutComp13Fwd,
    AcesGamutComp13Inv,
    Rec2100SurroundFwd,
    Rec2100SurroundInv,
    RgbToHsv,
    HsvToRgb,
    XyzToXyy,
    XyyToXyz,
    XyzToUvy,
    UvyToXyz,
    XyzToLuv,
    LuvToXyz,
    LinToPq,
    PqToLin,
    LinToGammaLog,
    GammaLogToLin,
    LinToDoubleLog,
    DoubleLogToLin,
    AcesOutputTransform20Fwd,
    AcesOutputTransform20Inv,
    AcesRgbToJmh20,
    AcesJmhToRgb20,
    AcesRgbToHmj20,
    AcesHmjToRgb20,
    AcesTonescaleCompress20Fwd,
    AcesTonescaleCompress20Inv,
    AcesGamutCompress20Fwd,
    AcesGamutCompress20Inv,
    RgbToHsyLin,
    RgbToHsyLog,
    RgbToHsyVid,
    HsyLinToRgb,
    HsyLogToRgb,
    HsyVidToRgb,
}

use FixedStyle::*;

impl FixedStyle {
    /// The style in the other direction.
    pub fn inverse(self) -> FixedStyle {
        match self {
            AcesRedMod03Fwd => AcesRedMod03Inv,
            AcesRedMod03Inv => AcesRedMod03Fwd,
            AcesRedMod10Fwd => AcesRedMod10Inv,
            AcesRedMod10Inv => AcesRedMod10Fwd,
            AcesGlow03Fwd => AcesGlow03Inv,
            AcesGlow03Inv => AcesGlow03Fwd,
            AcesGlow10Fwd => AcesGlow10Inv,
            AcesGlow10Inv => AcesGlow10Fwd,
            AcesDarkToDim10Fwd => AcesDarkToDim10Inv,
            AcesDarkToDim10Inv => AcesDarkToDim10Fwd,
            AcesGamutComp13Fwd => AcesGamutComp13Inv,
            AcesGamutComp13Inv => AcesGamutComp13Fwd,
            Rec2100SurroundFwd => Rec2100SurroundInv,
            Rec2100SurroundInv => Rec2100SurroundFwd,
            RgbToHsv => HsvToRgb,
            HsvToRgb => RgbToHsv,
            XyzToXyy => XyyToXyz,
            XyyToXyz => XyzToXyy,
            XyzToUvy => UvyToXyz,
            UvyToXyz => XyzToUvy,
            XyzToLuv => LuvToXyz,
            LuvToXyz => XyzToLuv,
            LinToPq => PqToLin,
            PqToLin => LinToPq,
            LinToGammaLog => GammaLogToLin,
            GammaLogToLin => LinToGammaLog,
            LinToDoubleLog => DoubleLogToLin,
            DoubleLogToLin => LinToDoubleLog,
            AcesOutputTransform20Fwd => AcesOutputTransform20Inv,
            AcesOutputTransform20Inv => AcesOutputTransform20Fwd,
            AcesRgbToJmh20 => AcesJmhToRgb20,
            AcesJmhToRgb20 => AcesRgbToJmh20,
            AcesRgbToHmj20 => AcesHmjToRgb20,
            AcesHmjToRgb20 => AcesRgbToHmj20,
            AcesTonescaleCompress20Fwd => AcesTonescaleCompress20Inv,
            AcesTonescaleCompress20Inv => AcesTonescaleCompress20Fwd,
            AcesGamutCompress20Fwd => AcesGamutCompress20Inv,
            AcesGamutCompress20Inv => AcesGamutCompress20Fwd,
            RgbToHsyLin => HsyLinToRgb,
            RgbToHsyLog => HsyLogToRgb,
            RgbToHsyVid => HsyVidToRgb,
            HsyLinToRgb => RgbToHsyLin,
            HsyLogToRgb => RgbToHsyLog,
            HsyVidToRgb => RgbToHsyVid,
        }
    }

    /// The forward style named in a config's FixedFunctionTransform (`style: ACES_RedMod03`...),
    /// case-insensitive, before the transform's direction is applied.
    pub fn from_config_name(name: &str) -> Option<FixedStyle> {
        Some(match name.to_ascii_lowercase().as_str() {
            "aces_redmod03" => AcesRedMod03Fwd,
            "aces_redmod10" => AcesRedMod10Fwd,
            "aces_glow03" => AcesGlow03Fwd,
            "aces_glow10" => AcesGlow10Fwd,
            "aces_darktodim10" => AcesDarkToDim10Fwd,
            "aces_gamutcomp13" => AcesGamutComp13Fwd,
            "aces2_outputtransform" | "aces_outputtransform20" => AcesOutputTransform20Fwd,
            "aces2_rgb_to_jmh" | "aces_rgb_to_jmh20" => AcesRgbToJmh20,
            "aces2_rgb_to_hmj" => AcesRgbToHmj20,
            "aces2_tonescalecompress" | "aces_tonescalecompress20" => AcesTonescaleCompress20Fwd,
            "aces2_gamutcompress" | "aces_gamutcompress20" => AcesGamutCompress20Fwd,
            "rec2100_surround" | "rec2100surround" => Rec2100SurroundFwd,
            "rgb_to_hsv" => RgbToHsv,
            "xyz_to_xyy" => XyzToXyy,
            "xyz_to_uvy" => XyzToUvy,
            "xyz_to_luv" => XyzToLuv,
            "lin_to_pq" => LinToPq,
            "lin_to_gammalog" => LinToGammaLog,
            "lin_to_doublelog" => LinToDoubleLog,
            "rgb_to_hsy_lin" => RgbToHsyLin,
            "rgb_to_hsy_log" => RgbToHsyLog,
            "rgb_to_hsy_vid" => RgbToHsyVid,
            _ => return None,
        })
    }

    /// The style as CTF names it (`<FixedFunction style="...">`), case-insensitive.
    pub fn from_ctf_name(name: &str) -> Option<FixedStyle> {
        Some(match name.to_ascii_lowercase().as_str() {
            "redmod03fwd" => AcesRedMod03Fwd,
            "redmod03rev" => AcesRedMod03Inv,
            "redmod10fwd" => AcesRedMod10Fwd,
            "redmod10rev" => AcesRedMod10Inv,
            "glow03fwd" => AcesGlow03Fwd,
            "glow03rev" => AcesGlow03Inv,
            "glow10fwd" => AcesGlow10Fwd,
            "glow10rev" => AcesGlow10Inv,
            "darktodim10" => AcesDarkToDim10Fwd,
            "dimtodark10" => AcesDarkToDim10Inv,
            "gamutcomp13fwd" => AcesGamutComp13Fwd,
            "gamutcomp13rev" => AcesGamutComp13Inv,
            "acesoutputtransform20fwd" => AcesOutputTransform20Fwd,
            "acesoutputtransform20inv" => AcesOutputTransform20Inv,
            "rgb_to_jmh_20" => AcesRgbToJmh20,
            "jmh_to_rgb_20" => AcesJmhToRgb20,
            "rgb_to_hmj_20" => AcesRgbToHmj20,
            "hmj_to_rgb_20" => AcesHmjToRgb20,
            "tonescalecompress20fwd" => AcesTonescaleCompress20Fwd,
            "tonescalecompress20inv" => AcesTonescaleCompress20Inv,
            "gamutcompress20fwd" => AcesGamutCompress20Fwd,
            "gamutcompress20inv" => AcesGamutCompress20Inv,
            "rec2100surroundfwd" => Rec2100SurroundFwd,
            "rec2100surroundrev" => Rec2100SurroundInv,
            "rgb_to_hsv" => RgbToHsv,
            "hsv_to_rgb" => HsvToRgb,
            "xyz_to_xyy" => XyzToXyy,
            "xyy_to_xyz" => XyyToXyz,
            "xyz_to_uvy" => XyzToUvy,
            "uvy_to_xyz" => UvyToXyz,
            "xyz_to_luv" => XyzToLuv,
            "luv_to_xyz" => LuvToXyz,
            "lin_to_pq" => LinToPq,
            "pq_to_lin" => PqToLin,
            "lin_to_gamma_log" => LinToGammaLog,
            "gamma_log_to_lin" => GammaLogToLin,
            "lin_to_double_log" => LinToDoubleLog,
            "double_log_to_lin" => DoubleLogToLin,
            "rgb_to_hsy_lin" => RgbToHsyLin,
            "rgb_to_hsy_log" => RgbToHsyLog,
            "rgb_to_hsy_vid" => RgbToHsyVid,
            "hsy_lin_to_rgb" => HsyLinToRgb,
            "hsy_log_to_rgb" => HsyLogToRgb,
            "hsy_vid_to_rgb" => HsyVidToRgb,
            _ => return None,
        })
    }
}

/// A fixed function and its parameters (as the config or CTF gives them).
#[derive(Clone, Debug, PartialEq)]
pub struct Fixed {
    pub style: FixedStyle,
    pub params: Vec<f64>,
}

impl Fixed {
    /// Checks the parameter count and ranges as OCIO does.
    pub fn new(style: FixedStyle, params: Vec<f64>) -> Result<Fixed> {
        imp::validate(style, &params)?;
        Ok(Fixed { style, params })
    }

    pub fn inverse(&self) -> Result<Fixed> {
        Ok(Fixed {
            style: self.style.inverse(),
            params: self.params.clone(),
        })
    }
}

/// The style's id in the GPU program and the parameter block the shader's `ocio_fixed` reads.
pub fn pack(f: &Fixed) -> Result<(u32, Vec<f32>)> {
    imp::pack(f)
}

/// f32 mirror of the shader's `ocio_fixed(style, p, v)`, reading the same block.
pub fn eval(style: u32, p: &[f32], v: [f32; 3]) -> [f32; 3] {
    imp::eval(style, p, v)
}
