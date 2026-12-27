//! `.3dl` LUTs (Flame / Lustre): integer code values, an optional 1D shaper line (more than three
//! integers, dropped when it is close to an identity), the 3D LUT blue fastest. The bit depths
//! are guessed from the largest values (8, 10, 12 or 16 bits), as OpenColorIO does.
//!
//! Ported from OpenColorIO 2.5 (`FileFormat3DL.cpp`), BSD-3-Clause, Copyright Contributors to the
//! OpenColorIO Project.

use super::cube::text::*;
use crate::ops::{BitDepth, Op};
use anyhow::{Result, bail};

/// Values below this are not a .3dl (probably a float format that looks alike).
const LOWEST_PLAUSIBLE_MAX: i32 = 128;

/// Bit depth from the largest value, allowing 2x overshoot; 14 bits counts as 16.
fn likely_bit_depth(max: i32) -> BitDepth {
    match max {
        ..=511 => BitDepth::U8,
        512..=2047 => BitDepth::U10,
        2048..=8191 => BitDepth::U12,
        _ => BitDepth::U16,
    }
}

/// The shaper is an identity when each entry is within 2 codes of the ramp (OCIO's loose test).
fn is_identity(shaper: &[i32], depth: BitDepth) -> bool {
    let step = depth.max_value() as f32 / (shaper.len() as f32 - 1.0);
    shaper.iter().enumerate().all(|(i, &v)| (i as f32 * step - v as f32).abs() < 2.0)
}

pub fn read(text: &str) -> Result<Vec<Op>> {
    let mut lines = CLines::new(text);
    let mut shaper: Vec<i32> = Vec::new();
    let mut raw3d: Vec<[i32; 3]> = Vec::new();
    let mut max3d = 0i32;
    let mut n = 0;
    while lines.good {
        let line = lines.getline();
        n += 1;
        let parts: Vec<&str> = split_ws(trim(line)).collect();
        let Some(first) = parts.first() else { continue };
        if first.starts_with('#') {
            continue;
        }
        if first.starts_with('<') {
            bail!("line {n} starts with '<' (XML?)");
        }
        // keywords (3DMESH, Mesh, gamma, LUT8...) and other text are skipped
        let Some(ints) = parts.iter().map(|p| string_to_int(p, true)).collect::<Option<Vec<i32>>>() else {
            continue;
        };
        match ints.len() {
            4.. if shaper.is_empty() => shaper = ints,
            4.. => bail!("more than one shaper LUT (line {n})"),
            3 => {
                max3d = max3d.max(ints[0]).max(ints[1]).max(ints[2]);
                raw3d.push([ints[0], ints[1], ints[2]]);
            }
            _ => bail!("line {n} has fewer than 3 values"),
        }
    }
    if raw3d.is_empty() && shaper.is_empty() {
        bail!("no shaper LUT nor 3D LUT");
    }
    let mut ops = Vec::new();
    if !shaper.is_empty() {
        let max = shaper.iter().copied().fold(0, i32::max);
        if max < LOWEST_PLAUSIBLE_MAX {
            bail!("the largest shaper LUT value, {max}, is too low for a .3dl");
        }
        let depth = likely_bit_depth(max);
        if !is_identity(&shaper, depth) {
            let scale = depth.max_value() as f32;
            ops.push(lut1d(shaper.iter().map(|&v| [v as f32 / scale; 3]).collect(), depth)?);
        }
    }
    if !raw3d.is_empty() {
        if max3d < LOWEST_PLAUSIBLE_MAX {
            bail!("the largest 3D LUT value, {max3d}, is too low for a .3dl");
        }
        let depth = likely_bit_depth(max3d);
        let count = raw3d.len();
        let edge = (count as f32).powf(1.0 / 3.0).round() as usize;
        if edge * edge * edge != count {
            bail!("{count} entries do not make a cube (nearest edge {edge})");
        }
        let scale = depth.max_value() as f32;
        // the file is blue fastest
        let mut values = vec![[0f32; 3]; count];
        for (i, v) in raw3d.iter().enumerate() {
            let (r, g, b) = (i / (edge * edge), (i / edge) % edge, i % edge);
            values[(b * edge + g) * edge + r] = v.map(|c| c as f32 / scale);
        }
        ops.push(lut3d_red_fastest(edge as i64, values, depth)?);
    }
    if ops.is_empty() {
        bail!("only an identity shaper LUT");
    }
    Ok(ops)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cube(shaper: &str, max: i32) -> String {
        let mut t = format!("# c\n3DMESH\nMesh 1 12\n{shaper}\n");
        for r in 0..2 {
            for g in 0..2 {
                for b in 0..2 {
                    t += &format!("{} {} {}\n", r * max, g * max, b * max / 2);
                }
            }
        }
        t + "LUT8\ngamma 1.0\n"
    }

    #[test]
    fn depths_and_order() {
        let ops = read(&cube("0 341 682 1023", 4095)).unwrap();
        assert_eq!(ops.len(), 1, "identity 10-bit shaper dropped");
        let Op::Lut3d(l) = &ops[0] else { panic!() };
        assert_eq!((l.n, l.file_depth), (2, BitDepth::U12));
        assert_eq!(l.values[1], [1.0, 0.0, 0.0]);
        assert_eq!(l.values[4], [0.0, 0.0, 2047.0 / 4095.0]);
        let ops = read(&cube("0 100 1023 1023", 1023)).unwrap();
        let Op::Lut1d(s) = &ops[0] else { panic!() };
        assert_eq!((s.len(), s.values[1][0], s.file_depth), (4, 100.0 / 1023.0, BitDepth::U10));
        // 14-bit range counts as 16 bits
        let ops = read(&cube("0 4000 8000 16000", 16000)).unwrap();
        let (Op::Lut1d(s), Op::Lut3d(l)) = (&ops[0], &ops[1]) else { panic!() };
        assert_eq!((s.file_depth, l.file_depth), (BitDepth::U16, BitDepth::U16));
    }

    #[test]
    fn malformed() {
        assert!(read(&cube("0 341 682 1023", 100)).is_err());
        assert!(read("0 0 0\n1023 1023\n").is_err());
        assert!(read("<xml>\n").is_err());
        assert!(read("0 1023\n0 0 0\n1 1 1\n").is_err());
    }
}
