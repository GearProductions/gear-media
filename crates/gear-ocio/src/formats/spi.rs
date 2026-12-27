//! Sony Pictures Imageworks formats: `.spi1d` (1D LUT with a `From` input range; 1, 2 or 3
//! components), `.spi3d` (3D LUT with explicit indices) and `.spimtx` (3x4 matrix, offsets in
//! 16-bit code values).
//!
//! Ported from OpenColorIO 2.5 (`FileFormatSpi1D.cpp`, `FileFormatSpi3D.cpp`, `FileFormatSpiMtx.cpp`),
//! BSD-3-Clause, Copyright Contributors to the OpenColorIO Project.

use super::cube::text::*;
use crate::ops::{BitDepth, Matrix, Op};
use anyhow::{Result, anyhow, bail};

pub fn read_1d(text: &str) -> Result<Vec<Op>> {
    let mut lines = CLines::new(text);
    let (mut version, mut length, mut components) = (-1i64, -1i64, -1i64);
    let (mut from_min, mut from_max) = (0f32, 1f32);
    // header: until a line starting with '{'
    loop {
        let h = lines.getline();
        if let Some(rest) = h.strip_prefix("Version") {
            version = Scan::new(rest).int().ok_or_else(|| anyhow!("invalid 'Version' tag: '{h}'"))?;
            if version != 1 {
                bail!("only format version 1 supported: '{h}'");
            }
        } else if let Some(rest) = h.strip_prefix("From") {
            let t: Vec<&str> = split_ws(rest).take(2).collect();
            let v = (t.len() == 2).then(|| Some((parse_f32(t[0])?, parse_f32(t[1])?))).flatten();
            (from_min, from_max) = v.ok_or_else(|| anyhow!("invalid 'From' tag: '{h}'"))?;
        } else if let Some(rest) = h.strip_prefix("Components") {
            components = Scan::new(rest).int().ok_or_else(|| anyhow!("invalid 'Components' tag: '{h}'"))?;
        } else if let Some(rest) = h.strip_prefix("Length") {
            length = Scan::new(rest).int().ok_or_else(|| anyhow!("invalid 'Length' tag: '{h}'"))?;
        }
        if !lines.good || h.starts_with('{') {
            break;
        }
    }
    if version == -1 {
        bail!("could not find the 'Version' tag");
    }
    if length == -1 {
        bail!("could not find the 'Length' tag");
    }
    if components == -1 {
        bail!("could not find the 'Components' tag");
    }
    if !(0..=3).contains(&components) {
        bail!("Components must be 1, 2 or 3");
    }
    if !(2..=1024 * 1024).contains(&length) {
        bail!("a 1D LUT needs 2 to 1048576 entries (Length {length})");
    }
    let mut values: Vec<[f32; 3]> = Vec::with_capacity(length as usize);
    let mut line = lines.getline();
    // a last line without a line feed is not read, as OCIO's loop on `istream.good()`
    while lines.good {
        let t = trim(line);
        if t.eq_ignore_ascii_case("}") {
            break;
        }
        if !t.is_empty() {
            let tokens: Vec<&str> = split_ws(line).take(4).collect();
            if tokens.len() as i64 != components {
                bail!("malformed LUT line, expected {components} components: '{t}'");
            }
            if values.len() as i64 >= length {
                bail!("too many entries");
            }
            let mut v = [0f32; 3];
            for (i, tok) in tokens.iter().enumerate() {
                v[i] = parse_f32(tok).ok_or_else(|| anyhow!("malformed LUT line: '{t}'"))?;
            }
            // one component: x x x; two: x y 0
            if components == 1 {
                v = [v[0]; 3];
            }
            values.push(v);
        }
        line = lines.getline();
    }
    if values.len() as i64 != length {
        bail!("not enough entries found");
    }
    let mut ops: Vec<Op> = min_max([from_min as f64; 3], [from_max as f64; 3]).into_iter().collect();
    ops.push(lut1d(values, BitDepth::F32)?);
    Ok(ops)
}

pub fn read_3d(text: &str) -> Result<Vec<Op>> {
    let mut lines = CLines::new(text);
    let first = lines.getline();
    if !first.to_ascii_lowercase().starts_with("spilut") {
        bail!("not a spilut file: expected 'SPILUT', found '{first}'");
    }
    lines.getline();
    let sizes = lines.getline();
    let mut s = Scan::new(sizes);
    let (r, g, b) = (s.int(), s.int(), s.int());
    let (Some(r), Some(g), Some(b)) = (r, g, b) else {
        bail!("error reading the LUT size: '{sizes}'")
    };
    if r != g || r != b {
        bail!("LUT size should be the same for all components: '{sizes}'");
    }
    if !(1..=129).contains(&r) {
        bail!("3D LUT size {r} not in 1..129");
    }
    let n = r as usize;
    let mut values = vec![[0f32; 3]; n * n * n];
    let mut defined = vec![false; n * n * n];
    let mut remaining = n * n * n;
    while lines.good && remaining > 0 {
        let line = lines.getline();
        let mut s = Scan::new(line);
        let (Some(ri), Some(gi), Some(bi)) = (s.int(), s.int(), s.int()) else {
            continue;
        };
        let (Some(rv), Some(gv), Some(bv)) = (s.token(), s.token(), s.token()) else {
            continue;
        };
        let (Some(rv), Some(gv), Some(bv)) = (parse_f32(rv), parse_f32(gv), parse_f32(bv)) else {
            bail!("a color value cannot be parsed as a floating-point triplet: '{line}'")
        };
        let range = 0..n as i64;
        if !range.contains(&ri) || !range.contains(&gi) || !range.contains(&bi) {
            bail!("a LUT entry ({ri} {gi} {bi}) falls outside of the cube");
        }
        let i = (bi as usize * n + gi as usize) * n + ri as usize;
        if defined[i] {
            bail!("a LUT entry is specified multiple times ({ri} {gi} {bi})");
        }
        defined[i] = true;
        values[i] = [rv, gv, bv];
        remaining -= 1;
    }
    if remaining > 0 {
        bail!("not enough entries found");
    }
    Ok(vec![lut3d_red_fastest(n as i64, values, BitDepth::F32)?])
}

pub fn read_mtx(text: &str) -> Result<Vec<Op>> {
    let mut lines = CLines::new(text);
    let mut all = String::new();
    while lines.good {
        all += lines.getline();
        all.push(' ');
    }
    let parts: Vec<&str> = split_ws(trim(&all)).collect();
    if parts.len() != 12 {
        bail!("a .spimtx must contain 12 numbers, found {}", parts.len());
    }
    let f: Option<Vec<f32>> = parts.iter().map(|p| parse_f32(p)).collect();
    let f = f.ok_or_else(|| anyhow!("a .spimtx must contain only numbers"))?;
    let d = |i: usize| f[i] as f64;
    let m = [d(0), d(1), d(2), 0.0, d(4), d(5), d(6), 0.0, d(8), d(9), d(10), 0.0, 0.0, 0.0, 0.0, 1.0];
    // offsets are 16-bit code values
    let offset = [d(3) / 65535.0, d(7) / 65535.0, d(11) / 65535.0, 0.0];
    Ok(vec![Op::Matrix(Matrix::new(m, offset))])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spi1d() {
        let t = "Version 1\nFrom -0.125 1.125\nLength 3\nComponents 1\n{\n 0.0\n 0.5\n 1.0\n}\n";
        let ops = read_1d(t).unwrap();
        let Op::Matrix(m) = &ops[0] else { panic!() };
        assert_eq!((m.m[0], m.offset[0]), (1.0 / 1.25, 0.125 / 1.25));
        let Op::Lut1d(l) = &ops[1] else { panic!() };
        assert_eq!((l.len(), l.values[1], l.file_depth), (3, [0.5; 3], BitDepth::F32));
        // two components: blue is 0; no domain op for [0, 1]
        let ops = read_1d("Version 1\nLength 2\nComponents 2\n{\n0 1\n2 3\n}\n").unwrap();
        assert_eq!(ops.len(), 1);
        let Op::Lut1d(l) = &ops[0] else { panic!() };
        assert_eq!(l.values[1], [2.0, 3.0, 0.0]);
        assert!(read_1d("Version 1\nLength 3\nComponents 1\n{\n0\n1\n}\n").is_err());
        assert!(read_1d("Version 1\nLength 2\nComponents 1\n{\n0 1\n1\n}\n").is_err());
        assert!(read_1d("Version 2\nLength 2\nComponents 1\n{\n0\n1\n}\n").is_err());
        assert!(read_1d("Length 2\nComponents 1\n{\n0\n1\n}\n").is_err());
    }

    #[test]
    fn spi3d() {
        let mut t = String::from("SPILUT 1.0\n3 3\n2 2 2\n");
        for r in 0..2 {
            for g in 0..2 {
                for b in 0..2 {
                    t += &format!("{r} {g} {b} {r}.5 {g} {b}\n");
                }
            }
        }
        let ops = read_3d(&t).unwrap();
        let Op::Lut3d(l) = &ops[0] else { panic!() };
        assert_eq!(
            (l.n, l.values[1], l.values[2], l.values[4]),
            (2, [1.5, 0.0, 0.0], [0.5, 1.0, 0.0], [0.5, 0.0, 1.0])
        );
        assert!(read_3d("SPILUT 1.0\n3 3\n2 2 2\n0 0 0 0 0 0\n").is_err());
        assert!(read_3d("SPILUT 1.0\n3 3\n2 2 3\n").is_err());
    }

    #[test]
    fn spimtx() {
        let ops = read_mtx("2 0 0 65535\n0 1 0 0\n0 0 1 -6553.5\n").unwrap();
        let Op::Matrix(m) = &ops[0] else { panic!() };
        assert_eq!((m.m[0], m.offset[0], m.offset[2], m.m[15]), (2.0, 1.0, -0.1, 1.0));
        assert!(read_mtx("1 0 0 0\n0 1 0 0\n0 0 1\n").is_err());
    }
}
