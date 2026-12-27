//! The formats that hold a 3D LUT and little else: Nuke `.vf`, Iridas `.itx` and `.look`, Pandora
//! `.mga` / `.m3d`, Truelight `.cub`.
//!
//! Ported from OpenColorIO 2.5 (`FileFormat{VF,IridasItx,IridasLook,Pandora,Truelight}.cpp`),
//! BSD-3-Clause, Copyright Contributors to the OpenColorIO Project.

use super::cube::text::*;
use crate::ops::{BitDepth, Matrix, Op};
use anyhow::{Context, Result, anyhow, bail};
use roxmltree::Node;

/// A line's words in lower case.
fn words(line: &str) -> Vec<String> {
    split_ws(line).map(str::to_ascii_lowercase).collect()
}

/// Exactly three numbers.
fn triple(parts: &[String]) -> Option<[f32; 3]> {
    let [r, g, b] = parts else { return None };
    Some([parse_f32(r)?, parse_f32(g)?, parse_f32(b)?])
}

/// The one size of a cube given three times.
fn grid(parts: &[String]) -> Result<usize> {
    let v: Vec<i32> = parts
        .iter()
        .map(|p| string_to_int(p, false))
        .collect::<Option<_>>()
        .context("malformed grid size")?;
    match v[..] {
        [a, b, c] if a == b && b == c && (2..=129).contains(&a) => Ok(a as usize),
        [_, _, _] => bail!("grid size {v:?}: three equal sizes from 2 to 129 expected"),
        _ => bail!("malformed grid size"),
    }
}

fn check_count(n: usize, found: usize) -> Result<()> {
    if n == 0 || n * n * n != found {
        bail!("{found} 3D LUT entries, {} expected", n * n * n);
    }
    Ok(())
}

fn red_fastest(n: usize, blue_fastest: &[[f32; 3]]) -> Vec<[f32; 3]> {
    (0..n * n * n)
        .map(|i| blue_fastest[((i % n) * n + (i / n) % n) * n + i / (n * n)])
        .collect()
}

/// Nuke `.vf`: `grid_size`, an optional `global_transform`, then `data`, blue fastest.
pub fn read_vf(text: &str) -> Result<Vec<Op>> {
    let mut lines = NextLines::new(text);
    if !lines.next().is_some_and(|l| l.to_ascii_lowercase().starts_with("#inventor")) {
        bail!("not a .vf: \"#Inventor V2.1 ascii\" expected");
    }
    let (mut n, mut matrix, mut in_data, mut values) = (0, None, false, Vec::new());
    for line in lines {
        let p = words(line);
        match p.first().map(String::as_str) {
            None => {}
            Some(k) if k.starts_with('#') => {}
            Some(_) if in_data => values.extend(triple(&p)),
            Some("grid_size") => n = grid(&p[1..])?,
            Some("global_transform") => {
                let v: Option<Vec<f32>> = p[1..].iter().map(|x| parse_f32(x)).collect();
                matrix = Some(v.filter(|v| v.len() == 16).context("global_transform: 16 numbers expected")?);
            }
            Some("data") => in_data = true,
            Some(_) => {}
        }
    }
    check_count(n, values.len())?;
    let mut ops = Vec::new();
    if let Some(m) = matrix {
        // Nuke divides it by the size of the LUT
        let m = std::array::from_fn(|i| if i % 4 == 3 { m[i] as f64 } else { (m[i] * n as f32) as f64 });
        ops.push(Op::Matrix(Matrix::new(m, [0.0; 4])));
    }
    ops.push(lut3d_red_fastest(n as i64, red_fastest(n, &values), BitDepth::F32)?);
    Ok(ops)
}

/// Iridas `.itx`: `LUT_3D_SIZE` and the entries, red fastest.
pub fn read_itx(text: &str) -> Result<Vec<Op>> {
    let (mut n, mut values) = (0, Vec::new());
    for line in NextLines::new(text).filter(|l| !l.starts_with('#')) {
        let p = words(line);
        if p[0] == "lut_3d_size" {
            n = p
                .get(1)
                .filter(|_| p.len() == 2)
                .and_then(|s| string_to_int(s, false))
                .context("malformed LUT_3D_SIZE")?;
            if !(2..=129).contains(&n) {
                bail!("LUT_3D_SIZE {n}: 2 to 129 expected");
            }
        } else if n > 0 {
            values.push(triple(&p).ok_or_else(|| anyhow!("three numbers expected: \"{line}\""))?);
        }
    }
    if n == 0 {
        bail!("no 3D LUT");
    }
    check_count(n as usize, values.len())?;
    Ok(vec![lut3d_red_fastest(n as i64, values, BitDepth::F32)?])
}

/// Pandora `.mga` / `.m3d`: integers, blue fastest.
pub fn read_pandora(text: &str) -> Result<Vec<Op>> {
    let (mut n, mut out, mut in_data, mut raw) = (0usize, 0i32, false, Vec::new());
    for line in NextLines::new(text) {
        let p = words(line);
        let int = |k: &str| {
            p.get(1)
                .filter(|_| p.len() == 2)
                .and_then(|s| string_to_int(s, false))
                .with_context(|| format!("malformed '{k}'"))
        };
        match p[0].as_str() {
            k if k.starts_with('#') => {}
            "channel" if p[1..] != ["3d"] => bail!("only 3D LUTs are supported (channel: 3d)"),
            "format" if p[1..] != ["lut"] => bail!("only LUTs are supported (format: lut)"),
            "values" if p[1..] != ["red", "green", "blue"] => bail!("only RGB LUTs are supported (values: red green blue)"),
            "channel" | "format" => {}
            "values" => in_data = true,
            "in" => {
                let v = int("in")?;
                n = (v as f32).cbrt().round() as usize;
                if !(8..=129 * 129 * 129).contains(&v) || n * n * n != v as usize {
                    bail!("'in' {v} is not the size of a cube");
                }
            }
            "out" => out = int("out")?,
            _ if in_data => {
                let v: Option<Vec<i32>> = p.iter().map(|s| string_to_int(s, false)).collect();
                let Some([_, r, g, b]) = v.as_deref() else {
                    bail!("four integers expected: \"{line}\"");
                };
                raw.push([*r, *g, *b]);
            }
            _ => {}
        }
    }
    check_count(n, raw.len())?;
    let depth = match out {
        ..=0 => bail!("no valid 'out'"),
        1..=127 => BitDepth::F32,
        128..=638 => BitDepth::U8,
        639..=2558 => BitDepth::U10,
        2559..=34814 => BitDepth::U12,
        _ => BitDepth::U16,
    };
    let scale = 1.0 / (out as f32 - 1.0);
    let values: Vec<[f32; 3]> = raw.iter().map(|v| v.map(|x| x as f32 * scale)).collect();
    Ok(vec![lut3d_red_fastest(n as i64, red_fastest(n, &values), depth)?])
}

/// Truelight `.cub`: an optional 1D LUT whose values are places in the cube, then the cube, red
/// fastest.
pub fn read_truelight(text: &str) -> Result<Vec<Op>> {
    let mut lines = NextLines::new(text);
    if !lines.next().is_some_and(|l| l.to_ascii_lowercase().starts_with("# truelight cube")) {
        bail!("not a Truelight .cub");
    }
    let (mut n, mut len) = (0usize, 0usize);
    let (mut shaper, mut cube) = (Vec::new(), Vec::new());
    let mut into: Option<bool> = None;
    for line in lines {
        let p = words(line);
        if p[0].starts_with('#') {
            match p.get(1).map(String::as_str) {
                Some("width") => n = grid(&p[2..])?,
                Some("lutlength") => {
                    let v = p
                        .get(2)
                        .filter(|_| p.len() == 3)
                        .and_then(|s| string_to_int(s, false))
                        .context("malformed lutLength")?;
                    if !(2..=1024 * 1024).contains(&v) {
                        bail!("lutLength {v}");
                    }
                    len = v as usize;
                }
                Some("inputlut") => into = Some(false),
                Some("cube") => into = Some(true),
                Some("end") => break,
                _ => {}
            }
        }
        match (into, triple(&p)) {
            (Some(false), Some(v)) => shaper.push(v),
            (Some(true), Some(v)) => cube.push(v),
            _ => {}
        }
    }
    if shaper.len() != len {
        bail!("{} 1D LUT entries, {len} expected", shaper.len());
    }
    if n * n * n != cube.len() {
        bail!("{} 3D LUT entries, {} expected", cube.len(), n * n * n);
    }
    let mut ops = Vec::new();
    if len > 0 {
        // the shaper's values are divided by the largest place in the cube
        let scale = if n > 0 { 1.0 / (n as f32 - 1.0) } else { 1.0 };
        ops.push(lut1d(shaper.iter().map(|v| v.map(|x| x * scale)).collect(), BitDepth::F32)?);
    }
    if n > 0 {
        ops.push(lut3d_red_fastest(n as i64, cube, BitDepth::F32)?);
    }
    if ops.is_empty() {
        bail!("no LUT");
    }
    Ok(ops)
}

/// Iridas `.look`: XML; its 3D LUT is little-endian floats as hexadecimal text, red fastest.
pub fn read_look(text: &str) -> Result<Vec<Op>> {
    let doc = roxmltree::Document::parse(text).context("XML")?;
    let look = doc.root_element();
    if !look.has_tag_name("look") {
        bail!("not an Iridas .look");
    }
    let child = |n: Node<'_, '_>, k: &str| n.children().find(|c| c.has_tag_name(k)).map(|c| c.id());
    if look.children().any(|c| c.has_tag_name("mask") && c.children().any(|c| c.is_element())) {
        bail!("a .look with a mask is not supported");
    }
    let lut = child(look, "LUT").and_then(|i| doc.get_node(i)).context("no <LUT>")?;
    let text = |k: &str| {
        let n = child(lut, k).and_then(|i| doc.get_node(i)).with_context(|| format!("no <{k}>"))?;
        let t: String = n.children().filter_map(|c| c.text()).collect();
        Ok::<_, anyhow::Error>(t.replace(['"', '\'', ' ', '\n', '\r'], ""))
    };
    let n = string_to_int(&text("size")?, false)
        .filter(|n| (2..=129).contains(n))
        .context("<size>: 2 to 129 expected")? as usize;
    let data = text("data")?;
    if !data.is_ascii() || data.len() != n * n * n * 24 {
        bail!("{} characters in <data>, {} expected", data.len(), n * n * n * 24);
    }
    let float = |s: &[u8]| {
        let s = std::str::from_utf8(s).ok()?;
        Some(f32::from_bits(u32::from_str_radix(s, 16).ok()?.swap_bytes()))
    };
    let v: Vec<f32> = data
        .as_bytes()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| float(c))
        .collect::<Option<_>>()
        .context("<data> is not hexadecimal")?;
    Ok(vec![lut3d_red_fastest(n as i64, v.as_chunks::<3>().0.to_vec(), BitDepth::F32)?])
}
