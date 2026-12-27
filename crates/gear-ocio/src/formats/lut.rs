//! The two formats called `.lut`: Discreet 1D LUTs (Flame, Smoke: integers, one table after the
//! other) and Houdini's (a header, then 1D or 3D tables).
//!
//! Ported from OpenColorIO 2.5 (`FileFormatDiscreet1DL.cpp`, `FileFormatHDL.cpp`), BSD-3-Clause,
//! Copyright Contributors to the OpenColorIO Project.

use super::cube::text::*;
use crate::ops::{BitDepth, Interp, Lut1d, Op};
use anyhow::{Context, Result, anyhow, bail};
use std::collections::HashMap;
use std::sync::Arc;

/// A table's length as a bit depth; 65536 entries are half floats when `float`.
fn size_depth(n: usize, float: bool) -> BitDepth {
    match n {
        256 => BitDepth::U8,
        1024 => BitDepth::U10,
        4096 => BitDepth::U12,
        65536 if float => BitDepth::F16,
        65536 => BitDepth::U16,
        _ => BitDepth::Unknown,
    }
}

/// The depth after the first "to" of a file's name (`12to10log`).
fn name_depth(name: &str) -> BitDepth {
    let name = name.to_ascii_lowercase();
    let Some((_, d)) = name.split_once("to") else { return BitDepth::Unknown };
    let starts = |p: &str| d.starts_with(p);
    match () {
        _ if starts("8") => BitDepth::U8,
        _ if starts("10") => BitDepth::U10,
        _ if starts("12") => BitDepth::U12,
        _ if starts("16f") => BitDepth::F16,
        _ if starts("16") => BitDepth::U16,
        _ if starts("32f") => BitDepth::F32,
        _ => BitDepth::Unknown,
    }
}

/// Discreet: `LUT: <tables> <length> [<output size>]`, or just 256 numbers. `name`: the file's name
/// without its extension.
pub fn read_discreet(text: &str, name: &str) -> Result<Vec<Op>> {
    let mut lines = text.lines().map(trim).filter(|l| !l.is_empty()).peekable();
    while lines.next_if(|l| l.starts_with('#')).is_some() {}
    let first = *lines.peek().context("empty file")?;
    let number = |l: &str| l.starts_with(|c: char| c.is_ascii_digit()).then(|| Scan::new(l).int()).flatten();
    let (tables, len, mut depth) = if number(first).is_some() {
        (1, 256, BitDepth::Unknown)
    } else {
        lines.next();
        let p: Vec<&str> = split_ws(first).collect();
        let size = |i: usize| p.get(i).and_then(|s| string_to_int(s, false)).filter(|v| *v > 0);
        let (Some(t @ (1 | 3 | 4)), Some(len @ ..=65536)) = (size(1), size(2)) else {
            bail!("not a Discreet 1D LUT: \"{first}\"");
        };
        if !p[0].eq_ignore_ascii_case("lut:") {
            bail!("not a Discreet 1D LUT: \"{first}\"");
        }
        let depth = match p.get(3) {
            None => BitDepth::Unknown,
            Some(s) => {
                let d = size_depth(size(3).unwrap_or(0) as usize, s.ends_with(['f', 'F']));
                if d == BitDepth::Unknown {
                    bail!("output size \"{s}\"");
                }
                d
            }
        };
        (t as usize, len as usize, depth)
    };
    let mut raw = Vec::with_capacity(tables * len);
    for _ in 0..tables * len {
        let l = lines.next().context("the file ends too early")?;
        raw.push(number(l).ok_or_else(|| anyhow!("a number expected: \"{l}\""))? as u16);
    }
    if let Some(l) = lines.find(|l| !l.starts_with('#')) {
        bail!("text after the last table: \"{l}\"");
    }
    if depth == BitDepth::Unknown {
        depth = name_depth(name);
    }
    if depth == BitDepth::Unknown {
        depth = size_depth(len, false);
    }
    if depth == BitDepth::Unknown {
        bail!("{len} entries: the output depth is not known");
    }
    let scale = depth.max_value() as f32;
    let value = |v: u16| {
        if depth == BitDepth::F16 {
            half::f16::from_bits(v).to_f32()
        } else {
            v as f32 / scale
        }
    };
    let values = (0..len).map(|i| [0, 1, 2].map(|c| value(raw[c.min(tables - 1) * len + i]))).collect();
    Ok(vec![Op::Lut1d(Arc::new(Lut1d {
        values,
        half_domain: len == 65536,
        hue_adjust: false,
        interp: Interp::Linear,
        inverse: false,
        file_depth: depth,
    }))])
}

/// Houdini: `key values` lines up to `LUT:`, then `name { numbers }` blocks.
pub fn read_houdini(text: &str) -> Result<Vec<Op>> {
    let mut header: HashMap<String, Vec<String>> = HashMap::new();
    let mut at = text.len();
    for line in text.split_inclusive('\n') {
        let mut p = split_ws(line).map(str::to_ascii_lowercase);
        let Some(key) = p.next() else { continue };
        if key == "lut:" {
            at = line.as_ptr() as usize - text.as_ptr() as usize + line.len();
            break;
        }
        header.insert(key, p.collect());
    }
    let item = |k: &str, n: std::ops::RangeInclusive<usize>| {
        let v = header.get(k).with_context(|| format!("no '{k}' line"))?;
        if !n.contains(&v.len()) {
            bail!("{} values on the '{k}' line", v.len());
        }
        Ok(v)
    };
    let floats = |k: &str, n: usize| {
        let v: Option<Vec<f32>> = item(k, n..=n)?.iter().map(|s| parse_f32(s)).collect();
        v.with_context(|| format!("numbers expected on the '{k}' line"))
    };
    item("version", 1..=1)?;
    item("format", 1..=1)?;
    let kind = item("type", 1..=1)?[0].as_str();
    let from = floats("from", 2)?;
    floats("to", 2)?;
    floats("black", 1)?;
    floats("white", 1)?;
    let sizes: Option<Vec<i32>> = item("length", 1..=2)?.iter().map(|s| string_to_int(s, false)).collect();
    let sizes = sizes.context("integers expected on the 'length' line")?;

    let mut tables: HashMap<String, Vec<f32>> = HashMap::new();
    let mut words = split_ws(&text[at..]);
    while let Some(w) = words.next() {
        let name = if w == "{" { "3d".to_string() } else { w.to_ascii_lowercase() };
        if w != "{" && words.next() != Some("{") {
            bail!("'{{' expected after \"{w}\"");
        }
        let t = tables.entry(name).or_default();
        for v in words.by_ref().take_while(|w| *w != "}") {
            t.push(parse_f32(v).with_context(|| format!("number \"{v}\""))?);
        }
    }
    let table = |k: &str, n: usize| {
        let t = tables.get(k).with_context(|| format!("no {k} table"))?;
        if t.len() != n {
            bail!("{} values in the {k} table, {n} expected", t.len());
        }
        Ok(t)
    };
    let size = |i: usize, max: i32| {
        let n = sizes.get(i).copied().filter(|n| (2..=max).contains(n));
        n.map(|n| n as usize).with_context(|| format!("length {sizes:?}"))
    };
    let curve = |k: &str, n: usize| -> Result<Vec<Op>> {
        let mut ops: Vec<Op> = min_max([from[0] as f64; 3], [from[1] as f64; 3]).into_iter().collect();
        ops.push(lut1d(table(k, n)?.iter().map(|&v| [v; 3]).collect(), BitDepth::F32)?);
        Ok(ops)
    };
    let cube = || {
        let n = size(0, 129)?;
        lut3d_red_fastest(n as i64, table("3d", n * n * n * 3)?.as_chunks::<3>().0.to_vec(), BitDepth::F32)
    };
    Ok(match kind {
        "c" => curve("rgb", size(0, 1024 * 1024)?)?,
        "3d" => vec![cube()?],
        "3d+1d" => {
            let mut ops = curve("pre", size(1, 1024 * 1024)?)?;
            ops.push(cube()?);
            ops
        }
        k => bail!("Houdini LUT type \"{k}\""),
    })
}
