//! ASC CDL XML: `.cc` (one ColorCorrection), `.ccc` (ColorCorrectionCollection), `.cdl`
//! (ColorDecisionList). As OpenColorIO, the schema is chosen from the root tag found near the start
//! of the file whatever the extension (only `.cc` insists on a ColorCorrection), elements in the
//! wrong place are ignored, and a correction is picked by `cccid`: an id, else an index (empty is
//! the first).
//!
//! Ported from OpenColorIO 2.5 (`FileFormatCC.cpp`, `FileFormatCCC.cpp`, `FileFormatCDL.cpp`,
//! `cdl/CDLParser.cpp`, `xmlutils`), BSD-3-Clause, Copyright Contributors to the OpenColorIO
//! Project; `FileFormatCDL.cpp` is Copyright (c) 2014 Cinesite VFX Ltd, et al. (see NOTICE).

use super::cube::text::*;
use crate::ops::{Cdl, Op};
use anyhow::{Result, anyhow, bail};

pub fn read_cc(text: &str, clamp: bool) -> Result<Vec<Op>> {
    let (schema, list) = parse(text).map_err(|e| anyhow!("not a valid ASC CDL XML: {e}"))?;
    if schema != Schema::Cc {
        // OCIO's .cc reader refuses a collection or a list, then its fallback reads the file as a
        // .ccc (the transform's cccid would apply there; a .cc has none here: the first)
        return Ok(vec![select(&list, "")?.op(clamp)]);
    }
    let first = list.first().ok_or_else(|| anyhow!("not a valid ASC CDL XML: no ColorCorrection found"))?;
    Ok(vec![first.op(clamp)])
}

pub fn read_ccc(text: &str, cccid: &str, clamp: bool) -> Result<Vec<Op>> {
    let (_, list) = parse(text)?;
    Ok(vec![select(&list, cccid)?.op(clamp)])
}

pub fn read_cdl(text: &str, cccid: &str, clamp: bool) -> Result<Vec<Op>> {
    read_ccc(text, cccid, clamp)
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Schema {
    Cdl,
    Ccc,
    Cc,
}

#[derive(Clone, Debug)]
struct Correction {
    id: String,
    slope: [f64; 3],
    offset: [f64; 3],
    power: [f64; 3],
    sat: f64,
}

impl Correction {
    fn op(&self, clamp: bool) -> Op {
        Op::Cdl(Cdl {
            slope: self.slope,
            offset: self.offset,
            power: self.power,
            sat: self.sat,
            clamp,
            inverse: false,
        })
    }
}

/// A file with no correction of the id or index asked for.
#[derive(Debug)]
pub struct NotFound(String);

impl std::error::Error for NotFound {}

impl std::fmt::Display for NotFound {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// By id, else by integer index (strict), empty for the first.
fn select<'a>(list: &'a [Correction], cccid: &str) -> Result<&'a Correction> {
    if let Some(c) = list.iter().find(|c| !c.id.is_empty() && c.id == cccid) {
        return Ok(c);
    }
    let index = if cccid.is_empty() { Some(0) } else { string_to_int(cccid, true) };
    let Some(i) = index else {
        return Err(NotFound(format!("cccid '{cccid}' is not an id in the file nor an integer index")).into());
    };
    if i < 0 || i as usize >= list.len() {
        return Err(NotFound(format!("cccid index {i} is outside the valid range [0, {}]", list.len() as i64 - 1)).into());
    }
    Ok(&list[i as usize])
}

/// The root tag searched in the first 5 KB, as OCIO's `loadHeader`.
fn schema(text: &str) -> Option<Schema> {
    let mut header = String::new();
    let mut size = 0;
    for line in text.split('\n') {
        let cut = line.len().min(5119);
        let line = &line[..(0..=cut).rev().find(|&i| line.is_char_boundary(i)).unwrap_or(0)];
        header += line;
        header.push(' ');
        size += line.len();
        if size >= 5120 || line.len() == 5119 {
            break;
        }
    }
    if header.contains("<ColorDecisionList") {
        Some(Schema::Cdl)
    } else if header.contains("<ColorCorrectionCollection") {
        Some(Schema::Ccc)
    } else if header.contains("<ColorCorrection") {
        Some(Schema::Cc)
    } else {
        None
    }
}

/// The elements OCIO's CDL parser keeps on its stack.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Elt {
    List,
    Decision,
    Collection,
    /// Index into the corrections being read.
    Correction(usize),
    Sop(usize),
    Sat(usize),
    Value(usize, usize),
    Saturation(usize),
    Description,
    /// Unknown or misplaced: ignored with its content.
    Dummy,
}

impl Elt {
    fn container(self) -> bool {
        matches!(
            self,
            Elt::List | Elt::Decision | Elt::Collection | Elt::Correction(_) | Elt::Sop(_) | Elt::Sat(_)
        )
    }
}

struct Building {
    c: Correction,
    sop: [bool; 3],
}

struct Parser {
    schema: Schema,
    done: Vec<Correction>,
    building: Vec<Building>,
}

fn parse(text: &str) -> Result<(Schema, Vec<Correction>)> {
    let schema = schema(text).ok_or_else(|| anyhow!("missing CDL tag"))?;
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let opt = roxmltree::ParsingOptions {
        allow_dtd: true,
        ..Default::default()
    };
    let doc = roxmltree::Document::parse_with_options(text, opt).map_err(|e| anyhow!("XML parsing error: {e}"))?;
    let mut p = Parser {
        schema,
        done: Vec::new(),
        building: Vec::new(),
    };
    p.element(doc.root_element(), None)?;
    for (i, c) in p.done.iter().enumerate() {
        if !c.id.is_empty() && p.done[..i].iter().any(|d| d.id == c.id) {
            bail!("duplicate ColorCorrection id '{}'", c.id);
        }
    }
    Ok((schema, p.done))
}

/// The name as expat sees it without namespace processing ("prefix:Name").
fn raw_name(node: roxmltree::Node) -> String {
    let t = node.tag_name();
    match t.namespace().and_then(|ns| node.lookup_prefix(ns)) {
        Some(p) if !p.is_empty() => format!("{p}:{}", t.name()),
        _ => t.name().to_string(),
    }
}

/// XML parser spaces (OCIO's xmlutils `IsSpace`).
fn blank(s: &str) -> bool {
    s.bytes().all(|c| matches!(c, b' ' | b'\n' | b'\t' | b'\r' | 0x0b | 0x0c))
}

impl Parser {
    fn start(&mut self, name: &str, back: Option<Elt>, node: roxmltree::Node) -> Elt {
        let empty = self.done.is_empty();
        match (self.schema, name) {
            (Schema::Cdl, "ColorDecisionList") => return if empty { Elt::List } else { Elt::Dummy },
            (Schema::Cdl, "ColorDecision") => return if back == Some(Elt::List) { Elt::Decision } else { Elt::Dummy },
            (Schema::Ccc, "ColorCorrectionCollection") => return if empty { Elt::Collection } else { Elt::Dummy },
            (_, "ColorCorrection") => {
                let ok = match self.schema {
                    Schema::Cdl => back == Some(Elt::Decision),
                    Schema::Ccc => back == Some(Elt::Collection),
                    Schema::Cc => empty,
                };
                if !ok {
                    return Elt::Dummy;
                }
                let id = node
                    .attributes()
                    .find(|a| a.namespace().is_none() && a.name() == "id")
                    .map(|a| a.value().to_string())
                    .unwrap_or_default();
                let c = Correction {
                    id,
                    slope: [1.0; 3],
                    offset: [0.0; 3],
                    power: [1.0; 3],
                    sat: 1.0,
                };
                self.building.push(Building { c, sop: [false; 3] });
                return Elt::Correction(self.building.len() - 1);
            }
            _ => {}
        }
        match (name, back) {
            ("SOPNode", Some(Elt::Correction(i))) => return Elt::Sop(i),
            ("SatNode" | "SATNode", Some(Elt::Correction(i))) => return Elt::Sat(i),
            ("SOPNode" | "SatNode" | "SATNode", _) => return Elt::Dummy,
            _ => {}
        }
        // leaf elements, under a container only
        let Some(back) = back.filter(|b| b.container()) else { return Elt::Dummy };
        let in_sop_sat = matches!(back, Elt::Sop(_) | Elt::Sat(_));
        if name == "Description" || (matches!(name, "InputDescription" | "ViewingDescription") && !in_sop_sat) {
            return Elt::Description;
        }
        match (name, back) {
            ("Slope", Elt::Sop(i)) => Elt::Value(i, 0),
            ("Offset", Elt::Sop(i)) => Elt::Value(i, 1),
            ("Power", Elt::Sop(i)) => Elt::Value(i, 2),
            ("Saturation", Elt::Sat(i)) => Elt::Saturation(i),
            _ => Elt::Dummy,
        }
    }

    fn element(&mut self, node: roxmltree::Node, back: Option<Elt>) -> Result<()> {
        let name = raw_name(node);
        let elt = self.start(&name, back, node);
        let mut content = String::new();
        for c in node.children() {
            if c.is_text() {
                let t = c.text().unwrap_or("");
                if blank(t) {
                    continue;
                }
                if elt.container() {
                    bail!("illegal text in {name}: '{}'", t.trim());
                }
                content += t;
                content.push(' ');
            } else if c.is_element() {
                self.element(c, Some(elt))?;
            }
        }
        self.end(elt, &name, &content)
    }

    fn end(&mut self, elt: Elt, name: &str, content: &str) -> Result<()> {
        match elt {
            Elt::Value(i, k) => {
                let v = numbers(content).map_err(|e| anyhow!("illegal values in {name}: {e}"))?;
                if v.len() != 3 {
                    bail!("SOPNode: 3 values required in {name}");
                }
                let b = &mut self.building[i];
                let dst = [&mut b.c.slope, &mut b.c.offset, &mut b.c.power];
                *dst.into_iter().nth(k).unwrap() = [v[0], v[1], v[2]];
                b.sop[k] = true;
            }
            Elt::Saturation(i) => {
                let v = numbers(content).map_err(|e| anyhow!("illegal values in {name}: {e}"))?;
                if v.len() != 1 {
                    bail!("SatNode: a single value required");
                }
                self.building[i].c.sat = v[0];
            }
            Elt::Sop(i) => {
                for (k, n) in ["Slope", "Offset", "Power"].iter().enumerate() {
                    if !self.building[i].sop[k] {
                        bail!("required node '{n}' is missing");
                    }
                }
            }
            Elt::Correction(i) => {
                let c = self.building[i].c.clone();
                if c.slope.iter().any(|&s| s.is_nan() || s < 0.0) {
                    bail!("CDL: invalid slope {:?}, should be at least 0", c.slope);
                }
                if c.power.iter().any(|&p| p.is_nan() || p <= 0.0) {
                    bail!("CDL: invalid power {:?}, should be greater than 0", c.power);
                }
                if c.sat.is_nan() || c.sat < 0.0 {
                    bail!("CDL: invalid saturation {}, should be at least 0", c.sat);
                }
                self.done.push(c);
            }
            _ => {}
        }
        Ok(())
    }
}

/// OCIO's `GetNumbers<double>`: numbers separated by spaces or commas, each one entirely a number.
fn numbers(s: &str) -> Result<Vec<f64>, String> {
    s.split(|c: char| c == ',' || (c.is_ascii() && is_space(c as u8)))
        .filter(|t| !t.is_empty())
        .map(|t| match from_chars_f64(t) {
            Ok((v, n)) if n == t.len() => Ok(v),
            // an out of range number reads as 0 there
            Err(NumErr::Range) => Ok(0.0),
            _ => Err(format!("'{t}' is not a number")),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const CC: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<ColorCorrection id="shot1" xmlns="urn:ASC:CDL:v1.01">
  <Description>test</Description>
  <SOPNode>
    <Slope>1.1 1.0 0.9</Slope>
    <Offset>-0.01, 0.0, 0.02</Offset>
    <Power>1.2 1 0.8</Power>
  </SOPNode>
  <SatNode><Saturation>0.7</Saturation></SatNode>
</ColorCorrection>
"#;

    fn cdl(ops: &[Op]) -> &Cdl {
        let Op::Cdl(c) = &ops[0] else { panic!() };
        c
    }

    #[test]
    fn cc() {
        let ops = read_cc(CC, true).unwrap();
        let c = cdl(&ops);
        assert_eq!(
            (c.slope, c.offset, c.power, c.sat, c.clamp),
            ([1.1, 1.0, 0.9], [-0.01, 0.0, 0.02], [1.2, 1.0, 0.8], 0.7, true)
        );
        assert!(read_cc(&CC.replace("<Power>1.2 1 0.8</Power>", ""), true).is_err());
        assert!(read_cc(&CC.replace("1.2 1 0.8", "1.2 1"), true).is_err());
        assert!(read_cc(&CC.replace("1.2 1 0.8", "1.2 1 0"), true).is_err());
        assert!(read_cc(&CC.replace("0.7", "0.7x"), true).is_err());
        // no SatNode: saturation 1
        let ops = read_cc(&CC.replace("<SatNode><Saturation>0.7</Saturation></SatNode>", ""), false).unwrap();
        assert_eq!(cdl(&ops).sat, 1.0);
    }

    #[test]
    fn ccc_select() {
        let t = r#"<ColorCorrectionCollection xmlns="urn:ASC:CDL:v1.01">
  <ColorCorrection id="a"><SOPNode><Slope>2 2 2</Slope><Offset>0 0 0</Offset><Power>1 1 1</Power></SOPNode></ColorCorrection>
  <Unknown><ColorCorrection id="hidden"/></Unknown>
  <ColorCorrection id="b"><SatNode><Saturation>0.5</Saturation></SatNode></ColorCorrection>
  <ColorCorrection id="3"/>
</ColorCorrectionCollection>"#;
        assert_eq!(cdl(&read_ccc(t, "", false).unwrap()).slope, [2.0; 3]);
        assert_eq!(cdl(&read_ccc(t, "b", false).unwrap()).sat, 0.5);
        assert_eq!(cdl(&read_ccc(t, "1", false).unwrap()).sat, 0.5);
        // an id wins over an index
        assert_eq!(cdl(&read_ccc(t, "3", false).unwrap()).sat, 1.0);
        assert!(read_ccc(t, "hidden", false).is_err());
        assert!(read_ccc(t, "4", false).is_err());
        // a collection in a .cc reads as a .ccc (OCIO's fallback)
        assert_eq!(cdl(&read_cc(t, false).unwrap()).slope, [2.0; 3]);
        assert!(read_ccc(&t.replace("id=\"b\"", "id=\"a\""), "", false).is_err());
    }

    #[test]
    fn cdl_list() {
        let t = r#"<ColorDecisionList><ColorDecision><MediaRef ref="x"/><ColorCorrection id="z"><SatNode><Saturation>0.25</Saturation></SatNode></ColorCorrection></ColorDecision></ColorDecisionList>"#;
        assert_eq!(cdl(&read_cdl(t, "z", true).unwrap()).sat, 0.25);
        assert!(read_cdl("<Foo/>", "", true).is_err());
    }
}
