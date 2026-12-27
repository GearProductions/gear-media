//! `.cube` LUTs: tried as Iridas (1D or 3D, DOMAIN_MIN / DOMAIN_MAX), then as Resolve (1D, 3D, or a
//! 1D shaper before a 3D LUT, LUT_*D_INPUT_RANGE), as OpenColorIO does for an extension two
//! formats share. Also the text helpers the other LUT readers use (C/C++ number and line parsing
//! as OCIO's readers see it).
//!
//! Ported from OpenColorIO 2.5 (`FileFormatIridasCube.cpp`, `FileFormatResolveCube.cpp`,
//! `ParseUtils.cpp`, `NumberUtils.h`), BSD-3-Clause, Copyright Contributors to the OpenColorIO
//! Project.

use self::text::*;
use crate::ops::{BitDepth, Op};
use anyhow::{Result, anyhow, bail};

pub fn read(text: &str) -> Result<Vec<Op>> {
    let iridas = match read_iridas(text) {
        Ok(ops) => return Ok(ops),
        Err(e) => e,
    };
    match read_resolve(text) {
        Ok(ops) => Ok(ops),
        Err(e) => Err(anyhow!("not an Iridas .cube ({iridas}) nor a Resolve .cube ({e})")),
    }
}

fn read_iridas(text: &str) -> Result<Vec<Op>> {
    let mut lines = NextLines::new(text);
    let (mut size1d, mut size3d) = (0i64, 0i64);
    let (mut in1d, mut in3d) = (false, false);
    let mut dmin = [0f32; 3];
    let mut dmax = [1f32; 3];
    let mut raw: Vec<[f32; 3]> = Vec::new();
    let mut first_data = None;
    for line in lines.by_ref() {
        if line.starts_with('#') {
            continue;
        }
        let l = trim(line).to_ascii_lowercase();
        if l.is_empty() {
            continue;
        }
        if l.starts_with("title") {
        } else if let Some(rest) = l.strip_prefix("lut_1d_size") {
            size1d = scanf_single_int(rest).ok_or_else(|| anyhow!("malformed LUT_1D_SIZE: '{l}'"))?;
            in1d = true;
        } else if l.starts_with("lut_2d_size") {
            bail!("unsupported tag LUT_2D_SIZE");
        } else if let Some(rest) = l.strip_prefix("lut_3d_size") {
            size3d = scanf_single_int(rest).ok_or_else(|| anyhow!("malformed LUT_3D_SIZE: '{l}'"))?;
            in3d = true;
        } else if let Some(rest) = l.strip_prefix("domain_min") {
            dmin = triple(rest).ok_or_else(|| anyhow!("malformed DOMAIN_MIN: '{l}'"))?;
        } else if let Some(rest) = l.strip_prefix("domain_max") {
            dmax = triple(rest).ok_or_else(|| anyhow!("malformed DOMAIN_MAX: '{l}'"))?;
        } else {
            first_data = Some(l);
            break;
        }
    }
    // entries: exactly three numbers a line, comments allowed
    let mut data_line = |line: &str| -> Result<()> {
        let line = line.trim_start_matches(|c: char| (c as u32) <= 0x20);
        if line.is_empty() || line.starts_with('#') {
            return Ok(());
        }
        raw.push(triple(line).ok_or_else(|| anyhow!("malformed color triple: '{line}'"))?);
        Ok(())
    };
    if let Some(l) = first_data {
        data_line(&l)?;
        for line in lines {
            data_line(line)?;
        }
    }
    let domain = min_max(dmin.map(f64::from), dmax.map(f64::from));
    let lut = if in1d {
        if size1d != raw.len() as i64 {
            bail!("incorrect number of 1D LUT entries: found {}, expected {size1d}", raw.len());
        }
        if size1d == 0 {
            bail!("empty 1D LUT");
        }
        lut1d(raw, BitDepth::F32)?
    } else if in3d {
        if size3d.checked_pow(3) != Some(raw.len() as i64) {
            bail!("incorrect number of 3D LUT entries: found {}, expected {size3d}^3", raw.len());
        }
        lut3d_red_fastest(size3d, raw, BitDepth::F32)?
    } else {
        bail!("LUT type (1D/3D) unspecified");
    };
    Ok(domain.into_iter().chain([lut]).collect())
}

fn read_resolve(text: &str) -> Result<Vec<Op>> {
    let lines = NextLines::new(text);
    let (mut size1d, mut size3d) = (0i64, 0i64);
    let (mut has1d, mut has3d) = (false, false);
    let (mut range1d, mut range3d) = ([0f32, 1.0], [0f32, 1.0]);
    let (mut raw1d, mut raw3d): (Vec<[f32; 3]>, Vec<[f32; 3]>) = (Vec::new(), Vec::new());
    let mut header_complete = false;
    let mut triplet = 0i64;
    for line in lines {
        if line.starts_with('#') {
            if header_complete {
                bail!("comments not allowed after the header: '{line}'");
            }
            continue;
        }
        let l = trim(line).to_ascii_lowercase();
        let parts: Vec<&str> = split_ws(&l).collect();
        if parts.is_empty() {
            continue;
        }
        let range = |parts: &[&str]| -> Option<[f32; 2]> {
            if parts.len() != 3 {
                return None;
            }
            Some([parse_f32(parts[1])?, parse_f32(parts[2])?])
        };
        match parts[0] {
            "title" => bail!("unsupported tag TITLE"),
            "lut_1d_size" => {
                size1d = (parts.len() == 2)
                    .then(|| string_to_int(parts[1], false))
                    .flatten()
                    .ok_or_else(|| anyhow!("malformed LUT_1D_SIZE"))? as i64;
                has1d = true;
            }
            "lut_2d_size" => bail!("unsupported tag LUT_2D_SIZE"),
            "lut_3d_size" => {
                size3d = (parts.len() == 2)
                    .then(|| string_to_int(parts[1], false))
                    .flatten()
                    .ok_or_else(|| anyhow!("malformed LUT_3D_SIZE"))? as i64;
                has3d = true;
            }
            "lut_1d_input_range" => range1d = range(&parts).ok_or_else(|| anyhow!("malformed LUT_1D_INPUT_RANGE"))?,
            "lut_3d_input_range" => range3d = range(&parts).ok_or_else(|| anyhow!("malformed LUT_3D_INPUT_RANGE"))?,
            _ => {
                header_complete = true;
                let v: Option<Vec<f32>> = parts.iter().map(|p| parse_f32(p)).collect();
                let v = v.filter(|v| v.len() == 3).ok_or_else(|| anyhow!("malformed color triple: '{line}'"))?;
                if has1d && triplet < size1d {
                    raw1d.push([v[0], v[1], v[2]]);
                } else {
                    raw3d.push([v[0], v[1], v[2]]);
                }
                triplet += 1;
            }
        }
    }
    if !has1d && !has3d {
        bail!("LUT type (1D/3D) unspecified");
    }
    let mut ops = Vec::new();
    if has1d {
        if size1d != raw1d.len() as i64 {
            bail!("incorrect number of 1D LUT entries: found {}, expected {size1d}", raw1d.len());
        }
        if size1d > 0 {
            ops.extend(min_max([range1d[0] as f64; 3], [range1d[1] as f64; 3]));
            ops.push(lut1d(raw1d, BitDepth::F32)?);
        }
    }
    if has3d {
        if size3d.checked_pow(3) != Some(raw3d.len() as i64) {
            bail!("incorrect number of 3D LUT entries: found {}, expected {size3d}^3", raw3d.len());
        }
        let lut = lut3d_red_fastest(size3d, raw3d, BitDepth::F32)?;
        ops.extend(min_max([range3d[0] as f64; 3], [range3d[1] as f64; 3]));
        ops.push(lut);
    }
    if ops.is_empty() {
        bail!("no LUT in the file");
    }
    Ok(ops)
}

/// `sscanf(rest, " %d %c") == 1`: an integer and nothing else.
fn scanf_single_int(rest: &str) -> Option<i64> {
    let mut s = Scan::new(rest);
    let v = s.int()?;
    s.token().is_none().then_some(v)
}

/// `sscanf("%s %s %s %c") == 3` and each a float.
fn triple(rest: &str) -> Option<[f32; 3]> {
    let t: Vec<&str> = split_ws(rest).take(4).collect();
    if t.len() != 3 {
        return None;
    }
    Some([parse_f32(t[0])?, parse_f32(t[1])?, parse_f32(t[2])?])
}

/// Text parsing as OCIO's readers do it (C stdio / iostream semantics), shared by the LUT readers.
pub(super) mod text {
    use crate::ops::{BitDepth, Interp, Lut1d, Lut3d, Matrix, Op};
    use anyhow::{Result, bail};
    use std::sync::Arc;

    /// C `isspace` in the "C" locale.
    pub fn is_space(c: u8) -> bool {
        matches!(c, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r')
    }

    /// OCIO's `StringUtils::Trim` (every byte up to ' ' is a space).
    pub fn trim(s: &str) -> &str {
        s.trim_matches(|c: char| (c as u32) <= 0x20)
    }

    /// Whitespace-separated tokens (`istream >> std::string`, `%s`).
    pub fn split_ws(s: &str) -> impl Iterator<Item = &str> {
        s.split(|c: char| c.is_ascii() && is_space(c as u8)).filter(|t| !t.is_empty())
    }

    #[derive(Debug, PartialEq)]
    pub enum NumErr {
        Invalid,
        Range,
    }

    /// OCIO's `NumberUtils::from_chars` into a float (std::from_chars after skipping leading spaces,
    /// one '+' and a "0x"): the longest number at the start of `s`, the rest ignored. Overflow and
    /// underflow to zero are range errors.
    pub fn from_chars_f32(s: &str) -> Result<(f32, usize), NumErr> {
        let (v, n) = from_chars(s)?;
        let f = v.parse_f32();
        check(&v, f.is_infinite(), f == 0.0)?;
        Ok((f, n))
    }

    pub fn from_chars_f64(s: &str) -> Result<(f64, usize), NumErr> {
        let (v, n) = from_chars(s)?;
        let f = v.parse_f64();
        check(&v, f.is_infinite(), f == 0.0)?;
        Ok((f, n))
    }

    /// The float at the start of `s` (anything may follow), as `StringToFloat` / `from_chars` callers
    /// that only check the error code.
    pub fn parse_f32(s: &str) -> Option<f32> {
        from_chars_f32(s).ok().map(|v| v.0)
    }

    fn check(v: &Number, inf: bool, zero: bool) -> Result<(), NumErr> {
        match v {
            Number::Dec { text, .. } | Number::Hex { text, .. } => {
                let nonzero_digits = text
                    .bytes()
                    .take_while(|c| !matches!(c, b'e' | b'E' | b'p' | b'P'))
                    .any(|c| c.is_ascii_hexdigit() && c != b'0');
                if inf || (zero && nonzero_digits) { Err(NumErr::Range) } else { Ok(()) }
            }
            _ => Ok(()),
        }
    }

    enum Number {
        Dec { text: String },
        Hex { text: String, neg: bool },
        Inf(bool),
        Nan(bool),
    }

    impl Number {
        fn parse_f64(&self) -> f64 {
            match self {
                Number::Dec { text } => text.parse().unwrap_or(f64::NAN),
                Number::Hex { text, neg } => {
                    let v = hex_value(text);
                    if *neg { -v } else { v }
                }
                Number::Inf(n) => {
                    if *n {
                        f64::NEG_INFINITY
                    } else {
                        f64::INFINITY
                    }
                }
                Number::Nan(n) => {
                    if *n {
                        -f64::NAN
                    } else {
                        f64::NAN
                    }
                }
            }
        }

        fn parse_f32(&self) -> f32 {
            match self {
                Number::Dec { text } => text.parse().unwrap_or(f32::NAN),
                o => o.parse_f64() as f32,
            }
        }
    }

    /// Hex mantissa with an optional binary exponent ("1.8p3").
    fn hex_value(t: &str) -> f64 {
        let (mant, exp) = match t.find(['p', 'P']) {
            Some(i) => (&t[..i], t[i + 1..].parse::<i32>().unwrap_or(0)),
            None => (t, 0),
        };
        let mut v = 0f64;
        let mut e = exp;
        let mut frac = false;
        for c in mant.chars() {
            if c == '.' {
                frac = true;
                continue;
            }
            v = v * 16.0 + c.to_digit(16).unwrap_or(0) as f64;
            if frac {
                e -= 4;
            }
        }
        v * 2f64.powi(e)
    }

    fn from_chars(s: &str) -> Result<(Number, usize), NumErr> {
        let b = s.as_bytes();
        let mut p = 0;
        while p < b.len() && is_space(b[p]) {
            p += 1;
        }
        if p < b.len() && b[p] == b'+' {
            p += 1;
        }
        let hex = p + 2 < b.len() && b[p] == b'0' && (b[p + 1] | 0x20) == b'x';
        if hex {
            p += 2;
        }
        let start = p;
        let neg = p < b.len() && b[p] == b'-';
        if neg {
            p += 1;
        }
        let lower = |i: usize| b.get(i).map(|c| c | 0x20);
        let word = |i: usize, w: &str| w.bytes().enumerate().all(|(k, c)| lower(i + k) == Some(c));
        if !hex {
            if word(p, "inf") {
                let n = if word(p, "infinity") { 8 } else { 3 };
                return Ok((Number::Inf(neg), p + n));
            }
            if word(p, "nan") {
                let mut q = p + 3;
                if b.get(q) == Some(&b'(') {
                    let mut r = q + 1;
                    while r < b.len() && (b[r].is_ascii_alphanumeric() || b[r] == b'_') {
                        r += 1;
                    }
                    if b.get(r) == Some(&b')') {
                        q = r + 1;
                    }
                }
                return Ok((Number::Nan(neg), q));
            }
        }
        let digit = |c: u8| if hex { c.is_ascii_hexdigit() } else { c.is_ascii_digit() };
        let mut digits = 0;
        while p < b.len() && digit(b[p]) {
            p += 1;
            digits += 1;
        }
        if p < b.len() && b[p] == b'.' {
            p += 1;
            while p < b.len() && digit(b[p]) {
                p += 1;
                digits += 1;
            }
        }
        if digits == 0 {
            return Err(NumErr::Invalid);
        }
        let e = if hex { b'p' } else { b'e' };
        if p < b.len() && (b[p] | 0x20) == e {
            let mut q = p + 1;
            if q < b.len() && (b[q] == b'+' || b[q] == b'-') {
                q += 1;
            }
            let ds = q;
            while q < b.len() && b[q].is_ascii_digit() {
                q += 1;
            }
            if q > ds {
                p = q;
            }
        }
        if hex {
            Ok((
                Number::Hex {
                    text: s[start + neg as usize..p].to_string(),
                    neg,
                },
                p,
            ))
        } else {
            // Rust's parser wants a digit before an exponent-less trailing '.' or a lone '.5': both fine
            Ok((
                Number::Dec {
                    text: s[start..p].to_string(),
                },
                p,
            ))
        }
    }

    /// `istream >> int` (spaces skipped, a sign, digits; overflow fails), with OCIO's
    /// `StringToInt(failIfLeftoverChars)`.
    pub fn string_to_int(s: &str, strict: bool) -> Option<i32> {
        let mut sc = Scan::new(s);
        let v = sc.int()?;
        let v = i32::try_from(v).ok()?;
        if strict && sc.p < sc.b.len() {
            return None;
        }
        Some(v)
    }

    /// A tiny `sscanf`: `%d` and `%s` conversions with whitespace between them.
    pub struct Scan<'a> {
        pub b: &'a [u8],
        pub s: &'a str,
        pub p: usize,
    }

    impl<'a> Scan<'a> {
        pub fn new(s: &'a str) -> Scan<'a> {
            Scan { b: s.as_bytes(), s, p: 0 }
        }

        pub fn ws(&mut self) {
            while self.p < self.b.len() && is_space(self.b[self.p]) {
                self.p += 1;
            }
        }

        /// `%d` (i64 so that callers can reject what does not fit; saturates far out).
        pub fn int(&mut self) -> Option<i64> {
            self.ws();
            let mut q = self.p;
            let neg = q < self.b.len() && self.b[q] == b'-';
            if q < self.b.len() && (self.b[q] == b'-' || self.b[q] == b'+') {
                q += 1;
            }
            let ds = q;
            let mut v: i64 = 0;
            while q < self.b.len() && self.b[q].is_ascii_digit() {
                v = v.saturating_mul(10).saturating_add((self.b[q] - b'0') as i64);
                q += 1;
            }
            if q == ds {
                return None;
            }
            self.p = q;
            Some(if neg { -v } else { v })
        }

        /// `%s`.
        pub fn token(&mut self) -> Option<&'a str> {
            self.ws();
            let st = self.p;
            while self.p < self.b.len() && !is_space(self.b[self.p]) {
                self.p += 1;
            }
            (self.p > st).then(|| &self.s[st..self.p])
        }
    }

    /// `std::getline` lines without the trailing '\r', blank lines skipped (OCIO's `nextline`).
    pub struct NextLines<'a> {
        it: std::str::Split<'a, char>,
    }

    impl<'a> NextLines<'a> {
        pub fn new(text: &'a str) -> NextLines<'a> {
            NextLines { it: text.split('\n') }
        }
    }

    impl<'a> Iterator for NextLines<'a> {
        type Item = &'a str;
        fn next(&mut self) -> Option<&'a str> {
            loop {
                let l = self.it.next()?;
                let l = l.strip_suffix('\r').unwrap_or(l);
                if !l.bytes().all(|c| c <= b' ') {
                    return Some(l);
                }
            }
        }
    }

    /// `istream::getline(buf, 4096)` on a text-mode stream (CR LF read as LF): a line longer than
    /// 4095 bytes is cut there and fails the stream, as does the end of the file.
    pub struct CLines<'a> {
        s: &'a str,
        p: usize,
        pub good: bool,
    }

    impl<'a> CLines<'a> {
        pub fn new(s: &'a str) -> CLines<'a> {
            CLines { s, p: 0, good: true }
        }

        pub fn getline(&mut self) -> &'a str {
            if !self.good || self.p >= self.s.len() {
                self.good = false;
                return "";
            }
            let rest = &self.s[self.p..];
            let (mut line, mut adv) = match rest.find('\n') {
                Some(i) => (&rest[..i], i + 1),
                None => {
                    self.good = false;
                    (rest, rest.len())
                }
            };
            if line.len() > 4095 {
                let mut cut = 4095;
                while !line.is_char_boundary(cut) {
                    cut -= 1;
                }
                line = &line[..cut];
                adv = cut;
                self.good = false;
            }
            self.p += adv;
            line.strip_suffix('\r').unwrap_or(line)
        }
    }

    /// OCIO's `CreateMinMaxOp`: maps [min, max] to [0, 1]; nothing when that is the identity.
    pub fn min_max(min: [f64; 3], max: [f64; 3]) -> Option<Op> {
        let mut scale = [1.0; 4];
        let mut offset = [0.0; 4];
        let mut something = false;
        for i in 0..3 {
            scale[i] = 1.0 / (max[i] - min[i]);
            offset[i] = -min[i] * scale[i];
            something |= scale[i] != 1.0 || offset[i] != 0.0;
        }
        something.then(|| Op::Matrix(Matrix::scale_offset(scale, offset)))
    }

    /// A standard (not half-domain) 1D LUT; OCIO needs 2 to 1048576 entries.
    pub fn lut1d(values: Vec<[f32; 3]>, file_depth: BitDepth) -> Result<Op> {
        if values.len() < 2 {
            bail!("a 1D LUT needs at least 2 entries");
        }
        if values.len() > 1024 * 1024 {
            bail!("a 1D LUT may have at most 1048576 entries");
        }
        Ok(Op::Lut1d(Arc::new(Lut1d {
            values,
            half_domain: false,
            hue_adjust: false,
            interp: Interp::Linear,
            inverse: false,
            file_depth,
        })))
    }

    /// A 3D LUT from entries already red fastest; OCIO allows edges of 1 to 129.
    pub fn lut3d_red_fastest(n: i64, values: Vec<[f32; 3]>, file_depth: BitDepth) -> Result<Op> {
        if !(1..=129).contains(&n) {
            bail!("3D LUT size {n} not in 1..129");
        }
        debug_assert_eq!(values.len() as i64, n * n * n);
        Ok(Op::Lut3d(Arc::new(Lut3d {
            n: n as usize,
            values,
            interp: Interp::Linear,
            inverse: false,
            file_depth,
        })))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::Op;

    #[test]
    fn numbers() {
        assert_eq!(parse_f32(" +1.5e2xyz"), Some(150.0));
        assert_eq!(parse_f32("0x10"), Some(16.0));
        assert_eq!(parse_f32("-.5"), Some(-0.5));
        assert_eq!(parse_f32("1e"), Some(1.0));
        assert!(parse_f32("inf").unwrap().is_infinite());
        assert_eq!(parse_f32("1e-40"), Some(1e-40));
        assert_eq!(parse_f32("1e-50"), None);
        assert_eq!(parse_f32("1e50"), None);
        assert_eq!(parse_f32("abc"), None);
        assert_eq!(parse_f32("."), None);
        assert_eq!(string_to_int(" 17", true), Some(17));
        assert_eq!(string_to_int("17a", true), None);
        assert_eq!(string_to_int("17a", false), Some(17));
    }

    #[test]
    fn iridas_3d_domain() {
        let t =
            "# c\nTITLE \"x\"\nLUT_3D_SIZE 2\nDOMAIN_MIN 0 0 -1\nDOMAIN_MAX 1 2 1\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n# mid\n1 1 1\n";
        let ops = read(t).unwrap();
        assert_eq!(ops.len(), 2);
        let Op::Matrix(m) = &ops[0] else { panic!() };
        assert_eq!((m.m[0], m.m[5], m.m[10], m.offset[2]), (1.0, 0.5, 0.5, 0.5));
        let Op::Lut3d(l) = &ops[1] else { panic!() };
        assert_eq!(
            (l.n, l.values[1], l.values[7], l.file_depth),
            (2, [1.0, 0.0, 0.0], [1.0, 1.0, 1.0], BitDepth::F32)
        );
    }

    #[test]
    fn resolve_shaper() {
        let mut t = String::from("LUT_1D_SIZE 3\nLUT_1D_INPUT_RANGE 0 2\nLUT_3D_SIZE 2\n0 0 0\n0.5 0.5 0.5\n1 1 1\n");
        for b in 0..2 {
            for g in 0..2 {
                for r in 0..2 {
                    t += &format!("{r} {g} {b}\n");
                }
            }
        }
        let ops = read(&t).unwrap();
        assert_eq!(ops.len(), 3);
        let Op::Matrix(m) = &ops[0] else { panic!() };
        assert_eq!(m.m[0], 0.5);
        let Op::Lut1d(l) = &ops[1] else { panic!() };
        assert_eq!(l.len(), 3);
        let Op::Lut3d(l) = &ops[2] else { panic!() };
        assert_eq!(l.values[2], [0.0, 1.0, 0.0]);
    }

    #[test]
    fn malformed() {
        assert!(read("LUT_3D_SIZE 2\n0 0 0\n").is_err());
        assert!(read("LUT_1D_SIZE 2\n0 0 0 0\n1 1 1\n").is_err());
        assert!(read("0 0 0\n").is_err());
        assert!(read("LUT_1D_SIZE 1\n0 0 0\n").is_err());
        // comment after the data is fine in Iridas; extra entries fail it but Resolve drops them
        assert!(read("LUT_1D_SIZE 2\n0 0 0\n1 1 1\n#x\n").is_ok());
        assert!(read("LUT_1D_SIZE 2\n0 0 0\n1 1 1\n1 1 1\n").is_ok());
        assert!(read("LUT_1D_SIZE 2\n0 0 0\n1 1 1\n1 1 1\n#x\n").is_err());
    }
}
