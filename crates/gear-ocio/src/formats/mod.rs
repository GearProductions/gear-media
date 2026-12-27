//! LUT and transform files a config's FileTransforms name ([`EXTENSIONS`]). Each reader gives the
//! file's ops in the forward direction (a file's domain becomes a Matrix or Range before its LUT).
//!
//! Readers follow OpenColorIO 2.5's (`fileformats`), BSD-3-Clause, Copyright Contributors to the
//! OpenColorIO Project.

pub mod cdl;
pub mod csp;
pub mod ctf;
pub mod cube;
pub mod icc;
pub mod lattice;
pub mod lut;
pub mod spi;
pub mod threedl;

use crate::archive::{Stamp, stamp};
use crate::ops::{Interp, Op};
use anyhow::{Context, Result, bail};
use std::cell::Cell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// What a FileTransform asks of its file besides the path.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct FileArgs {
    /// The correction to take from a `.ccc` / `.cdl` (an id, or an index): empty for the first.
    pub cccid: String,
    /// LUT interpolation (`Interp::Linear` unless the transform says).
    pub interp: Interp,
    /// CDLs from files do not clamp unless `cdl_style: asc` (OCIO's default is no clamping).
    pub cdl_clamp: bool,
    /// For a version 1 config, where a CDL is a matrix, a power and a matrix.
    pub ocio1: bool,
}

/// Finds and reads the file another one refers to.
pub type Refer<'a> = &'a dyn Fn(&str) -> Result<Arc<Vec<Op>>>;

/// For files read without a config, where a reference cannot be found.
pub fn no_reference(src: &str) -> Result<Arc<Vec<Op>>> {
    bail!("{src} is referred to, but there is no config to find it with")
}

/// The extensions of the formats read here.
pub const EXTENSIONS: [&str; 21] = [
    "3dl", "cc", "ccc", "cdl", "clf", "csp", "ctf", "cub", "cube", "icc", "icm", "itx", "look", "lut", "m3d", "mga", "pf", "spi1d", "spi3d",
    "spimtx", "vf",
];

/// The ops of a file (forward direction), with the transform's interpolation applied to its LUTs.
/// Files are read once and kept (a config names the same LUT from many colour spaces), except those
/// that refer to others.
pub fn read(path: &Path, args: &FileArgs, refer: Refer) -> Result<Arc<Vec<Op>>> {
    type Key = (PathBuf, FileArgs, Option<Stamp>);
    static CACHE: Mutex<Option<HashMap<Key, Arc<Vec<Op>>>>> = Mutex::new(None);
    let key = (path.to_path_buf(), args.clone(), stamp(path));
    if let Some(o) = CACHE.lock().unwrap().as_ref().and_then(|c| c.get(&key).cloned()) {
        return Ok(o);
    }
    let refers = Cell::new(false);
    let refer = |src: &str| {
        refers.set(true);
        refer(src)
    };
    let o = Arc::new(read_uncached(path, args, &refer).with_context(|| format!("{}", path.display()))?);
    if !refers.get() {
        CACHE.lock().unwrap().get_or_insert_with(HashMap::new).insert(key, o.clone());
    }
    Ok(o)
}

fn with_interp(op: Op, interp: Interp) -> Op {
    match op {
        Op::Lut1d(l) if l.interp != interp => Op::Lut1d(Arc::new(crate::ops::Lut1d { interp, ..(*l).clone() })),
        Op::Lut3d(l) if l.interp != interp => Op::Lut3d(Arc::new(crate::ops::Lut3d { interp, ..(*l).clone() })),
        o => o,
    }
}

/// Reads a file as what its extension says; when that fails, or says nothing, as whatever it turns
/// out to be (OCIO's order).
fn read_uncached(path: &Path, args: &FileArgs, refer: Refer) -> Result<Vec<Op>> {
    let bytes = crate::archive::read(path)?;
    // not always UTF-8 (titles and comments in other encodings)
    let text = String::from_utf8_lossy(&bytes);
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    let ext = path.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
    let all = |v: Result<Vec<Op>>| Ok(v?.into_iter().map(|o| with_interp(o, args.interp)).collect());
    let grade = |v: Result<Vec<Op>>| match v?.remove(0) {
        Op::Cdl(c) => c.ops(if args.ocio1 { 1 } else { 2 }),
        o => Ok(vec![o]),
    };
    type Reader<'a> = (&'a [&'a str], &'a dyn Fn() -> Result<Vec<Op>>);
    let formats: [Reader; 18] = [
        (&["3dl"], &|| all(threedl::read(&text))),
        (&["cc"], &|| grade(cdl::read_cc(&text, args.cdl_clamp))),
        (&["ccc"], &|| grade(cdl::read_ccc(&text, &args.cccid, args.cdl_clamp))),
        (&["cdl"], &|| grade(cdl::read_cdl(&text, &args.cccid, args.cdl_clamp))),
        (&["clf", "ctf"], &|| ctf::read(&text, ext == "clf", args.interp, refer)),
        (&["csp"], &|| all(csp::read(&text))),
        (&["lut"], &|| all(lut::read_discreet(&text, &stem))),
        (&["lut"], &|| all(lut::read_houdini(&text))),
        (&["icc", "icm", "pf"], &|| all(icc::read(&bytes))),
        (&["cube"], &|| all(cube::read(&text))),
        (&["itx"], &|| all(lattice::read_itx(&text))),
        (&["look"], &|| all(lattice::read_look(&text))),
        (&["mga", "m3d"], &|| all(lattice::read_pandora(&text))),
        (&["spi1d"], &|| all(spi::read_1d(&text))),
        (&["spi3d"], &|| all(spi::read_3d(&text))),
        (&["spimtx"], &|| spi::read_mtx(&text)),
        (&["cub"], &|| all(lattice::read_truelight(&text))),
        (&["vf"], &|| all(lattice::read_vf(&text))),
    ];
    // the formats of the extension first; only their errors are told
    let own = |exts: &[&str]| exts.contains(&ext.as_str());
    let mut errors = Vec::new();
    for (exts, read) in formats.iter().filter(|f| own(f.0)).chain(formats.iter().filter(|f| !own(f.0))) {
        match read() {
            Ok(ops) => {
                ops.iter().try_for_each(Op::validate)?;
                return Ok(ops);
            }
            // it is this format, but has no such correction
            Err(e) if e.is::<cdl::NotFound>() => return Err(e),
            Err(e) if own(exts) => errors.push(e),
            Err(_) => {}
        }
    }
    match errors.len() {
        0 => bail!("unknown LUT format .{ext}"),
        1 => Err(errors.remove(0)),
        // two formats share the extension
        _ => bail!("{}", errors.iter().map(|e| format!("{e:#}")).collect::<Vec<_>>().join("; or ")),
    }
}
