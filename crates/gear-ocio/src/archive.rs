//! Config archives (`.ocioz`): a zip holding `config.ocio` and its LUT files. A file inside one is
//! named by a path that goes on past the archive (`show.ocioz/luts/look.cube`).

use anyhow::{Context, Result, anyhow, bail};
use std::collections::HashMap;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

type Files = HashMap<String, Vec<u8>>;

pub fn is_archive(path: &Path) -> bool {
    path.extension().is_some_and(|e| e.eq_ignore_ascii_case("ocioz"))
}

pub fn is_file(path: &Path) -> bool {
    path.is_file() || find(path).is_some_and(|r| r.is_ok())
}

/// A file's bytes, from the disk or from inside an archive.
pub fn read(path: &Path) -> Result<Vec<u8>> {
    match find(path) {
        Some(r) => r,
        None => std::fs::read(path).context("read"),
    }
}

/// When the file on the disk was written, and its size: the archive's for a file inside one.
pub type Stamp = (Option<SystemTime>, u64);

pub fn stamp(path: &Path) -> Option<Stamp> {
    let m = path.ancestors().find_map(|p| p.metadata().ok().filter(|m| m.is_file()))?;
    Some((m.modified().ok(), m.len()))
}

/// The file `path` names inside an archive; None when it goes through none.
fn find(path: &Path) -> Option<Result<Vec<u8>>> {
    let archive = path.ancestors().skip(1).find(|a| is_archive(a) && a.is_file())?;
    let mut parts: Vec<&str> = Vec::new();
    for c in path.strip_prefix(archive).ok()?.components() {
        match c {
            Component::Normal(s) => parts.push(s.to_str()?),
            Component::ParentDir => drop(parts.pop()),
            _ => {}
        }
    }
    let name = parts.join("/");
    Some(open(archive).and_then(|f| f.get(&name).cloned().ok_or_else(|| anyhow!("{} has no {name}", archive.display()))))
}

/// Everything in an archive, unpacked once.
fn open(path: &Path) -> Result<Arc<Files>> {
    static OPEN: Mutex<Vec<(PathBuf, Option<Stamp>, Arc<Files>)>> = Mutex::new(Vec::new());
    let stamp = stamp(path);
    let mut open = OPEN.lock().unwrap();
    if let Some((_, _, f)) = open.iter().find(|(p, s, _)| p == path && *s == stamp) {
        return Ok(f.clone());
    }
    let files = Arc::new(unzip(&std::fs::read(path)?).with_context(|| path.display().to_string())?);
    open.retain(|(p, ..)| p != path);
    open.push((path.to_path_buf(), stamp, files.clone()));
    Ok(files)
}

/// The files of a zip (stored or deflated, as every tool writes them).
fn unzip(b: &[u8]) -> Result<Files> {
    unzip_within(b, 1 << 30)
}

/// As [`unzip`], refused when the files come to more than `limit` bytes in all (entries can share their data:
/// a few megabytes of archive could ask for terabytes).
fn unzip_within(b: &[u8], limit: usize) -> Result<Files> {
    let mut left = limit;
    let u16_at = |p: usize| b.get(p..p + 2).map(|v| u16::from_le_bytes([v[0], v[1]]) as usize);
    let u32_at = |p: usize| b.get(p..p + 4).map(|v| u32::from_le_bytes([v[0], v[1], v[2], v[3]]) as usize);
    // the end record is last, before a comment of up to 65535 bytes
    let end = b.windows(4).rposition(|w| w == b"PK\x05\x06").context("not a zip archive")?;
    let (count, mut at) = u16_at(end + 10).zip(u32_at(end + 16)).context("damaged zip archive")?;
    let mut files = Files::new();
    for _ in 0..count {
        let entry = || {
            let sizes = (u16_at(at + 28)?, u16_at(at + 30)?, u16_at(at + 32)?);
            let name = b.get(at + 46..at + 46 + sizes.0)?;
            let local = u32_at(at + 42)?;
            let data = local + 30 + u16_at(local + 26)? + u16_at(local + 28)?;
            let packed = b.get(data..data.checked_add(u32_at(at + 20)?)?)?;
            Some((name, u16_at(at + 10)?, packed, u32_at(at + 24)?, 46 + sizes.0 + sizes.1 + sizes.2))
        };
        let (name, method, packed, size, next) = entry().context("damaged zip archive")?;
        at += next;
        let name = String::from_utf8_lossy(name).replace('\\', "/");
        if name.ends_with('/') {
            continue;
        }
        left = left
            .checked_sub(size)
            .with_context(|| format!("{name}: the archive holds more than {limit} bytes"))?;
        let mut data = Vec::new();
        match method {
            0 => data.extend_from_slice(packed),
            8 => drop(
                flate2::read::DeflateDecoder::new(packed)
                    .take(size as u64 + 1)
                    .read_to_end(&mut data)
                    .with_context(|| name.clone())?,
            ),
            m => bail!("{name}: zip compression method {m}"),
        }
        if data.len() != size {
            bail!("{name}: {} bytes, {size} expected", data.len());
        }
        files.insert(name, data);
    }
    Ok(files)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A zip of stored files whose entries all share the first one's data.
    fn shared(name: &str, data: &[u8], entries: usize) -> Vec<u8> {
        let u16 = |v: usize| (v as u16).to_le_bytes();
        let u32 = |v: usize| (v as u32).to_le_bytes();
        let sizes = [u32(0), u32(data.len()), u32(data.len())].concat();
        let head = [&[20, 0, 0, 0, 0, 0, 0, 0, 0, 0][..], &sizes, &u16(name.len()), &u16(0)].concat();
        let mut out = [b"PK\x03\x04", &head[..], name.as_bytes(), data].concat();
        let mut dir = Vec::new();
        for i in 0..entries {
            let name = format!("{i}{name}");
            let head = [&[20, 0, 0, 0, 0, 0, 0, 0, 0, 0][..], &sizes, &u16(name.len()), &u16(0)].concat();
            dir.extend([b"PK\x01\x02\x14\x00", &head[..], &[0; 10], &u32(0), name.as_bytes()].concat());
        }
        let end = [
            &b"PK\x05\x06\0\0\0\0"[..],
            &u16(entries),
            &u16(entries),
            &u32(dir.len()),
            &u32(out.len()),
            &u16(0),
        ]
        .concat();
        out.extend([dir, end].concat());
        out
    }

    #[test]
    fn an_archive_asking_for_more_than_the_limit_in_all_is_refused() {
        let zip = shared("a.cube", &[b'x'; 600], 4);
        assert_eq!(unzip_within(&zip, 2400).unwrap().len(), 4);
        let e = unzip_within(&zip, 2000).expect_err("four files of 600 bytes within 2000");
        assert!(format!("{e:#}").contains("more than 2000 bytes"), "{e:#}");
    }
}
