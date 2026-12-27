//! An OpenColorIO config (v1 or v2 YAML): colour spaces, roles, displays and views, view
//! transforms, looks, named transforms, file and viewing rules.
//!
//! Follows OpenColorIO 2.5's config reader (`OCIOYaml.cpp`) and lookups (`Config.cpp`),
//! BSD-3-Clause, Copyright Contributors to the OpenColorIO Project.

use crate::archive;
use crate::transform::Transform;
use anyhow::{Context, Result, anyhow, bail};
use saphyr::{LoadableYamlNode, Scalar, Yaml};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Reference {
    #[default]
    Scene,
    Display,
}

#[derive(Clone, Debug, Default)]
pub struct ColorSpace {
    pub name: String,
    pub aliases: Vec<String>,
    pub family: String,
    pub description: String,
    pub encoding: String,
    pub categories: Vec<String>,
    pub equality_group: String,
    pub is_data: bool,
    pub reference: Reference,
    pub to_ref: Option<Transform>,
    pub from_ref: Option<Transform>,
    /// `uniform` or `lg2`, and its variables (v1 GPU allocation hints).
    pub allocation: String,
    pub allocation_vars: Vec<f64>,
    pub interop_id: String,
    /// In `inactive_colorspaces`: not listed in menus (still usable by name).
    pub inactive: bool,
}

#[derive(Clone, Debug, Default)]
pub struct View {
    pub name: String,
    /// With a view transform: the display colour space (`<USE_DISPLAY_NAME>` in shared views).
    pub view_transform: Option<String>,
    /// The display colour space (with a view transform) or the colour space (without one).
    pub colorspace: String,
    pub looks: String,
    pub rule: String,
    pub description: String,
}

#[derive(Clone, Debug, Default)]
pub struct Display {
    pub name: String,
    pub views: Vec<View>,
    /// Names of shared views, in the order they come.
    pub shared: Vec<String>,
    /// Order of all view names (own and shared).
    pub order: Vec<String>,
}

#[derive(Clone, Debug, Default)]
pub struct ViewTransform {
    pub name: String,
    pub description: String,
    pub reference: Reference,
    pub to_ref: Option<Transform>,
    pub from_ref: Option<Transform>,
}

#[derive(Clone, Debug, Default)]
pub struct Look {
    pub name: String,
    pub process_space: String,
    pub description: String,
    pub transform: Option<Transform>,
    pub inverse_transform: Option<Transform>,
}

#[derive(Clone, Debug, Default)]
pub struct NamedTransform {
    pub name: String,
    pub aliases: Vec<String>,
    pub family: String,
    pub description: String,
    pub encoding: String,
    pub transform: Option<Transform>,
    pub inverse_transform: Option<Transform>,
}

#[derive(Clone, Debug, Default)]
pub struct FileRule {
    pub name: String,
    pub colorspace: String,
    pub pattern: Option<String>,
    pub extension: Option<String>,
    pub regex: Option<String>,
}

#[derive(Clone, Debug, Default)]
pub struct ViewingRule {
    pub name: String,
    pub colorspaces: Vec<String>,
    pub encodings: Vec<String>,
}

#[derive(Clone, Debug, Default)]
pub struct Config {
    pub version: (u32, u32),
    pub name: String,
    pub description: String,
    /// Directory of the config file: relative search paths start there.
    pub working_dir: PathBuf,
    pub search_paths: Vec<String>,
    pub environment: Vec<(String, String)>,
    pub roles: Vec<(String, String)>,
    pub luma: [f64; 3],
    pub family_separator: Option<char>,
    pub file_rules: Vec<FileRule>,
    pub viewing_rules: Vec<ViewingRule>,
    pub shared_views: Vec<View>,
    pub displays: Vec<Display>,
    pub active_displays: Vec<String>,
    pub active_views: Vec<String>,
    pub looks: Vec<Look>,
    pub default_view_transform: String,
    pub view_transforms: Vec<ViewTransform>,
    pub colorspaces: Vec<ColorSpace>,
    pub named_transforms: Vec<NamedTransform>,
    /// Where it came from (a path or an `ocio://` name), for messages and prefs.
    pub source: String,
}

/// The built-in configs (OCIO's ACES configs, BSD-3-Clause), by name.
pub const BUILTIN: [(&str, &str); 8] = [
    (
        "cg-config-v1.0.0_aces-v1.3_ocio-v2.1",
        include_str!("../configs/cg-config-v1.0.0_aces-v1.3_ocio-v2.1.ocio"),
    ),
    (
        "cg-config-v2.1.0_aces-v1.3_ocio-v2.3",
        include_str!("../configs/cg-config-v2.1.0_aces-v1.3_ocio-v2.3.ocio"),
    ),
    (
        "cg-config-v2.2.0_aces-v1.3_ocio-v2.4",
        include_str!("../configs/cg-config-v2.2.0_aces-v1.3_ocio-v2.4.ocio"),
    ),
    (
        "cg-config-v4.0.0_aces-v2.0_ocio-v2.5",
        include_str!("../configs/cg-config-v4.0.0_aces-v2.0_ocio-v2.5.ocio"),
    ),
    (
        "studio-config-v1.0.0_aces-v1.3_ocio-v2.1",
        include_str!("../configs/studio-config-v1.0.0_aces-v1.3_ocio-v2.1.ocio"),
    ),
    (
        "studio-config-v2.1.0_aces-v1.3_ocio-v2.3",
        include_str!("../configs/studio-config-v2.1.0_aces-v1.3_ocio-v2.3.ocio"),
    ),
    (
        "studio-config-v2.2.0_aces-v1.3_ocio-v2.4",
        include_str!("../configs/studio-config-v2.2.0_aces-v1.3_ocio-v2.4.ocio"),
    ),
    (
        "studio-config-v4.0.0_aces-v2.0_ocio-v2.5",
        include_str!("../configs/studio-config-v4.0.0_aces-v2.0_ocio-v2.5.ocio"),
    ),
];

/// `ocio://` names → built-in config names (`default`, `*-latest` aliases).
pub fn builtin_name(uri: &str) -> Option<&'static str> {
    let n = uri.strip_prefix("ocio://")?;
    let n = match n {
        "default" | "cg-config-latest" => "cg-config-v4.0.0_aces-v2.0_ocio-v2.5",
        "studio-config-latest" => "studio-config-v4.0.0_aces-v2.0_ocio-v2.5",
        n => n,
    };
    BUILTIN.iter().find(|b| b.0 == n).map(|b| b.0)
}

impl Config {
    /// A config file, or an `ocio://` built-in config.
    pub fn load(path_or_uri: &str) -> Result<Config> {
        if path_or_uri.starts_with("ocio://") {
            let name = builtin_name(path_or_uri).ok_or_else(|| anyhow!("unknown built-in config {path_or_uri}"))?;
            let text = BUILTIN.iter().find(|b| b.0 == name).unwrap().1;
            let mut c = Config::parse(text, Path::new(""))?;
            c.source = format!("ocio://{name}");
            return Ok(c);
        }
        let path = Path::new(path_or_uri);
        // the files of an archive are found as if it were a folder
        let archive = archive::is_archive(path);
        let file = if archive { path.join("config.ocio") } else { path.to_path_buf() };
        let bytes = archive::read(&file).with_context(|| format!("read {}", path.display()))?;
        let text = String::from_utf8_lossy(&bytes);
        let dir = file.parent().map(Path::to_path_buf).unwrap_or_default();
        let mut c = Config::parse(&text, &dir).with_context(|| path.display().to_string())?;
        c.source = path.display().to_string();
        Ok(c)
    }

    /// The config `$OCIO` names, if any.
    pub fn from_env() -> Option<Result<Config>> {
        let v = std::env::var("OCIO").ok().filter(|v| !v.trim().is_empty())?;
        Some(Config::load(v.trim()))
    }

    pub fn parse(text: &str, working_dir: &Path) -> Result<Config> {
        let docs = Yaml::load_from_str(text).map_err(|e| anyhow!("YAML: {e}"))?;
        let root = docs.into_iter().next().context("empty config")?;
        let root = untag(&root);
        let map = root.as_mapping().context("config is not a YAML mapping")?;
        let mut c = Config {
            working_dir: working_dir.to_path_buf(),
            luma: [0.2126, 0.7152, 0.0722],
            ..Default::default()
        };
        let get = |k: &str| map.iter().find(|(key, _)| key.as_str() == Some(k)).map(|(_, v)| v);
        let ver = get("ocio_profile_version").context("no ocio_profile_version")?;
        let vs = scalar_string(ver).context("ocio_profile_version")?;
        let mut it = vs.split('.');
        let major: u32 = it.next().and_then(|v| v.trim().parse().ok()).context("ocio_profile_version")?;
        let minor: u32 = it.next().and_then(|v| v.trim().parse().ok()).unwrap_or(0);
        if !(1..=2).contains(&major) {
            bail!("ocio_profile_version {vs} is not supported (1 and 2 are)");
        }
        c.version = (major, minor);
        for (k, v) in map.iter() {
            let Some(k) = k.as_str() else { continue };
            let r: Result<()> = (|| {
                match k {
                    "name" => c.name = string(v),
                    "description" => c.description = string(v),
                    "search_path" | "resource_path" => {
                        if let Some(seq) = untag(v).as_sequence() {
                            c.search_paths.extend(seq.iter().map(string));
                        } else {
                            c.search_paths.extend(split_search_path(&string(v)));
                        }
                    }
                    "environment" => {
                        if let Some(m) = untag(v).as_mapping() {
                            for (ek, ev) in m.iter() {
                                c.environment.push((string(ek), string(ev)));
                            }
                        }
                    }
                    "roles" => {
                        if let Some(m) = untag(v).as_mapping() {
                            for (rk, rv) in m.iter() {
                                c.roles.push((string(rk), string(rv)));
                            }
                        }
                    }
                    "luma" => {
                        let l = floats(v)?;
                        if l.len() == 3 {
                            c.luma = [l[0], l[1], l[2]];
                        }
                    }
                    "family_separator" => c.family_separator = string(v).chars().next(),
                    "file_rules" => {
                        for r in seq(v) {
                            let m = Fields::new(r)?;
                            c.file_rules.push(FileRule {
                                name: m.str("name"),
                                colorspace: m.str("colorspace"),
                                pattern: m.opt_str("pattern"),
                                extension: m.opt_str("extension"),
                                regex: m.opt_str("regex"),
                            });
                        }
                    }
                    "viewing_rules" => {
                        for r in seq(v) {
                            let m = Fields::new(r)?;
                            c.viewing_rules.push(ViewingRule {
                                name: m.str("name"),
                                colorspaces: m.list("colorspaces"),
                                encodings: m.list("encodings"),
                            });
                        }
                    }
                    "shared_views" => {
                        for r in seq(v) {
                            c.shared_views.push(read_view(r)?);
                        }
                    }
                    "displays" => {
                        let m = untag(v).as_mapping().context("displays")?;
                        for (dk, dv) in m.iter() {
                            let mut d = Display {
                                name: string(dk),
                                ..Default::default()
                            };
                            for item in seq(dv) {
                                match tag_of(item).as_deref() {
                                    Some("Views") => {
                                        for n in seq(item) {
                                            let n = string(n);
                                            d.order.push(n.clone());
                                            d.shared.push(n);
                                        }
                                    }
                                    _ => {
                                        let view = read_view(item)?;
                                        d.order.push(view.name.clone());
                                        d.views.push(view);
                                    }
                                }
                            }
                            c.displays.push(d);
                        }
                    }
                    "active_displays" => c.active_displays = list(v),
                    "active_views" => c.active_views = list(v),
                    "inactive_colorspaces" => {
                        let l = list(v);
                        // applied after the colour spaces are read
                        c.environment.push(("\u{0}inactive".into(), l.join("\u{0}")));
                    }
                    "looks" => {
                        for l in seq(v) {
                            let m = Fields::new(l)?;
                            c.looks.push(Look {
                                name: m.str("name"),
                                process_space: m.str("process_space"),
                                description: m.str("description"),
                                transform: m.transform("transform")?,
                                inverse_transform: m.transform("inverse_transform")?,
                            });
                        }
                    }
                    "default_view_transform" => c.default_view_transform = string(v),
                    "view_transforms" => {
                        for t in seq(v) {
                            let m = Fields::new(t)?;
                            let name = m.str("name");
                            let has = |kind| m.has(&format!("to_{kind}_reference")) || m.has(&format!("from_{kind}_reference"));
                            let (reference, to_ref, from_ref) = match (has("scene"), has("display")) {
                                (true, false) => (Reference::Scene, m.transform("to_scene_reference")?, m.transform("from_scene_reference")?),
                                (false, true) => (
                                    Reference::Display,
                                    m.transform("to_display_reference")?,
                                    m.transform("from_display_reference")?,
                                ),
                                (false, false) => bail!("view transform \"{name}\" has no transform"),
                                (true, true) => bail!("view transform \"{name}\" has both a scene and a display reference"),
                            };
                            c.view_transforms.push(ViewTransform {
                                name,
                                description: m.str("description"),
                                reference,
                                to_ref,
                                from_ref,
                            });
                        }
                    }
                    "colorspaces" | "display_colorspaces" => {
                        let display = k == "display_colorspaces";
                        for cs in seq(v) {
                            c.colorspaces.push(read_colorspace(cs, display).with_context(|| {
                                let n = Fields::new(cs).map(|m| m.str("name")).unwrap_or_default();
                                format!("colour space \"{n}\"")
                            })?);
                        }
                    }
                    "named_transforms" => {
                        for t in seq(v) {
                            let m = Fields::new(t)?;
                            c.named_transforms.push(NamedTransform {
                                name: m.str("name"),
                                aliases: m.list("aliases"),
                                family: m.str("family"),
                                description: m.str("description"),
                                encoding: m.str("encoding"),
                                transform: m.transform("transform")?,
                                inverse_transform: m.transform("inverse_transform")?,
                            });
                        }
                    }
                    _ => {}
                }
                Ok(())
            })();
            r.with_context(|| format!("\"{k}\""))?;
        }
        if let Some(i) = c.environment.iter().position(|e| e.0 == "\u{0}inactive") {
            let (_, l) = c.environment.remove(i);
            for n in l.split('\u{0}').filter(|n| !n.is_empty()) {
                if let Some(cs) = c.colorspaces.iter_mut().find(|cs| cs.name.eq_ignore_ascii_case(n)) {
                    cs.inactive = true;
                }
            }
        }
        if let Ok(env) = std::env::var("OCIO_INACTIVE_COLORSPACES") {
            for n in env.split([',', ':']).map(str::trim).filter(|n| !n.is_empty()) {
                if let Some(cs) = c.colorspaces.iter_mut().find(|cs| cs.name.eq_ignore_ascii_case(n)) {
                    cs.inactive = true;
                }
            }
        }
        Ok(c)
    }

    // ------------------------------------------------------------ lookups

    /// A colour space by name, alias or role (case-insensitive).
    pub fn colorspace(&self, name: &str) -> Option<&ColorSpace> {
        let n = name.trim();
        if let Some(cs) = self
            .colorspaces
            .iter()
            .find(|c| c.name.eq_ignore_ascii_case(n) || c.aliases.iter().any(|a| a.eq_ignore_ascii_case(n)))
        {
            return Some(cs);
        }
        let role = self.roles.iter().find(|r| r.0.eq_ignore_ascii_case(n))?;
        if role.1.eq_ignore_ascii_case(n) {
            return None;
        }
        self.colorspaces
            .iter()
            .find(|c| c.name.eq_ignore_ascii_case(&role.1) || c.aliases.iter().any(|a| a.eq_ignore_ascii_case(&role.1)))
    }

    pub fn role(&self, role: &str) -> Option<&ColorSpace> {
        let r = self.roles.iter().find(|r| r.0.eq_ignore_ascii_case(role))?;
        self.colorspace(&r.1)
    }

    pub fn named_transform(&self, name: &str) -> Option<&NamedTransform> {
        let n = name.trim();
        self.named_transforms
            .iter()
            .find(|t| t.name.eq_ignore_ascii_case(n) || t.aliases.iter().any(|a| a.eq_ignore_ascii_case(n)))
    }

    pub fn view_transform(&self, name: &str) -> Option<&ViewTransform> {
        self.view_transforms.iter().find(|t| t.name.eq_ignore_ascii_case(name.trim()))
    }

    pub fn look(&self, name: &str) -> Option<&Look> {
        self.looks.iter().find(|l| l.name.eq_ignore_ascii_case(name.trim()))
    }

    pub fn display(&self, name: &str) -> Option<&Display> {
        self.displays.iter().find(|d| d.name.eq_ignore_ascii_case(name.trim()))
    }

    /// The view transform used between the scene and display references
    /// (`default_view_transform`, else the first scene-referred one).
    pub fn default_scene_to_display(&self) -> Option<&ViewTransform> {
        if let Some(v) = self.view_transform(&self.default_view_transform)
            && v.reference == Reference::Scene
        {
            return Some(v);
        }
        self.view_transforms.iter().find(|v| v.reference == Reference::Scene)
    }

    /// `active_displays` (or `$OCIO_ACTIVE_DISPLAYS`) applied: the displays a menu lists.
    pub fn active_displays(&self) -> Vec<&Display> {
        let env = std::env::var("OCIO_ACTIVE_DISPLAYS")
            .ok()
            .map(|s| split_list(&s))
            .filter(|l| !l.is_empty());
        let active = env.as_ref().unwrap_or(&self.active_displays);
        if active.is_empty() {
            return self.displays.iter().collect();
        }
        let l: Vec<&Display> = active.iter().filter_map(|n| self.display(n)).collect();
        if l.is_empty() { self.displays.iter().collect() } else { l }
    }

    /// A display's view by name: its own, else a shared view it lists.
    pub fn view(&self, display: &Display, name: &str) -> Option<View> {
        if let Some(v) = display.views.iter().find(|v| v.name.eq_ignore_ascii_case(name)) {
            return Some(v.clone());
        }
        if display.shared.iter().any(|s| s.eq_ignore_ascii_case(name)) {
            return self.shared_views.iter().find(|v| v.name.eq_ignore_ascii_case(name)).cloned();
        }
        None
    }

    /// The views a menu lists for `display` (`active_views` / `$OCIO_ACTIVE_VIEWS` applied, in
    /// the active list's order as OCIO does), and, when `colorspace` is given, only those its
    /// viewing rules allow for that colour space.
    pub fn active_views(&self, display: &Display, colorspace: Option<&str>) -> Vec<View> {
        let env = std::env::var("OCIO_ACTIVE_VIEWS").ok().map(|s| split_list(&s)).filter(|l| !l.is_empty());
        let active = env.as_ref().unwrap_or(&self.active_views);
        let all: Vec<View> = display.order.iter().filter_map(|n| self.view(display, n)).collect();
        let mut views: Vec<View> = if active.is_empty() {
            all.clone()
        } else {
            let l: Vec<View> = active
                .iter()
                .filter_map(|a| all.iter().find(|v| v.name.eq_ignore_ascii_case(a)).cloned())
                .collect();
            if l.is_empty() { all.clone() } else { l }
        };
        if let Some(cs) = colorspace.and_then(|c| self.colorspace(c)) {
            let ok: Vec<View> = views.iter().filter(|v| self.view_allowed(v, cs)).cloned().collect();
            if !ok.is_empty() {
                views = ok;
            }
        }
        views
    }

    fn view_allowed(&self, v: &View, cs: &ColorSpace) -> bool {
        if v.rule.is_empty() {
            return true;
        }
        let Some(rule) = self.viewing_rules.iter().find(|r| r.name.eq_ignore_ascii_case(&v.rule)) else {
            return true;
        };
        rule.colorspaces.iter().any(|n| self.colorspace(n).is_some_and(|c| c.name == cs.name))
            || (!cs.encoding.is_empty() && rule.encodings.iter().any(|e| e.eq_ignore_ascii_case(&cs.encoding)))
    }

    /// The colour space the file rules give a file (`None`: no rule matched, or the rule names
    /// a missing space). OCIO's rules: glob `pattern` and `extension`, or `regex`, on the path;
    /// `Default` matches anything; `ColorSpaceNamePathSearch` looks for a colour space name in
    /// the path (the longest, rightmost).
    pub fn colorspace_from_rules(&self, path: &Path) -> Option<&ColorSpace> {
        let full = path.to_string_lossy().replace('\\', "/");
        for r in &self.file_rules {
            if r.name.eq_ignore_ascii_case("ColorSpaceNamePathSearch") {
                if let Some(cs) = self.colorspace_in_path(&full) {
                    return Some(cs);
                }
                continue;
            }
            if r.name.eq_ignore_ascii_case("Default") {
                return self.colorspace(&r.colorspace);
            }
            let hit = match &r.regex {
                Some(re) => crate::glob::regex_match(re, &full),
                None => crate::glob::rule_match(r.pattern.as_deref().unwrap_or(""), r.extension.as_deref().unwrap_or(""), &full),
            };
            if hit {
                return self.colorspace(&r.colorspace);
            }
        }
        // v1 configs: strictparsing off would use the default role; leave it to the caller
        None
    }

    /// The colour space whose name appears in the path (the rightmost; the longest at a place).
    pub fn colorspace_in_path(&self, path: &str) -> Option<&ColorSpace> {
        let p = path.to_ascii_lowercase();
        let mut best: Option<(usize, usize, &ColorSpace)> = None;
        for cs in &self.colorspaces {
            for n in std::iter::once(&cs.name).chain(cs.aliases.iter()) {
                let n = n.to_ascii_lowercase();
                if n.is_empty() {
                    continue;
                }
                if let Some(i) = p.rfind(&n) {
                    let end = i + n.len();
                    if best.is_none_or(|b| end > b.0 || (end == b.0 && n.len() > b.1)) {
                        best = Some((end, n.len(), cs));
                    }
                }
            }
        }
        best.map(|b| b.2)
    }

    /// Resolves `$VAR` / `${VAR}` from the config's environment, then the process's.
    pub fn resolve_vars(&self, s: &str) -> String {
        let lookup = |name: &str| -> Option<String> {
            std::env::var(name)
                .ok()
                .or_else(|| self.environment.iter().find(|e| e.0 == name).map(|e| e.1.clone()))
        };
        let mut out = String::new();
        let mut rest = s;
        while let Some(i) = rest.find('$') {
            out.push_str(&rest[..i]);
            let after = &rest[i + 1..];
            let (name, len) = if let Some(b) = after.strip_prefix('{') {
                match b.find('}') {
                    Some(e) => (&b[..e], e + 2),
                    None => ("", 0),
                }
            } else {
                let e = after.find(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).unwrap_or(after.len());
                (&after[..e], e)
            };
            match (len, lookup(name)) {
                (l, Some(v)) if l > 0 => out.push_str(&v),
                _ => out.push_str(&rest[i..i + 1 + len]),
            }
            rest = &rest[i + 1 + len..];
        }
        out.push_str(rest);
        out
    }

    /// Finds a FileTransform's file: absolute, else in each search path (relative to the
    /// config's directory), else beside the config.
    pub fn find_file(&self, src: &str) -> Result<PathBuf> {
        let src = self.resolve_vars(src);
        let p = Path::new(&src);
        if p.is_absolute() {
            if archive::is_file(p) {
                return Ok(p.to_path_buf());
            }
            bail!("LUT file {} not found", p.display());
        }
        let mut tried = Vec::new();
        for sp in &self.search_paths {
            let sp = self.resolve_vars(sp);
            let base = if Path::new(&sp).is_absolute() {
                PathBuf::from(&sp)
            } else {
                self.working_dir.join(&sp)
            };
            let f = base.join(p);
            if archive::is_file(&f) {
                return Ok(f);
            }
            tried.push(base.display().to_string());
        }
        let f = self.working_dir.join(p);
        if archive::is_file(&f) {
            return Ok(f);
        }
        bail!(
            "LUT file \"{src}\" not found in the search path ({})",
            if tried.is_empty() {
                self.working_dir.display().to_string()
            } else {
                tried.join(", ")
            }
        )
    }

    /// Family path of a colour space split by the separator (for grouped menus).
    pub fn family_path<'a>(&self, family: &'a str) -> Vec<&'a str> {
        match self.family_separator.or(if self.version.0 >= 2 { Some('/') } else { None }) {
            Some(sep) => family.split(sep).filter(|s| !s.is_empty()).collect(),
            None if family.is_empty() => Vec::new(),
            None => vec![family],
        }
    }
}

fn split_list(s: &str) -> Vec<String> {
    s.split([',', ':']).map(|v| v.trim().to_string()).filter(|v| !v.is_empty()).collect()
}

/// OCIO search paths are ':'-separated; keep Windows drive letters ("C:\luts") together.
fn split_search_path(s: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for part in s.split(':') {
        if let Some(last) = out.last_mut()
            && last.len() == 1
            && last.chars().all(|c| c.is_ascii_alphabetic())
            && (part.starts_with('\\') || part.starts_with('/'))
        {
            last.push(':');
            last.push_str(part);
            continue;
        }
        out.push(part.to_string());
    }
    out.into_iter().map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect()
}

fn read_colorspace(node: &Yaml, display: bool) -> Result<ColorSpace> {
    let m = Fields::new(node)?;
    const SCENE: [[&str; 2]; 2] = [["to_reference", "to_scene_reference"], ["from_reference", "from_scene_reference"]];
    const DISPLAY: [[&str; 2]; 2] = [["to_display_reference"; 2], ["from_display_reference"; 2]];
    let (reference, [to, from], other) = if display {
        (Reference::Display, DISPLAY, SCENE)
    } else {
        (Reference::Scene, SCENE, DISPLAY)
    };
    if let Some(k) = other.concat().into_iter().find(|k| m.has(k)) {
        bail!("{k} in a {} colour space", if display { "display" } else { "scene" });
    }
    // (the later of two names for the same)
    let last = |keys: [&str; 2]| {
        m.0.iter()
            .rev()
            .find(|(k, _)| keys.contains(&k.as_str()))
            .map_or(Ok(None), |(k, _)| m.transform(k))
    };
    let (to_ref, from_ref) = (last(to)?, last(from)?);
    Ok(ColorSpace {
        name: m.str("name"),
        aliases: m.list("aliases"),
        family: m.str("family"),
        description: m.str("description"),
        encoding: m.str("encoding"),
        categories: m.list("categories"),
        equality_group: m.str("equalitygroup"),
        is_data: m.bool("isdata"),
        reference,
        to_ref,
        from_ref,
        allocation: m.str("allocation"),
        allocation_vars: m.get("allocationvars").map(floats).transpose()?.unwrap_or_default(),
        interop_id: m.str("interop_id"),
        inactive: false,
    })
}

fn read_view(node: &Yaml) -> Result<View> {
    let m = Fields::new(node)?;
    let vt = m.opt_str("view_transform");
    let cs = if vt.is_some() {
        m.opt_str("display_colorspace").unwrap_or_else(|| m.str("colorspace"))
    } else {
        m.opt_str("colorspace").unwrap_or_else(|| m.str("display_colorspace"))
    };
    Ok(View {
        name: m.str("name"),
        view_transform: vt,
        colorspace: cs,
        looks: m.opt_str("looks").unwrap_or_else(|| m.str("look")),
        rule: m.str("rule"),
        description: m.str("description"),
    })
}

// ------------------------------------------------------------ YAML helpers

pub(crate) fn untag<'a>(y: &'a Yaml<'a>) -> &'a Yaml<'a> {
    match y {
        Yaml::Tagged(_, inner) => untag(inner),
        y => y,
    }
}

pub(crate) fn tag_of(y: &Yaml) -> Option<String> {
    match y {
        Yaml::Tagged(t, _) => Some(t.suffix.trim_start_matches('<').trim_end_matches('>').to_string()),
        _ => None,
    }
}

pub(crate) fn scalar_string(y: &Yaml) -> Option<String> {
    match untag(y) {
        Yaml::Value(Scalar::String(s)) => Some(s.to_string()),
        Yaml::Value(Scalar::Integer(i)) => Some(i.to_string()),
        Yaml::Value(Scalar::FloatingPoint(f)) => {
            let f = f.into_inner();
            Some(if f.fract() == 0.0 && f.abs() < 1e15 {
                format!("{f:.1}")
            } else {
                f.to_string()
            })
        }
        Yaml::Value(Scalar::Boolean(b)) => Some(b.to_string()),
        Yaml::Representation(s, _, _) => Some(s.to_string()),
        _ => None,
    }
}

pub(crate) fn string(y: &Yaml) -> String {
    scalar_string(y).unwrap_or_default()
}

pub(crate) fn number(y: &Yaml) -> Result<f64> {
    match untag(y) {
        Yaml::Value(Scalar::Integer(i)) => Ok(*i as f64),
        Yaml::Value(Scalar::FloatingPoint(f)) => Ok(f.into_inner()),
        Yaml::Value(Scalar::String(s)) => s.trim().parse().map_err(|_| anyhow!("number expected, got \"{s}\"")),
        Yaml::Representation(s, _, _) => s.trim().parse().map_err(|_| anyhow!("number expected, got \"{s}\"")),
        other => bail!("number expected, got {other:?}"),
    }
}

pub(crate) fn floats(y: &Yaml) -> Result<Vec<f64>> {
    match untag(y).as_sequence() {
        Some(s) => s.iter().map(number).collect(),
        None => Ok(vec![number(y)?]),
    }
}

fn seq<'a>(y: &'a Yaml<'a>) -> Vec<&'a Yaml<'a>> {
    untag(y).as_sequence().map(|s| s.iter().collect()).unwrap_or_default()
}

fn list(y: &Yaml) -> Vec<String> {
    match untag(y).as_sequence() {
        Some(s) => s.iter().map(string).filter(|s| !s.is_empty()).collect(),
        None => split_list(&string(y)),
    }
}

/// A YAML mapping's fields by key, without the empty ones: a key with no value is as good as
/// not there, as in OpenColorIO.
pub(crate) struct Fields<'a>(Vec<(String, &'a Yaml<'a>)>);

impl<'a> Fields<'a> {
    pub fn new(y: &'a Yaml<'a>) -> Result<Fields<'a>> {
        let m = untag(y).as_mapping().ok_or_else(|| anyhow!("mapping expected"))?;
        Ok(Fields(m.iter().filter(|(_, v)| !v.is_null()).map(|(k, v)| (string(k), v)).collect()))
    }
    pub fn get(&self, k: &str) -> Option<&'a Yaml<'a>> {
        self.0.iter().find(|e| e.0 == k).map(|e| e.1)
    }
    pub fn has(&self, k: &str) -> bool {
        self.get(k).is_some()
    }
    pub fn str(&self, k: &str) -> String {
        self.get(k).map(string).unwrap_or_default()
    }
    pub fn opt_str(&self, k: &str) -> Option<String> {
        self.get(k).map(string).filter(|s| !s.is_empty())
    }
    pub fn list(&self, k: &str) -> Vec<String> {
        self.get(k).map(list).unwrap_or_default()
    }
    pub fn bool(&self, k: &str) -> bool {
        self.get(k)
            .is_some_and(|v| matches!(untag(v), Yaml::Value(Scalar::Boolean(true))) || string(v).eq_ignore_ascii_case("true"))
    }
    pub fn num(&self, k: &str) -> Result<Option<f64>> {
        self.get(k).map(number).transpose().with_context(|| k.to_string())
    }
    pub fn nums(&self, k: &str) -> Result<Option<Vec<f64>>> {
        self.get(k).map(floats).transpose().with_context(|| k.to_string())
    }
    pub fn transform(&self, k: &str) -> Result<Option<Transform>> {
        self.get(k).map(Transform::from_yaml).transpose().with_context(|| k.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_configs_parse() {
        for (name, _) in BUILTIN {
            let c = Config::load(&format!("ocio://{name}")).unwrap();
            assert!(c.colorspaces.len() > 10, "{name}");
            assert!(c.role("scene_linear").is_some(), "{name}");
            assert!(!c.active_displays().is_empty());
        }
        let c = Config::load("ocio://studio-config-latest").unwrap();
        let d = c.display("sRGB - Display").unwrap();
        let v = c.active_views(d, None);
        assert!(
            v.iter().any(|v| v.name == "ACES 2.0 - SDR 100 nits (Rec.709)"),
            "{:?}",
            v.iter().map(|v| &v.name).collect::<Vec<_>>()
        );
        assert_eq!(c.colorspace_from_rules(Path::new("C:/shots/a.1001.exr")).unwrap().name, "ACES2065-1");
        assert_eq!(
            c.colorspace_from_rules(Path::new("C:/shots/a.mov")).unwrap().name,
            "Rec.1886 Rec.709 - Display"
        );
        assert_eq!(c.colorspace_from_rules(Path::new("C:/shots/a.png")).unwrap().name, "sRGB - Display");
    }

    #[test]
    fn search_path_split() {
        assert_eq!(split_search_path("luts:C:\\x\\luts:/abs"), vec!["luts", "C:\\x\\luts", "/abs"]);
    }
}
