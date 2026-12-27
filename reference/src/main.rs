//! `reference check [CONFIG...] [--every N] [--gpu]`: gear-ocio against OpenColorIO on every colour
//! space and view of the configs; exit 1 when one is off. When none is named: the built-in configs, the
//! tests' own, and one that has every built-in transform. `--gpu` also runs the shader, on the driver wgpu picks.
//! `reference record`: writes OpenColorIO's answers for `gear-ocio/tests/cpu`.

use anyhow::{Context, Result, bail};
use reference::{Pair, builtins, check, gpu::Gpu, record};
use std::path::PathBuf;

fn main() -> Result<()> {
    let ocio = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../crates/gear-ocio"));
    let own = ocio.join("tests/cpu/ops.ocio").display().to_string();
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("record") => {
            let answers = record(&Pair::load(&own)?.context("refused")?)?;
            let bytes: Vec<u8> = answers.as_flattened().iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(ocio.join("tests/cpu/expected.f32"), bytes)?;
            println!("{} colours", answers.len());
        }
        Some("check") => {
            let every = args
                .iter()
                .position(|a| a == "--every")
                .map_or(Ok(1), |i| args.get(i + 1).map_or("", |s| s).parse())?;
            let named = args[1..].iter().filter(|a| !a.starts_with("--") && a.parse::<usize>().is_err()).cloned();
            let mut configs: Vec<String> = named.collect();
            if configs.is_empty() {
                let built_in = std::fs::read_dir(ocio.join("configs"))?.flatten().map(|f| f.path().display().to_string());
                let each = std::env::temp_dir().join("gear-ocio-builtins.ocio");
                std::fs::write(&each, builtins())?;
                configs = built_in
                    .filter(|p| p.ends_with(".ocio"))
                    .chain([own, each.display().to_string()])
                    .collect();
            }
            let gpu = if args.iter().any(|a| a == "--gpu") { Some(Gpu::new()?) } else { None };
            let mut wrong = false;
            for path in configs {
                let name = path.rsplit(['/', '\\']).next().unwrap();
                let pair = match Pair::load(&path) {
                    Ok(Some(p)) => p,
                    Ok(None) => {
                        println!("{name}: refused by both");
                        continue;
                    }
                    Err(e) => {
                        println!("{name}: {e:#}");
                        wrong = true;
                        continue;
                    }
                };
                let r = check(&pair, every);
                println!("{name}: {} transforms, {} with OpenColorIO's bits", r.cases, r.same);
                println!("  processor: off by {:.1e} at most ({})", r.cpu.by, r.cpu.at);
                println!(
                    "  shader's maths, {} views: off by {:.3} of a 10-bit code at most ({})",
                    r.shaded, r.shader.by, r.shader.at
                );
                if r.no_shader > 0 {
                    println!("  {} views have an op the shader does not have", r.no_shader);
                }
                r.refused.iter().for_each(|e| println!("  only one can make {e}"));
                wrong |= !r.passed();
                if let Some(g) = &gpu {
                    let (n, worst) = g.check(&pair, every)?;
                    println!(
                        "  {}: {n} transforms, off from the maths by {:.3} of a code at most ({})",
                        g.name, worst.by, worst.at
                    );
                    wrong |= worst.by > reference::SHADER as f64;
                }
            }
            if wrong {
                bail!("not OpenColorIO's results");
            }
        }
        _ => bail!("reference check [CONFIG...] [--every N] [--gpu] | reference record"),
    }
    Ok(())
}
