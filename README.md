# gear-media

Pixels for the Gear apps, in pure Rust. One place for the code that more than one app needs, so that no app keeps a copy.

| Crate | What it does |
|---|---|
| [`gear-ocio`](crates/gear-ocio) | OpenColorIO configs (version 1 and 2, `.ocioz` too): colour spaces, displays and views, looks, LUT and CDL files, grading. On the processor, and as one shader that runs any of them. |
| [`gear-aces`](crates/gear-aces) | The ACES 2.0 output transform, and colour primaries with the matrices between them. |

## Use it

```toml
[dependencies]
gear-ocio = { git = "https://github.com/GearProductions/gear-media", tag = "v0.1.1" }
```

```rust
use gear_ocio::{build, config::Config, cpu::Processor, program::Programs};

let config = Config::load("ocio://studio-config-latest")?; // or a file, or $OCIO with Config::from_env
let mut ops = Vec::new();
build::colorspace_names(&mut ops, &config, "ARRI LogC4", "ACEScg", true)?;
Processor::new(&ops)?.apply_interleaved(&mut pixels, 4); // from any number of threads

let program = Programs::single(&build::optimize(ops))?; // for the shader: `program::WGSL` walks `program.data`
```

The shader reads a transform as data. A new view or config is a new buffer: nothing compiles again.

## Is it OpenColorIO?

On the processor it gives the bits of OpenColorIO 2.5, but for a few transforms that differ by a few millionths. The
shader stays within about half a step of a 10-bit display, except on a colour that is grey but for rounding: its hue is
noise, and a hue curve makes much of it. A program beside the crates checks both, against
[opencolorio-rs](https://github.com/Pixel-Minions/OpenColorIO-rs), a port that gives the official library's bits:

```sh
cargo run --release -p reference -- check                # the built-in configs, every built-in transform and the file formats
cargo run --release -p reference -- check show.ocio      # of yours
cargo run --release -p reference -- check --gpu          # the shader too, on the graphics card
```

On Direct3D 12, ship `dxcompiler.dll` with the app. With Windows' older compiler the shader takes half a minute to build
and some views are off by several steps.

Not done: OpenColorIO 2.6, writing configs and LUT files, exposure and contrast or primary grading in the shader.

## Change it

```sh
cargo test                          # the crates
cargo test --release -p reference   # against OpenColorIO
```

To try a change in an app before it has a tag, add this to the app's `Cargo.toml` and take it out again before you commit:

```toml
[patch."https://github.com/GearProductions/gear-media"]
gear-ocio = { path = "../gear-media/crates/gear-ocio" }
```

An app takes a tag, never a branch. A picture that changes is said in the tag's notes.

## Licence

[Apache License 2.0](LICENSE), Copyright 2026 Gear Productions. Parts are ported from OpenColorIO, under its own BSD licence: see
[NOTICE](NOTICE).
