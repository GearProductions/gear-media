//! Prints the ops gear-ocio builds: `ociops CONFIG SRC DISPLAY VIEW [LOOK]` (the viewer's two
//! halves: SRC to scene_linear, then the view), `ociops CONFIG --builtin STYLE`, or with
//! `--eval R G B` after the view, the fused program's output for that value.

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let cfg = gear_ocio::config::Config::load(&a[1]).unwrap();
    if a[2] == "--builtin" {
        println!("{:#?}", gear_ocio::builtins::ops(&a[3]).unwrap());
        return;
    }
    if let Some(i) = a.iter().position(|s| s == "--eval") {
        let v: Vec<f32> = a[i + 1..i + 4].iter().map(|s| s.parse().unwrap()).collect();
        let ops = gear_ocio::pipeline::fused_ops(&cfg, &a[2], &a[3], &a[4], "").unwrap();
        let p = gear_ocio::program::Programs::single(&ops).unwrap();
        let o = p.run(0, [v[0], v[1], v[2]]);
        println!("{:?} -> {:?} ({:?} in 10-bit codes)", v, o, o.map(|x| x * 1023.0));
        return;
    }
    println!("input {:#?}", gear_ocio::pipeline::input_ops(&cfg, &a[2]).unwrap());
    println!(
        "view {:#?}",
        gear_ocio::pipeline::view_ops(&cfg, &a[3], &a[4], a.get(5).map(String::as_str).unwrap_or("")).unwrap()
    );
}
