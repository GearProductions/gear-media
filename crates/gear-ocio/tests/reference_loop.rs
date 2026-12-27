//! A damaged config whose transforms refer back to themselves (a colour space converting
//! through itself, two named transforms through each other, a look through itself) is refused
//! with an error, not followed until the stack runs out.

use gear_ocio::config::Config;
use gear_ocio::pipeline;
use std::path::Path;

const HEAD: &str = "ocio_profile_version: 2

roles:
  scene_linear: lin

displays:
  sRGB:
    - !<View> {name: Raw, colorspace: lin}

colorspaces:
  - !<ColorSpace>
    name: lin
";

fn cfg(rest: &str) -> Config {
    Config::parse(&format!("{HEAD}{rest}"), Path::new("")).unwrap()
}

// each case in its own thread with a small stack: a loop fails fast there rather than taking the
// test runner down with it
fn refused(rest: &'static str, run: fn(&Config) -> anyhow::Result<Vec<gear_ocio::ops::Op>>) -> String {
    std::thread::Builder::new()
        .stack_size(4 << 20)
        .spawn(move || run(&cfg(rest)).map(|_| ()).unwrap_err().to_string())
        .unwrap()
        .join()
        .expect("the loop ran the stack out")
}

#[test]
fn nested_groups() {
    use gear_ocio::transform::{Kind, Transform};
    let c = cfg("");
    let mut group = Transform::new(Kind::Group(Vec::new()));
    for _ in 1..33 {
        group = Transform::new(Kind::Group(vec![group]));
    }
    let build = |t| gear_ocio::build::transform(&c, t, false);
    build(&group).unwrap();
    let deeper = Transform::new(Kind::Group(vec![group.clone()]));
    assert!(build(&deeper).is_err());
    build(&group).unwrap();
}

#[test]
fn a_colour_space_through_itself_is_refused() {
    let e = refused(
        "
  - !<ColorSpace>
    name: loop
    to_scene_reference: !<ColorSpaceTransform> {src: loop, dst: lin}
",
        |c| pipeline::input_ops(c, "loop"),
    );
    assert!(e.contains("loop"), "{e}");
}

#[test]
fn two_colour_spaces_through_each_other_are_refused() {
    refused(
        "
  - !<ColorSpace>
    name: a
    to_scene_reference: !<ColorSpaceTransform> {src: b, dst: lin}
  - !<ColorSpace>
    name: b
    to_scene_reference: !<ColorSpaceTransform> {src: a, dst: lin}
",
        |c| pipeline::input_ops(c, "a"),
    );
}

#[test]
fn named_transforms_through_each_other_are_refused() {
    refused(
        "
named_transforms:
  - !<NamedTransform>
    name: n1
    transform: !<ColorSpaceTransform> {src: n2, dst: lin}
  - !<NamedTransform>
    name: n2
    transform: !<ColorSpaceTransform> {src: n1, dst: lin}
",
        |c| pipeline::input_ops(c, "n1"),
    );
}

#[test]
fn a_look_through_itself_is_refused() {
    refused(
        "
looks:
  - !<Look>
    name: grade
    process_space: lin
    transform: !<LookTransform> {src: lin, dst: lin, looks: grade}
",
        |c| pipeline::view_ops(c, "sRGB", "Raw", "grade"),
    );
}

#[test]
fn a_space_used_twice_without_a_loop_still_builds() {
    // the same colour space reached by two branches of a group is not a loop
    let c = cfg("
  - !<ColorSpace>
    name: half
    to_scene_reference: !<MatrixTransform> {matrix: [0.5, 0, 0, 0, 0, 0.5, 0, 0, 0, 0, 0.5, 0, 0, 0, 0, 1]}
  - !<ColorSpace>
    name: quarter
    to_scene_reference: !<GroupTransform>
      children:
        - !<ColorSpaceTransform> {src: half, dst: lin}
        - !<ColorSpaceTransform> {src: half, dst: lin}
");
    assert!(!pipeline::input_ops(&c, "quarter").unwrap().is_empty());
}
