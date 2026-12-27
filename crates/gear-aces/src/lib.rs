//! gear-aces: the ACES 2.0 output transform to the last bit of OpenColorIO's, and colour primaries
//! with the matrices between them.
//!
//! - [`aces2`]: the transform for one pixel, and the tables its shader and CPU versions share.
//! - [`primaries`]: chromaticities of working, camera and display spaces, RGB to XYZ and RGB to RGB.

pub mod aces2;
pub mod primaries;

pub use primaries::{Mat3, Primaries};
