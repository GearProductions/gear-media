//! RGB colour space primaries and matrix helpers (f32, row-major 3x3,
//! column-vector convention: `m * v`).

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat3(pub [f32; 9]);

impl Mat3 {
    pub const IDENTITY: Mat3 = Mat3([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);

    pub fn diag(s: [f32; 3]) -> Mat3 {
        Mat3([s[0], 0.0, 0.0, 0.0, s[1], 0.0, 0.0, 0.0, s[2]])
    }

    #[inline]
    pub fn mul_vec(&self, v: [f32; 3]) -> [f32; 3] {
        let m = &self.0;
        [
            m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
            m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
            m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
        ]
    }

    pub fn mul(&self, b: &Mat3) -> Mat3 {
        let a = self.0.map(|v| v as f64);
        let b = b.0.map(|v| v as f64);
        Mat3(mul3_f64(&a, &b).map(|v| v as f32))
    }

    pub fn inverse(&self) -> Mat3 {
        // Computed in f64 for accuracy.
        let m: [f64; 9] = self.0.map(|v| v as f64);
        Mat3(inv3_f64(&m).map(|v| v as f32))
    }
}

fn mul_vec3_f64(m: &[f64; 9], v: [f64; 3]) -> [f64; 3] {
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}

fn mul3_f64(a: &[f64; 9], b: &[f64; 9]) -> [f64; 9] {
    [
        a[0] * b[0] + a[1] * b[3] + a[2] * b[6],
        a[0] * b[1] + a[1] * b[4] + a[2] * b[7],
        a[0] * b[2] + a[1] * b[5] + a[2] * b[8],
        a[3] * b[0] + a[4] * b[3] + a[5] * b[6],
        a[3] * b[1] + a[4] * b[4] + a[5] * b[7],
        a[3] * b[2] + a[4] * b[5] + a[5] * b[8],
        a[6] * b[0] + a[7] * b[3] + a[8] * b[6],
        a[6] * b[1] + a[7] * b[4] + a[8] * b[7],
        a[6] * b[2] + a[7] * b[5] + a[8] * b[8],
    ]
}

fn inv3_f64(m: &[f64; 9]) -> [f64; 9] {
    let det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
    let inv_det = 1.0 / det;
    [
        (m[4] * m[8] - m[5] * m[7]) * inv_det,
        (m[2] * m[7] - m[1] * m[8]) * inv_det,
        (m[1] * m[5] - m[2] * m[4]) * inv_det,
        (m[5] * m[6] - m[3] * m[8]) * inv_det,
        (m[0] * m[8] - m[2] * m[6]) * inv_det,
        (m[2] * m[3] - m[0] * m[5]) * inv_det,
        (m[3] * m[7] - m[4] * m[6]) * inv_det,
        (m[1] * m[6] - m[0] * m[7]) * inv_det,
        (m[0] * m[4] - m[1] * m[3]) * inv_det,
    ]
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Primaries {
    pub red: [f32; 2],
    pub green: [f32; 2],
    pub blue: [f32; 2],
    pub white: [f32; 2],
}

impl Primaries {
    pub const AP0: Primaries = Primaries {
        red: [0.7347, 0.2653],
        green: [0.0, 1.0],
        blue: [0.0001, -0.077],
        white: [0.32168, 0.33767],
    };
    pub const AP1: Primaries = Primaries {
        red: [0.713, 0.293],
        green: [0.165, 0.830],
        blue: [0.128, 0.044],
        white: [0.32168, 0.33767],
    };
    pub const REC709: Primaries = Primaries {
        red: [0.64, 0.33],
        green: [0.30, 0.60],
        blue: [0.15, 0.06],
        white: [0.3127, 0.3290],
    };
    pub const P3_D65: Primaries = Primaries {
        red: [0.680, 0.320],
        green: [0.265, 0.690],
        blue: [0.150, 0.060],
        white: [0.3127, 0.3290],
    };
    /// CAM16 "primaries" used by the ACES 2 model (an LMS-like space).
    pub const CAM16: Primaries = Primaries {
        red: [0.8336, 0.1735],
        green: [2.3854, -1.4659],
        blue: [0.087, -0.125],
        white: [0.333, 0.333],
    };
    pub const REC2020: Primaries = Primaries {
        red: [0.708, 0.292],
        green: [0.170, 0.797],
        blue: [0.131, 0.046],
        white: [0.3127, 0.3290],
    };
    pub const SGAMUT3_CINE: Primaries = Primaries {
        red: [0.766, 0.275],
        green: [0.225, 0.800],
        blue: [0.089, -0.087],
        white: [0.3127, 0.3290],
    };
    pub const SGAMUT3: Primaries = Primaries {
        red: [0.730, 0.280],
        green: [0.140, 0.855],
        blue: [0.100, -0.050],
        white: [0.3127, 0.3290],
    };
    pub const AWG3: Primaries = Primaries {
        red: [0.6840, 0.3130],
        green: [0.2210, 0.8480],
        blue: [0.0861, -0.1020],
        white: [0.3127, 0.3290],
    };
    pub const AWG4: Primaries = Primaries {
        red: [0.7347, 0.2653],
        green: [0.1424, 0.8576],
        blue: [0.0991, -0.0308],
        white: [0.3127, 0.3290],
    };
    pub const RWG: Primaries = Primaries {
        red: [0.780308, 0.304253],
        green: [0.121595, 1.493994],
        blue: [0.095612, -0.084589],
        white: [0.3127, 0.3290],
    };
    pub const CINEMA_GAMUT: Primaries = Primaries {
        red: [0.74, 0.27],
        green: [0.17, 1.14],
        blue: [0.08, -0.10],
        white: [0.3127, 0.3290],
    };
    /// DCI-P3 with the DCI white (SMPTE RP 431-2).
    pub const P3_DCI: Primaries = Primaries {
        red: [0.680, 0.320],
        green: [0.265, 0.690],
        blue: [0.150, 0.060],
        white: [0.314, 0.351],
    };
    /// CIE XYZ itself. Its primaries are not real colours: [`Self::rgb_to_xyz`] does not hold for it.
    pub const CIE_XYZ: Primaries = Primaries {
        red: [1.0, 0.0],
        green: [0.0, 1.0],
        blue: [0.0, 0.0],
        white: [0.3127, 0.3290],
    };
    pub const VGAMUT: Primaries = Primaries {
        red: [0.730, 0.280],
        green: [0.165, 0.840],
        blue: [0.100, -0.030],
        white: [0.3127, 0.3290],
    };

    fn rgb_to_xyz_f64(&self) -> [f64; 9] {
        let xyz = |c: [f32; 2]| -> [f64; 3] {
            let (x, y) = (c[0] as f64, c[1] as f64);
            [x / y, 1.0, (1.0 - x - y) / y]
        };
        let r = xyz(self.red);
        let g = xyz(self.green);
        let b = xyz(self.blue);
        let w = xyz(self.white);
        let m = [
            r[0], g[0], b[0], //
            r[1], g[1], b[1], //
            r[2], g[2], b[2],
        ];
        let s = mul_vec3_f64(&inv3_f64(&m), w);
        [
            m[0] * s[0],
            m[1] * s[1],
            m[2] * s[2], //
            m[3] * s[0],
            m[4] * s[1],
            m[5] * s[2], //
            m[6] * s[0],
            m[7] * s[1],
            m[8] * s[2],
        ]
    }

    /// RGB → XYZ (no chromatic adaptation), white normalised to Y = 1.
    pub fn rgb_to_xyz(&self) -> Mat3 {
        Mat3(self.rgb_to_xyz_f64().map(|v| v as f32))
    }

    pub fn xyz_to_rgb(&self) -> Mat3 {
        Mat3(inv3_f64(&self.rgb_to_xyz_f64()).map(|v| v as f32))
    }

    /// src RGB → dst RGB without white-point adaptation (exactly the identity for the same
    /// primaries: an f32 round trip through XYZ leaves 1e-7 terms, which PQ's slope at black
    /// makes visible in code values).
    pub fn conversion_to(&self, dst: &Primaries) -> Mat3 {
        if self == dst {
            return Mat3::IDENTITY;
        }
        let m = mul3_f64(&inv3_f64(&dst.rgb_to_xyz_f64()), &self.rgb_to_xyz_f64());
        Mat3(m.map(|v| v as f32))
    }

    /// src RGB → dst RGB with Bradford chromatic adaptation between the two
    /// white points.
    pub fn conversion_to_adapted(&self, dst: &Primaries) -> Mat3 {
        if self == dst {
            return Mat3::IDENTITY;
        }
        let src_w = Self::white_xyz_f64(self.white);
        let dst_w = Self::white_xyz_f64(dst.white);
        let adapt = bradford_adapt_f64(src_w, dst_w);
        let m = mul3_f64(&mul3_f64(&inv3_f64(&dst.rgb_to_xyz_f64()), &adapt), &self.rgb_to_xyz_f64());
        Mat3(m.map(|v| v as f32))
    }

    fn white_xyz_f64(w: [f32; 2]) -> [f64; 3] {
        let (x, y) = (w[0] as f64, w[1] as f64);
        [x / y, 1.0, (1.0 - x - y) / y]
    }
}

fn bradford_adapt_f64(src: [f64; 3], dst: [f64; 3]) -> [f64; 9] {
    const BRADFORD: [f64; 9] = [
        0.8951, 0.2664, -0.1614, //
        -0.7502, 1.7135, 0.0367, //
        0.0389, -0.0685, 1.0296,
    ];
    let s = mul_vec3_f64(&BRADFORD, src);
    let d = mul_vec3_f64(&BRADFORD, dst);
    let scale = [d[0] / s[0], 0.0, 0.0, 0.0, d[1] / s[1], 0.0, 0.0, 0.0, d[2] / s[2]];
    mul3_f64(&mul3_f64(&inv3_f64(&BRADFORD), &scale), &BRADFORD)
}

/// Bradford von Kries adaptation matrix from `src` white XYZ to `dst` white XYZ.
pub fn bradford_adapt(src: [f32; 3], dst: [f32; 3]) -> Mat3 {
    let m = bradford_adapt_f64(src.map(|v| v as f64), dst.map(|v| v as f64));
    Mat3(m.map(|v| v as f32))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rec709_matrix_matches_reference() {
        let m = Primaries::REC709.rgb_to_xyz();
        assert!((m.0[0] - 0.4124).abs() < 1e-3);
        assert!((m.0[4] - 0.7152).abs() < 1e-3);
        assert!((m.0[8] - 0.9505).abs() < 1e-3);
    }

    #[test]
    fn inverse_roundtrip() {
        let m = Primaries::AP1.rgb_to_xyz();
        let i = m.mul(&m.inverse());
        for k in 0..9 {
            let e = if k % 4 == 0 { 1.0 } else { 0.0 };
            assert!((i.0[k] - e).abs() < 1e-6, "k={k}: {}", i.0[k]);
        }
    }

    #[test]
    fn adapted_roundtrip_and_identity() {
        assert_eq!(Primaries::AP0.conversion_to_adapted(&Primaries::AP0), Mat3::IDENTITY);
        let fwd = Primaries::AP0.conversion_to_adapted(&Primaries::REC709);
        let rev = Primaries::REC709.conversion_to_adapted(&Primaries::AP0);
        let id = rev.mul(&fwd);
        for k in 0..9 {
            let e = if k % 4 == 0 { 1.0 } else { 0.0 };
            assert!((id.0[k] - e).abs() < 1e-6, "k={k}: {}", id.0[k]);
        }
    }
}
