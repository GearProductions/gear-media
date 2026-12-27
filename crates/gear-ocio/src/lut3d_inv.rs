//! Inverse 3D LUTs as OCIO renders them by default (`OPTIMIZATION_LUT_INV_FAST`): a forward 48^3
//! LUT (or the LUT's size if larger) sampled from the exact inverse (`MakeFastLut3DFromInverse`,
//! `Lut3DOpData::Compose`). The exact inverse is OCIO's `InvLut3DRenderer`: the LUT extrapolated by
//! one cell on each side, a range tree to find the cells that may hold the input, and a search
//! through each candidate cell's six tetrahedra for the one containing it. Same search order and
//! results as OCIO; added here: each tree node also bounds its cells along 10 diagonal directions,
//! which skips cells the search would reject anyway (about 8x fewer cell tests on a 65^3 LUT).
//!
//! Ported from OpenColorIO 2.5 (`ops/lut3d/Lut3DOpCPU.cpp`, `ops/lut3d/Lut3DOpData.cpp`),
//! BSD-3-Clause, Copyright Contributors to the OpenColorIO Project.

use crate::ops::{Interp, Lut3d};

/// OCIO's grid for the fast inverse.
const GRID: usize = 48;

/// The forward LUT OCIO renders an inverse 3D LUT with (trilinear, inputs in [0, 1]).
pub fn fast_inverse(lut: &Lut3d) -> Lut3d {
    let n = lut.n;
    let size = GRID.max(n);
    let mut values = vec![[0.0f32; 3]; size * size * size];
    if n >= 2 && lut.values.len() == n * n * n {
        let inv = Inverse::new(lut);
        // the composed domain: an identity grid, through a 48^3 identity LUT first when the LUT is larger
        let step = 1.0 / (size as f32 - 1.0);
        let via48 = size > GRID;
        // rows of red handed out one at a time: the cost varies a lot across the cube
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let rows = std::sync::Mutex::new(values.chunks_mut(size).enumerate());
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| {
                    loop {
                        let Some((row, out)) = rows.lock().unwrap().next() else { break };
                        let (g, b) = (row % size, row / size);
                        for (r, o) in out.iter_mut().enumerate() {
                            let mut x = [r as f32 * step, g as f32 * step, b as f32 * step];
                            if via48 {
                                x = identity_trilinear(x);
                            }
                            *o = inv.eval(x);
                        }
                    }
                });
            }
        });
    }
    // the composed LUT takes the new domain's (default) interpolation
    Lut3d {
        n: size,
        values,
        interp: Interp::Linear,
        inverse: false,
        file_depth: lut.file_depth,
    }
}

/// A 48^3 identity LUT through OCIO's trilinear renderer (its SSE2 path, blue then green then red).
fn identity_trilinear(v: [f32; 3]) -> [f32; 3] {
    let m = (GRID - 1) as f32;
    let step = 1.0 / (GRID as f32 - 1.0);
    let idx = v.map(|x| (x * m).max(0.0).min(m));
    let lo = idx.map(|x| x as usize);
    let hi = [0, 1, 2].map(|c| if (lo[c] as f32) < m { lo[c] + 1 } else { lo[c] });
    let w = [0, 1, 2].map(|c| idx[c] - lo[c] as f32);
    let corner = |r: usize, g: usize, b: usize| [r as f32 * step, g as f32 * step, b as f32 * step];
    let lerp = |a: [f32; 3], b: [f32; 3], w: f32| [0, 1, 2].map(|c| a[c] * (1.0 - w) + b[c] * w);
    let b1 = lerp(corner(lo[0], lo[1], lo[2]), corner(lo[0], lo[1], hi[2]), w[2]);
    let b2 = lerp(corner(lo[0], hi[1], lo[2]), corner(lo[0], hi[1], hi[2]), w[2]);
    let b3 = lerp(corner(hi[0], lo[1], lo[2]), corner(hi[0], lo[1], hi[2]), w[2]);
    let b4 = lerp(corner(hi[0], hi[1], lo[2]), corner(hi[0], hi[1], hi[2]), w[2]);
    lerp(lerp(b1, b2, w[1]), lerp(b3, b4, w[1]), w[0])
}

/// One level of the range tree.
#[derive(Default)]
struct Level {
    elems: usize,
    min: Vec<f32>,
    max: Vec<f32>,
    child0: Vec<usize>,
    children: Vec<usize>,
}

/// OCIO's `InvLut3DRenderer`: the extrapolated LUT (blue fastest, as OCIO stores it) and its range tree.
struct Inverse {
    gsz: usize,
    grid: Vec<f32>,
    levels: Vec<Level>,
    base: Vec<[usize; 3]>,
    /// Per tree node (level by level, as `levels`), the extent of its cells' corners along [`DIRS`]:
    /// a value outside it is outside the cells' tetrahedra, where `invert_cell` would fail.
    hull: Vec<Vec<Hull>>,
    scale: f32,
}

/// Directions besides the axes (the range tree has those) a cell's corners are projected on.
const DIRS: [[f32; 3]; 10] = [
    [1.0, 1.0, 0.0],
    [1.0, -1.0, 0.0],
    [1.0, 0.0, 1.0],
    [1.0, 0.0, -1.0],
    [0.0, 1.0, 1.0],
    [0.0, 1.0, -1.0],
    [1.0, 1.0, 1.0],
    [1.0, 1.0, -1.0],
    [1.0, -1.0, 1.0],
    [-1.0, 1.0, 1.0],
];

type Hull = [[f32; 2]; DIRS.len()];

fn dot(d: &[f32; 3], v: &[f32]) -> f32 {
    d[0] * v[0] + d[1] * v[1] + d[2] * v[2]
}

impl Inverse {
    fn new(lut: &Lut3d) -> Inverse {
        let n = lut.n;
        let gsz = n + 2;
        // extrapolate3DArray: one more cell on each side, the border values pushed away from 0.5 by 4x
        let mut grid = vec![0.0f32; gsz * gsz * gsz * 3];
        for i in 0..gsz {
            for j in 0..gsz {
                for k in 0..gsz {
                    let src = |x: usize| x.saturating_sub(1).min(n - 1);
                    let v = lut.values[(src(k) * n + src(j)) * n + src(i)];
                    let edge = |x: usize| x == 0 || x == gsz - 1;
                    let v = if edge(i) || edge(j) || edge(k) {
                        v.map(|x| (x - 0.5) * 4.0 + 0.5)
                    } else {
                        v
                    };
                    grid[((i * gsz + j) * gsz + k) * 3..][..3].copy_from_slice(&v);
                }
            }
        }
        let (levels, base) = range_tree(&grid, gsz);
        // the margin is far wider than invert_cell's tolerances (1e-9 in barycentric terms) and f32 rounding
        let g = gsz;
        let corners = [0, 1, g, g + 1, g * g, g * g + 1, g * g + g, g * g + g + 1];
        let leaf: Vec<Hull> = base
            .iter()
            .map(|ind| {
                let off = (ind[0] * g + ind[1]) * g + ind[2];
                DIRS.map(|d| {
                    let p = corners.map(|c| dot(&d, &grid[(off + c) * 3..]));
                    if !p.iter().all(|x| x.is_finite()) {
                        // (a LUT with NaN or infinities: these say nothing of what `invert_cell` finds)
                        return [f32::NEG_INFINITY, f32::INFINITY];
                    }
                    let (lo, hi) = p.iter().fold((f32::MAX, f32::MIN), |(lo, hi), &x| (lo.min(x), hi.max(x)));
                    let m = 1e-5 * (1.0 + lo.abs().max(hi.abs()));
                    [lo - m, hi + m]
                })
            })
            .collect();
        // each node's hull covers its children's
        let mut hull = vec![leaf];
        for lv in levels[..levels.len() - 1].iter().rev() {
            let below = &hull[0];
            let up = (0..lv.elems)
                .map(|i| {
                    let kids = &below[lv.child0[i]..lv.child0[i] + lv.children[i]];
                    let mut h = kids[0];
                    for k in &kids[1..] {
                        for (a, b) in h.iter_mut().zip(k) {
                            *a = [a[0].min(b[0]), a[1].max(b[1])];
                        }
                    }
                    h
                })
                .collect();
            hull.insert(0, up);
        }
        Inverse {
            gsz,
            grid,
            levels,
            base,
            hull,
            scale: 1.0 / (gsz - 3) as f32,
        }
    }

    /// `InvLut3DRenderer::apply` on one value.
    fn eval(&self, v: [f32; 3]) -> [f32; 3] {
        const MAX_LEVELS: usize = 16;
        let g = self.gsz;
        let max_dim = (g - 3) as f32;
        let offs = [g * g * 3, g * 3, 3];
        let new_verts: [[usize; 3]; 8] = [[1, 0, 0], [1, 1, 1], [1, 1, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1], [1, 0, 1], [1, 0, 0]];
        let new_vert_list = new_verts.map(|nv| nv[0] * g * g + nv[1] * g + nv[2]);
        let rgb = v.map(|x| x.clamp(0.0, 1.0));
        let depth = self.levels.len();
        let mut child = [0usize; MAX_LEVELS];
        let mut num = [1usize; MAX_LEVELS];
        let mut child_ind = [0usize; MAX_LEVELS];
        num[0] = self.levels[0].child0.len();
        let mut result = [0.0f32; 3];
        let mut level: isize = 0;
        while level >= 0 {
            let mut l = level as usize;
            while child[l] < num[l] {
                let node = child_ind[l];
                let lv = &self.levels[l];
                let in_range = (0..3).all(|c| rgb[c] >= lv.min[node * 3 + c] && rgb[c] <= lv.max[node * 3 + c])
                    && DIRS.iter().zip(&self.hull[l][node]).all(|(d, h)| (h[0]..=h[1]).contains(&dot(d, &rgb)));
                child[l] += 1;
                child_ind[l] += 1;
                if in_range {
                    if l == depth - 1 {
                        if let Some(x) = invert_cell(&self.grid, offs, rgb, self.base[node], new_vert_list) {
                            result = x;
                            level = 0;
                            break;
                        }
                    } else {
                        num[l + 1] = lv.children[node];
                        child_ind[l + 1] = lv.child0[node];
                        l += 1;
                        level = l as isize;
                        child[l] = 0;
                    }
                }
            }
            level -= 1;
        }
        // indices include the extrapolation
        result.map(|x| (x - 1.0).max(0.0).min(max_dim) * self.scale)
    }
}

/// C++'s `std::min` and `std::max`: with a NaN on either side, `a`.
fn least(a: f32, b: f32) -> f32 {
    if b < a { b } else { a }
}

fn most(a: f32, b: f32) -> f32 {
    if a < b { b } else { a }
}

/// `RangeTree::initialize`: per cell min / max (leaf level), cells sorted by an interleaved-bits
/// hash, then each level up the min / max of its children.
fn range_tree(grid: &[f32], g: usize) -> (Vec<Level>, Vec<[usize; 3]>) {
    let chans = 3;
    let depth = (usize::BITS - (g - 2).leading_zeros()) as usize;
    let mut levels: Vec<Level> = (0..depth)
        .map(|i| {
            let m = (g - 2) >> (depth - 1 - i);
            Level {
                elems: (m + 1).pow(3),
                ..Default::default()
            }
        })
        .collect();
    let scales: Vec<u64> = (0..depth).map(|l| 1u64 << ((chans + 1) * (depth - 1 - l))).collect();
    let hash = |ind: &[usize; 3]| -> u64 {
        (0..depth)
            .map(|l| {
                let key: u64 = (0..chans).map(|c| (((ind[c] >> (depth - 1 - l)) & 1) as u64) << c).sum();
                key * scales[l]
            })
            .sum()
    };
    let lim = g - 1;
    let mut base: Vec<(u64, [usize; 3])> = Vec::with_capacity(lim * lim * lim);
    for i in 0..lim {
        for j in 0..lim {
            for k in 0..lim {
                let ind = [i, j, k];
                base.push((hash(&ind), ind));
            }
        }
    }
    base.sort_by_key(|b| b.0);
    let mut hashes: Vec<u64> = base.iter().map(|b| b.0).collect();
    let base: Vec<[usize; 3]> = base.into_iter().map(|b| b.1).collect();

    // leaf ranges, widened slightly for error in the forward evaluation
    let corners = [0, 1, g, g + 1, g * g, g * g + 1, g * g + g, g * g + g + 1];
    let leaf = &mut levels[depth - 1];
    leaf.min = vec![0.0; leaf.elems * 3];
    leaf.max = vec![0.0; leaf.elems * 3];
    for (i, ind) in base.iter().enumerate() {
        let off = (ind[0] * g + ind[1]) * g + ind[2];
        for c in 0..3 {
            let mut mn = grid[off * 3 + c];
            let mut mx = mn;
            for &co in &corners[1..] {
                let x = grid[(off + co) * 3 + c];
                (mn, mx) = (least(mn, x), most(mx, x));
            }
            leaf.min[i * 3 + c] = mn - 1e-6;
            leaf.max[i * 3 + c] = mx + 1e-6;
        }
    }

    for level in (0..depth.saturating_sub(1)).rev() {
        let size = levels[level].elems;
        // children: a new parent wherever the hash jumps by more than a level's span
        let gap = scales[level + 1] * (1 << chans);
        let mut child0 = vec![0usize; size];
        let mut cnt = 1;
        for i in 1..hashes.len() {
            if hashes[i] - hashes[i - 1] > gap {
                child0[cnt] = i;
                cnt += 1;
            }
        }
        let mut children = vec![0usize; size];
        for i in 0..size - 1 {
            children[i] = child0[i + 1] - child0[i];
        }
        children[size - 1] = hashes.len() - child0[size - 1];
        for i in 0..size {
            hashes[i] = hashes[child0[i]];
        }
        hashes.truncate(size);

        let (up, down) = levels.split_at_mut(level + 1);
        let (lv, below) = (&mut up[level], &down[0]);
        lv.min = vec![0.0; size * 3];
        lv.max = vec![0.0; size * 3];
        for i in 0..size {
            let idx = child0[i];
            for c in 0..3 {
                let mut mn = below.min[idx * 3 + c];
                let mut mx = below.max[idx * 3 + c];
                for j in 1..children[i].min(1 << chans) {
                    mn = least(mn, below.min[(idx + j) * 3 + c]);
                    mx = most(mx, below.max[(idx + j) * 3 + c]);
                }
                lv.min[i * 3 + c] = mn;
                lv.max[i * 3 + c] = mx;
            }
        }
        lv.child0 = child0;
        lv.children = children;
    }
    (levels, base)
}

/// `invert_hypercube` for 3 channels: walks the cell's six tetrahedra (a simplex path from the
/// base corner), updating an LU factorisation as each new vertex enters, and returns the cell
/// coordinates of `val` (in extrapolated-grid index units) from the first tetrahedron holding it.
/// Based on "Numerical Linear Algebra and Optimization, vol. 1" by Gill, Murray and Wright.
fn invert_cell(gr: &[f32], offs: [usize; 3], val: [f32; 3], guess: [usize; 3], new_vert_list: [usize; 8]) -> Option<[f32; 3]> {
    const N: usize = 3;
    const ZERO_TOL: f64 = 1.0e-9;
    const NEGZERO_TOL: f64 = -1.0e-9;
    const ONE_TOL: f64 = 1.0 + 1.0e-9;
    // ops_list has no restart (negative) entries: back substitution from the third vertex on
    const BACKSUB: [bool; 8] = [false, false, true, true, true, true, true, true];
    const ENTERING: [usize; 8] = [2, 1, 0, 2, 0, 2, 0, 2];
    const PATH: [usize; 24] = [0, 0, 0, 0, 0, 0, 0, 1, 2, 1, 0, 2, 1, 2, 0, 2, 1, 0, 2, 0, 1, 0, 2, 1];
    const PATH_ORDER: [usize; 3] = [1, 0, 2];
    const NM1: usize = N - 1;
    const NM2: usize = N - 2;

    let mut row_perm = [0, 1, 2];
    let mut col_perm = [0, 1, 2];
    // OCIO bounds these at 20; up to 24 can occur, keep room
    let mut sweep_to = [0usize; 32];
    let mut sweep_from = [0usize; 32];
    let mut sweep_f = [0f64; 32];
    let mut numsweeps = 0;
    let mut u = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0f64]];
    let mut x = [0f64; N];
    let mut x2 = [0f64; N];
    let mut new_vert = [0f64; N];
    let mut infeas = false;

    let base_ind: usize = (0..N).map(|i| guess[i] * offs[i]).sum();
    let base_vert: [f64; N] = [0, 1, 2].map(|i| gr[base_ind + i] as f64);
    let mut y: [f64; N] = [0, 1, 2].map(|i| val[i] as f64 - base_vert[i]);
    let mut x_out = [0f32; N];

    for i in 0..8 {
        let entering = ENTERING[i];
        for j in 0..N {
            new_vert[j] = gr[base_ind + N * new_vert_list[i] + j] as f64 - base_vert[j];
        }
        for j in 0..numsweeps {
            new_vert[sweep_to[j]] -= sweep_f[j] * new_vert[sweep_from[j]];
        }
        let mut leaving_nz = 0;
        for j in 0..N {
            u[j][entering] = new_vert[j];
            if col_perm[j] == entering {
                leaving_nz = j + 1;
            }
        }
        if leaving_nz <= NM2 {
            let tmp = col_perm[leaving_nz - 1];
            for j in leaving_nz - 1..NM2 {
                col_perm[j] = col_perm[j + 1];
            }
            col_perm[NM2] = tmp;
        }
        for j in leaving_nz - 1..NM1 {
            let jp1 = j + 1;
            let mut piv = j;
            let mut col_piv = j;
            let mut abs_d = u[row_perm[j]][col_perm[j]].abs();
            for k in jp1..N {
                let abs_n = u[row_perm[k]][col_perm[j]].abs();
                if abs_n > abs_d {
                    abs_d = abs_n;
                    piv = k;
                }
            }
            if abs_d < ZERO_TOL {
                // rank revealing: look for a pivot in the later columns too
                for h in jp1..N {
                    for k in j..N {
                        let abs_n = u[row_perm[k]][col_perm[h]].abs();
                        if abs_n > abs_d {
                            abs_d = abs_n;
                            piv = k;
                            col_piv = h;
                        }
                    }
                    if abs_d > ZERO_TOL {
                        col_perm.swap(j, col_piv);
                    }
                }
            }
            if piv != j {
                row_perm.swap(j, piv);
            }
            let denom = u[row_perm[j]][col_perm[j]];
            for h in jp1..N {
                let num = u[row_perm[h]][col_perm[j]];
                if num.abs() >= ZERO_TOL {
                    let f = num / denom;
                    u[row_perm[h]][col_perm[j]] = 0.0;
                    for k in jp1..N {
                        u[row_perm[h]][col_perm[k]] -= f * u[row_perm[j]][col_perm[k]];
                    }
                    y[row_perm[h]] -= f * y[row_perm[j]];
                    sweep_to[numsweeps] = row_perm[h];
                    sweep_from[numsweeps] = row_perm[j];
                    sweep_f[numsweeps] = f;
                    numsweeps += 1;
                }
            }
        }

        if BACKSUB[i] {
            let mut running = 0.0f64;
            for js in (0..N).rev() {
                let denom = u[row_perm[js]][col_perm[js]];
                if denom.abs() < ZERO_TOL {
                    if y[row_perm[js]].abs() > ZERO_TOL {
                        infeas = true;
                        break;
                    }
                    x[js] = 0.0;
                    infeas = false;
                } else {
                    let mut sm = 0.0;
                    for k in js + 1..N {
                        sm += u[row_perm[js]][col_perm[k]] * x[k];
                    }
                    let xt = (y[row_perm[js]] - sm) / denom;
                    infeas = xt < NEGZERO_TOL;
                    if infeas {
                        break;
                    }
                    running += xt;
                    infeas = running > ONE_TOL;
                    if infeas {
                        break;
                    }
                    x[js] = xt;
                }
            }
            if !infeas {
                for j in 0..N {
                    x2[col_perm[j]] = x[j];
                }
                let mut t = i * N + N - 1;
                x_out[PATH[t]] = x2[PATH_ORDER[0]] as f32;
                for &po in &PATH_ORDER[1..] {
                    t -= 1;
                    x_out[PATH[t]] = (x2[po] + x_out[PATH[t + 1]] as f64) as f32;
                }
                break;
            }
        }
    }
    if infeas {
        return None;
    }
    Some([0, 1, 2].map(|j| x_out[j] + guess[j] as f32))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::BitDepth;

    /// A smooth, invertible LUT: a matrix, a gamma and a small hue twist.
    fn twist(n: usize) -> Lut3d {
        let mut values = Vec::with_capacity(n * n * n);
        for b in 0..n {
            for g in 0..n {
                for r in 0..n {
                    let v = [r, g, b].map(|x| x as f32 / (n - 1) as f32);
                    values.push(fwd(v));
                }
            }
        }
        Lut3d {
            n,
            values,
            interp: Interp::Linear,
            inverse: true,
            file_depth: BitDepth::Unknown,
        }
    }

    fn fwd(v: [f32; 3]) -> [f32; 3] {
        let m = [[0.8, 0.15, 0.05], [0.1, 0.85, 0.05], [0.05, 0.1, 0.85]];
        let l = [0, 1, 2].map(|i| (m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2]).powf(1.0 / 1.8));
        [l[0] + 0.05 * (l[1] - l[2]), l[1] + 0.05 * (l[2] - l[0]), l[2]]
    }

    #[test]
    fn identity_inverts_to_identity() {
        let n = 17;
        let mut lut = twist(n);
        for b in 0..n {
            for g in 0..n {
                for r in 0..n {
                    lut.values[(b * n + g) * n + r] = [r, g, b].map(|x| x as f32 / (n - 1) as f32);
                }
            }
        }
        let inv = fast_inverse(&lut);
        assert_eq!(inv.n, 48);
        for (i, v) in inv.values.iter().enumerate() {
            let want = [i % 48, i / 48 % 48, i / 2304].map(|x| x as f32 / 47.0);
            for c in 0..3 {
                assert!((v[c] - want[c]).abs() < 1e-5, "{i}: {v:?} {want:?}");
            }
        }
    }

    #[test]
    fn inverse_of_twist() {
        for n in [17, 33, 65] {
            let lut = twist(n);
            let inv = Inverse::new(&lut);
            for x in [[0.2f32, 0.4, 0.6], [0.5, 0.5, 0.5], [0.9, 0.1, 0.3], [0.05, 0.7, 0.95]] {
                let y = inv.eval(fwd(x));
                for c in 0..3 {
                    assert!((y[c] - x[c]).abs() < 2e-3, "{n} {x:?} -> {y:?}");
                }
            }
            let fast = fast_inverse(&lut);
            assert_eq!(fast.n, n.max(48));
            assert!(!fast.inverse);
        }
    }
}
