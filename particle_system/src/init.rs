//! Creating the particles on the GPU (§ 5): the init shader, its push block, and the
//! statistical check used by `--init-test` (run on a test buffer, never on particles).

use engine::{ComputeId, ComputeShader, DispatchSize, Gfx, RunError, StorageId, StorageMemory};

/// `shaders/init.comp`, compiled by `build.rs`.
const INIT_SHADER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/init.comp.spv"));

/// The two starting shapes the subject asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shape {
    Sphere,
    Cube,
}

impl Shape {
    /// The other one (the shape key toggles).
    pub fn other(self) -> Self {
        match self {
            Shape::Sphere => Shape::Cube,
            Shape::Cube => Shape::Sphere,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Shape::Sphere => "sphere",
            Shape::Cube => "cube",
        }
    }

    /// The number `init.comp` expects in `push.shape`.
    fn code(self) -> u32 {
        match self {
            Shape::Sphere => 0,
            Shape::Cube => 1,
        }
    }
}

/// Sphere radius / half the cube's side, in world units. § 6's camera frames it.
pub const SCALE: f32 = 1.0;

/// The init shader's push block: `count`, `shape`, `seed`, `scale` — 16 bytes, in the
/// order the GLSL block declares them.
fn push_bytes(count: u32, shape: Shape, seed: u32, scale: f32) -> [u8; 16] {
    let mut bytes = [0; 16];
    bytes[0..4].copy_from_slice(&count.to_ne_bytes());
    bytes[4..8].copy_from_slice(&shape.code().to_ne_bytes());
    bytes[8..12].copy_from_slice(&seed.to_ne_bytes());
    bytes[12..16].copy_from_slice(&scale.to_ne_bytes());
    bytes
}

/// Builds the init pipeline (1 storage buffer, 16-byte push block).
pub fn create_init(gfx: &mut Gfx<'_>, local_size: u32) -> Result<ComputeId, RunError> {
    gfx.create_compute(&ComputeShader {
        spirv: INIT_SHADER,
        local_size,
        buffers: 1,
        push_bytes: 16,
    })
}

/// Runs the init shader once on whatever buffer `init` is bound to, and waits.
/// Fine on a key press (one stalled frame); never every frame (§ 7).
pub fn run_init(
    gfx: &mut Gfx<'_>,
    init: ComputeId,
    count: u32,
    local_size: u32,
    shape: Shape,
    seed: u32,
) -> Result<(), RunError> {
    let workgroups = DispatchSize::for_items(count, local_size).workgroups;
    gfx.dispatch_once(init, &push_bytes(count, shape, seed, SCALE), workgroups)
}

/// The next seed: one step of the same multiply-add the PCG hash starts with, so
/// every re-initialisation gives a new cloud.
pub fn next_seed(seed: u32) -> u32 {
    seed.wrapping_mul(747_796_405).wrapping_add(2_891_336_453)
}

/// What `--init-test` measures on one shape (§ 5, step 6).
#[derive(Debug, Clone, PartialEq)]
pub struct CloudCheck {
    pub points: usize,
    /// Points outside the shape (should be 0).
    pub outside: usize,
    /// Average position (should be near the origin).
    pub mean: [f32; 3],
    /// Share of points in the inner half (should be ≈ 1/8 for both shapes).
    pub inner_share: f32,
    /// Points whose velocity, life or age isn't 0 (should be 0: every field written).
    pub unwritten: usize,
}

impl CloudCheck {
    /// Inside, centred within 2 % of the scale, inner share 1/8 ± 0.01, all fields written.
    pub fn ok(&self) -> bool {
        self.outside == 0
            && self.mean.iter().all(|m| m.abs() < 0.02 * SCALE)
            && (self.inner_share - 0.125).abs() < 0.01
            && self.unwritten == 0
    }
}

/// Checks a cloud read back from a test buffer: 8 floats per particle in § 4's order
/// (position x y z, life, velocity x y z, age).
pub fn check_cloud(floats: &[f32], shape: Shape, scale: f32) -> CloudCheck {
    let tolerance = scale * 1e-5; // float rounding at the very edge
    let (mut outside, mut inner, mut unwritten) = (0, 0, 0);
    let mut sum = [0.0f64; 3];
    let particles = floats.as_chunks::<8>().0;
    for p in particles {
        let position = [p[0], p[1], p[2]];
        let (inside, in_inner_half) = match shape {
            Shape::Sphere => {
                let length = position.iter().map(|v| v * v).sum::<f32>().sqrt();
                (length <= scale + tolerance, length < scale / 2.0)
            }
            Shape::Cube => (
                position.iter().all(|v| v.abs() <= scale + tolerance),
                position.iter().all(|v| v.abs() < scale / 2.0),
            ),
        };
        outside += usize::from(!inside);
        inner += usize::from(in_inner_half);
        unwritten +=
            usize::from(p[3] != 0.0 || p[4] != 0.0 || p[5] != 0.0 || p[6] != 0.0 || p[7] != 0.0);
        for (s, v) in sum.iter_mut().zip(position) {
            *s += f64::from(v);
        }
    }
    let n = particles.len().max(1) as f64;
    CloudCheck {
        points: particles.len(),
        outside,
        mean: sum.map(|s| (s / n) as f32),
        inner_share: (inner as f64 / n) as f32,
        unwritten,
    }
}

/// `--init-test`: runs `init.comp` on a `Readable` test buffer of `count` points for
/// one shape and checks the cloud. The particle buffer is never involved.
pub fn run_init_test(
    gfx: &mut Gfx<'_>,
    init: ComputeId,
    test_buffer: StorageId,
    count: u32,
    local_size: u32,
    shape: Shape,
) -> Result<CloudCheck, RunError> {
    gfx.bind_storage(init, &[test_buffer])?;
    run_init(gfx, init, count, local_size, shape, 0x1234_5678)?;
    let bytes = gfx.read_storage(test_buffer)?;
    let floats: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_ne_bytes(*b))
        .collect();
    Ok(check_cloud(&floats, shape, SCALE))
}

/// The test buffer for `--init-test`: `count` particles' worth of readable memory.
pub fn create_test_buffer(gfx: &mut Gfx<'_>, count: u32) -> Result<StorageId, RunError> {
    gfx.create_storage(
        u64::from(count) * crate::particle::PARTICLE_BYTES,
        StorageMemory::Readable,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds the 8-float rows `check_cloud` reads, from positions only.
    fn rows(points: &[[f32; 3]]) -> Vec<f32> {
        points
            .iter()
            .flat_map(|p| [p[0], p[1], p[2], 0.0, 0.0, 0.0, 0.0, 0.0])
            .collect()
    }

    /// An even grid filling the cube −1…1 (the shape a perfect cube cloud has).
    fn cube_grid(n: usize) -> Vec<[f32; 3]> {
        let step = |i: usize| (i as f32 + 0.5) / n as f32 * 2.0 - 1.0;
        let mut points = Vec::new();
        for x in 0..n {
            for y in 0..n {
                for z in 0..n {
                    points.push([step(x), step(y), step(z)]);
                }
            }
        }
        points
    }

    #[test]
    fn push_block_layout() {
        let bytes = push_bytes(7, Shape::Cube, 9, 2.5);
        assert_eq!(u32::from_ne_bytes(bytes[0..4].try_into().unwrap()), 7);
        assert_eq!(u32::from_ne_bytes(bytes[4..8].try_into().unwrap()), 1);
        assert_eq!(u32::from_ne_bytes(bytes[8..12].try_into().unwrap()), 9);
        assert_eq!(f32::from_ne_bytes(bytes[12..16].try_into().unwrap()), 2.5);
    }

    #[test]
    fn an_even_cube_passes() {
        let check = check_cloud(&rows(&cube_grid(40)), Shape::Cube, 1.0);
        assert!(check.ok(), "{check:?}");
    }

    #[test]
    fn an_even_ball_passes() {
        // Grid points that fall inside the ball: an even spread inside it.
        let ball: Vec<_> = cube_grid(60)
            .into_iter()
            .filter(|p| p.iter().map(|v| v * v).sum::<f32>() <= 1.0)
            .collect();
        let check = check_cloud(&rows(&ball), Shape::Sphere, 1.0);
        assert!(check.ok(), "{check:?}");
    }

    #[test]
    fn q_5_2_no_cube_root_is_caught() {
        // r = u: radii spread evenly from 0 to 1 → about half inside r < 0.5.
        let clumped: Vec<_> = (0..10_000)
            .map(|i| {
                let r = (i as f32 + 0.5) / 10_000.0;
                let angle = i as f32 * 2.399_963; // spread directions around
                let z = ((i * 7919) % 10_000) as f32 / 5_000.0 - 1.0;
                let ring = (1.0 - z * z).sqrt();
                [ring * angle.cos() * r, z * r, ring * angle.sin() * r]
            })
            .collect();
        let check = check_cloud(&rows(&clumped), Shape::Sphere, 1.0);
        assert!((check.inner_share - 0.5).abs() < 0.02, "{check:?}");
        assert!(!check.ok());
    }

    #[test]
    fn q_5_3_one_point_is_caught() {
        let check = check_cloud(&rows(&vec![[0.3, -0.2, 0.1]; 1000]), Shape::Cube, 1.0);
        assert!(!check.ok());
    }

    #[test]
    fn outside_points_and_unwritten_fields_are_caught() {
        let mut data = rows(&cube_grid(20));
        data[0] = 1.5; // one point outside
        data[8 + 4] = f32::NAN; // velocity of the second point not written
        let check = check_cloud(&data, Shape::Cube, 1.0);
        assert_eq!(check.outside, 1);
        assert_eq!(check.unwritten, 1);
        assert!(!check.ok());
    }

    #[test]
    fn shapes_toggle() {
        assert_eq!(Shape::Sphere.other(), Shape::Cube);
        assert_eq!(Shape::Cube.other().other(), Shape::Cube);
    }

    #[test]
    fn seeds_change() {
        assert_ne!(next_seed(1), 1);
        assert_ne!(next_seed(next_seed(1)), next_seed(1));
    }
}
