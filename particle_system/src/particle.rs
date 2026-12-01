//! The particle's memory layout (§ 4).
//!
//! Particles never exist on the CPU: no `ParticleLayout` is ever created. The
//! struct is here only so Rust can state the size the GPU buffer needs, and so the
//! tests can prove Rust and the shader (`shaders/particle.glsl`) agree on every byte.

/// Mirror of `struct Particle` in `shaders/particle.glsl` (std430).
///
/// `[f32; 3]` aligns to 4 in Rust but a `vec3` aligns to 16 in std430: the two only
/// agree because a 4-byte field fills the gap after each `vec3`. Remove one and the
/// offset tests fail — which is the point of them.
#[repr(C)] // fields in this order, laid out like C: no reordering
#[allow(dead_code)] // never built: only its size and offsets are used
pub struct ParticleLayout {
    position: [f32; 3], // offset 0
    life: f32,          // offset 12
    velocity: [f32; 3], // offset 16
    age: f32,           // offset 28
}

/// Bytes per particle in the GPU buffer (the std430 stride).
pub const PARTICLE_BYTES: u64 = size_of::<ParticleLayout>() as u64;

/// Why a particle count can't fit on this GPU.
#[derive(Debug, PartialEq)]
pub struct TooBig {
    pub bytes: u64,
    pub limit: u64,
    /// `"maxStorageBufferRange"` or `"maxMemoryAllocationSize"`.
    pub which: &'static str,
}

impl TooBig {
    /// The most particles that would fit.
    pub fn max_count(&self) -> u64 {
        self.limit / PARTICLE_BYTES
    }
}

/// Bytes for `count` particles, or why they don't fit. Checked against the smaller
/// of the two limits that matter (§ 4, step 4).
pub fn buffer_bytes(count: u32, range_limit: u64, allocation_limit: u64) -> Result<u64, TooBig> {
    let bytes = u64::from(count) * PARTICLE_BYTES;
    let (limit, which) = if range_limit <= allocation_limit {
        (range_limit, "maxStorageBufferRange")
    } else {
        (allocation_limit, "maxMemoryAllocationSize")
    };
    if bytes > limit {
        return Err(TooBig {
            bytes,
            limit,
            which,
        });
    }
    Ok(bytes)
}

/// `bytes` in MiB with one decimal, e.g. `"32.0"`.
pub fn mib(bytes: u64) -> String {
    format!("{:.1}", bytes as f64 / (1024.0 * 1024.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::offset_of;

    #[test]
    fn layout_matches_the_shader() {
        assert_eq!(size_of::<ParticleLayout>(), 32);
        assert_eq!(offset_of!(ParticleLayout, position), 0);
        assert_eq!(offset_of!(ParticleLayout, life), 12);
        assert_eq!(offset_of!(ParticleLayout, velocity), 16);
        assert_eq!(offset_of!(ParticleLayout, age), 28);
    }

    #[test]
    fn glsl_copy_says_the_same() {
        let glsl = include_str!("../shaders/particle.glsl");
        for line in [
            "vec3  position; // offset  0",
            "float life;     // offset 12",
            "vec3  velocity; // offset 16",
            "float age;      // offset 28",
        ] {
            assert!(glsl.contains(line), "particle.glsl changed: {line:?}");
        }
    }

    const MIB_128: u64 = 128 * 1024 * 1024;
    const GIB_1: u64 = 1024 * 1024 * 1024;

    #[test]
    fn sizes() {
        assert_eq!(buffer_bytes(1_000_000, MIB_128, GIB_1), Ok(32_000_000));
        assert_eq!(buffer_bytes(3_000_000, MIB_128, GIB_1), Ok(96_000_000));
    }

    #[test]
    fn q_4_4_five_million_on_the_guaranteed_minimum() {
        let err = buffer_bytes(5_000_000, MIB_128, GIB_1).unwrap_err();
        assert_eq!(err.bytes, 160_000_000);
        assert_eq!(err.which, "maxStorageBufferRange");
        assert_eq!(err.max_count(), 4_194_304);
    }

    #[test]
    fn the_smaller_limit_wins() {
        let err = buffer_bytes(40_000_000, 4 * GIB_1, GIB_1).unwrap_err();
        assert_eq!(err.which, "maxMemoryAllocationSize");
    }

    #[test]
    fn mib_formatting() {
        assert_eq!(mib(32_000_000), "30.5");
        assert_eq!(mib(MIB_128), "128.0");
    }
}
