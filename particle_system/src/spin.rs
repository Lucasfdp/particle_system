//! § 7: the per-frame compute pass that turns the cloud — the simplest visible
//! compute → draw handover. Replaced by gravity in § 9.

use engine::{ComputeId, ComputeShader, DispatchSize, Frame, Gfx, RunError, StorageId};

/// `shaders/spin.comp`, compiled by `build.rs`.
const SPIN_SHADER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spin.comp.spv"));

/// How fast the cloud turns, in radians per second (one turn in about 12 s).
pub const SPIN_SPEED: f32 = 0.5;

/// The spin pass, bound to the particle buffer.
pub struct Spin {
    compute: ComputeId,
    workgroups: u32,
    count: u32,
}

impl Spin {
    pub fn new(
        gfx: &mut Gfx<'_>,
        particles: StorageId,
        count: u32,
        local_size: u32,
    ) -> Result<Self, RunError> {
        let compute = gfx.create_compute(&ComputeShader {
            spirv: SPIN_SHADER,
            local_size,
            buffers: 1,
            push_bytes: 8,
        })?;
        gfx.bind_storage(compute, &[particles])?;
        Ok(Spin {
            compute,
            workgroups: DispatchSize::for_items(count, local_size).workgroups,
            count,
        })
    }

    /// Queues this frame's turn of `angle` radians. The engine runs it before the
    /// draw and puts barrier B between them (§ 7).
    pub fn dispatch(&self, frame: &mut Frame, angle: f32) {
        frame.dispatch(
            self.compute,
            &push_bytes(self.count, angle),
            self.workgroups,
        );
    }
}

/// `count` then `angle`, in the GLSL block's order: 8 bytes.
fn push_bytes(count: u32, angle: f32) -> [u8; 8] {
    let mut bytes = [0; 8];
    bytes[0..4].copy_from_slice(&count.to_ne_bytes());
    bytes[4..8].copy_from_slice(&angle.to_ne_bytes());
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_block_layout() {
        let bytes = push_bytes(3, 0.25);
        assert_eq!(u32::from_ne_bytes(bytes[0..4].try_into().unwrap()), 3);
        assert_eq!(f32::from_ne_bytes(bytes[4..8].try_into().unwrap()), 0.25);
    }
}
