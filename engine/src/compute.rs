//! The compute side of the engine (particle_system § 2 onwards): how big a dispatch
//! has to be (§ 2), compute pipelines and storage buffers (§ 3).

use ash::{Device, vk};

use crate::app::Gfx;
use crate::gpu::GpuError;
use crate::platform::RunError;
use crate::spirv;

/// § 3: the self-test shader (`shaders/fill_test.comp`): writes `id × 2` into
/// value `id` of storage buffer 0, for `count` values (4-byte push constant).
pub const FILL_TEST_SHADER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/fill_test.comp.spv"));

/// How a 1D job of `count` items splits into workgroups of `local_size`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DispatchSize {
    /// Workgroups to launch: `count ÷ local_size`, rounded **up** (whole groups only).
    pub workgroups: u32,
    /// Invocations that will run: `workgroups × local_size` (≥ `count`).
    pub invocations: u64,
    /// Invocations with no item to work on (`invocations − count`): the shader's
    /// bounds guard sends these home.
    pub idle: u32,
}

impl DispatchSize {
    /// Sizes a 1D dispatch. `local_size` must not be 0.
    pub fn for_items(count: u32, local_size: u32) -> Self {
        assert!(local_size > 0, "a workgroup needs at least one invocation");
        // ceil(count / local_size) with integers only. `div_ceil` is the section's
        // (count + local_size − 1) / local_size, done without overflowing; u64 so the
        // total (workgroups × local_size) fits even for a count near u32::MAX.
        let workgroups = u64::from(count).div_ceil(u64::from(local_size));
        let invocations = workgroups * u64::from(local_size);
        DispatchSize {
            workgroups: workgroups as u32,
            invocations,
            idle: (invocations - u64::from(count)) as u32,
        }
    }
}

/// What an app hands the engine to build a compute pipeline (§ 3).
#[derive(Debug, Clone, Copy)]
pub struct ComputeShader<'a> {
    /// Compiled SPIR-V bytes (e.g. `include_bytes!` of a `.spv`).
    pub spirv: &'a [u8],
    /// Invocations per workgroup. The shader must declare
    /// `layout(local_size_x_id = 0) in;` — this value fills that constant, so Rust
    /// and the shader can't disagree (Q-3.3).
    pub local_size: u32,
    /// How many storage buffers the shader uses: set 0, bindings `0..buffers`.
    pub buffers: u32,
    /// Size of the shader's push-constant block in bytes (0 = none; a multiple of 4).
    pub push_bytes: u32,
}

/// Where a storage buffer lives (§ 3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StorageMemory {
    /// Video memory only (`DEVICE_LOCAL`): fastest for the GPU, the CPU can't see it.
    /// Particles always live here.
    Gpu,
    /// Memory the CPU can map and read (`HOST_VISIBLE | HOST_COHERENT`). For tests
    /// and debugging readback only — never for particles.
    Readable,
}

impl StorageMemory {
    pub(crate) fn flags(self) -> vk::MemoryPropertyFlags {
        match self {
            StorageMemory::Gpu => vk::MemoryPropertyFlags::DEVICE_LOCAL,
            StorageMemory::Readable => {
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
            }
        }
    }
}

/// A compute pipeline with its own descriptor set layout, pipeline layout and one
/// descriptor set (set 0: `buffers` storage buffers).
pub(crate) struct ComputePipeline {
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    handle: vk::Pipeline,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    buffers: u32,
    pub(crate) push_bytes: u32,
    /// § 7: the storage buffers set 0 points at — the ones a dispatch may write,
    /// so the frame's handover barrier knows which buffers to name.
    pub(crate) bound: Vec<vk::Buffer>,
}

impl ComputePipeline {
    /// Builds the three objects of § 3 (set layout → pipeline layout → pipeline),
    /// plus a pool and the one descriptor set. The set's buffers are filled in
    /// later with `bind_buffers`.
    pub(crate) fn new(device: &Device, shader: &ComputeShader<'_>) -> Result<Self, GpuError> {
        let words = spirv::words_from_bytes(shader.spirv)?;

        // 1. Descriptor set layout: bindings 0..buffers, one storage buffer each,
        //    visible to the compute stage.
        let bindings: Vec<_> = (0..shader.buffers)
            .map(|binding| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let set_layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);

        // 2. Pipeline layout: that set + the push-constant block, for COMPUTE (Q-3.5).
        let push_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(shader.push_bytes);
        let push_ranges: &[vk::PushConstantRange] = if shader.push_bytes > 0 {
            std::slice::from_ref(&push_range)
        } else {
            &[]
        };

        // 3. The pipeline: one stage, with the local size as specialisation constant 0.
        let spec_entry = vk::SpecializationMapEntry {
            constant_id: 0,
            offset: 0,
            size: 4,
        };
        let spec_data = shader.local_size.to_ne_bytes(); // ne = the CPU's own byte order
        let spec = vk::SpecializationInfo::default()
            .map_entries(std::slice::from_ref(&spec_entry))
            .data(&spec_data);

        // The pool holds exactly the one set this pipeline needs. A pool can't be
        // created with a zero count, so a shader with no buffers still asks for 1.
        let pool_size = vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(shader.buffers.max(1));
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(std::slice::from_ref(&pool_size));

        // SAFETY: plain creation on a live device. Every pointer in the create infos
        // points at locals alive for the call. On failure, `undo` destroys what
        // already exists, newest first.
        unsafe {
            let set_layout = device.create_descriptor_set_layout(&set_layout_info, None)?;
            let set_layouts = [set_layout];
            let layout_info = vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&set_layouts)
                .push_constant_ranges(push_ranges);
            let layout = match device.create_pipeline_layout(&layout_info, None) {
                Ok(l) => l,
                Err(e) => {
                    device.destroy_descriptor_set_layout(set_layout, None);
                    return Err(e.into());
                }
            };
            let undo_layouts = || {
                device.destroy_pipeline_layout(layout, None);
                device.destroy_descriptor_set_layout(set_layout, None);
            };

            let module_info = vk::ShaderModuleCreateInfo::default().code(&words);
            let module = match device.create_shader_module(&module_info, None) {
                Ok(m) => m,
                Err(e) => {
                    undo_layouts();
                    return Err(e.into());
                }
            };
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main")
                .specialization_info(&spec);
            let pipeline_info = vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(layout);
            let created = device.create_compute_pipelines(
                vk::PipelineCache::null(),
                std::slice::from_ref(&pipeline_info),
                None,
            );
            // The pipeline keeps its own compiled copy: the module can go now (scop Q-6).
            device.destroy_shader_module(module, None);
            let handle = match created {
                Ok(pipelines) => pipelines[0],
                Err((_, e)) => {
                    undo_layouts();
                    return Err(e.into());
                }
            };

            let pool = match device.create_descriptor_pool(&pool_info, None) {
                Ok(p) => p,
                Err(e) => {
                    device.destroy_pipeline(handle, None);
                    undo_layouts();
                    return Err(e.into());
                }
            };
            let alloc = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&set_layouts);
            let set = match device.allocate_descriptor_sets(&alloc) {
                Ok(sets) => sets[0],
                Err(e) => {
                    device.destroy_descriptor_pool(pool, None);
                    device.destroy_pipeline(handle, None);
                    undo_layouts();
                    return Err(e.into());
                }
            };

            Ok(ComputePipeline {
                set_layout,
                layout,
                handle,
                pool,
                set,
                buffers: shader.buffers,
                push_bytes: shader.push_bytes,
                bound: Vec::new(),
            })
        }
    }

    /// Points bindings `0..buffers` of the set at `buffers`, in order (scop § 10's
    /// descriptor write — done once, not per dispatch).
    ///
    /// # Safety
    /// No submitted work may be using this pipeline's set (call at setup, or after
    /// waiting for the GPU).
    pub(crate) unsafe fn bind_buffers(
        &mut self,
        device: &Device,
        buffers: &[vk::Buffer],
    ) -> Result<(), GpuError> {
        if buffers.len() != self.buffers as usize {
            return Err(GpuError::Unsupported(
                "compute pipeline bound with the wrong number of storage buffers",
            ));
        }
        let infos: Vec<_> = buffers
            .iter()
            .map(|&buffer| {
                vk::DescriptorBufferInfo::default()
                    .buffer(buffer)
                    .offset(0)
                    .range(vk::WHOLE_SIZE)
            })
            .collect();
        let writes: Vec<_> = infos
            .iter()
            .enumerate()
            .map(|(binding, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(self.set)
                    .dst_binding(binding as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(info))
            })
            .collect();
        // SAFETY: the caller guarantees the set isn't in use; buffers are alive.
        unsafe { device.update_descriptor_sets(&writes, &[]) };
        self.bound = buffers.to_vec();
        Ok(())
    }

    /// Records bind → push → dispatch (§ 3, "Recording and running"). Must be
    /// recorded **outside** `cmd_begin_rendering` / `cmd_end_rendering` (Q-3.2).
    ///
    /// # Safety
    /// `cmd` is recording; the set's buffers are alive until the work finishes.
    pub(crate) unsafe fn record(
        &self,
        device: &Device,
        cmd: vk::CommandBuffer,
        push: &[u8],
        workgroups: u32,
    ) {
        debug_assert_eq!(push.len(), self.push_bytes as usize, "push block size");
        // SAFETY: forwarded from the caller.
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.handle);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &[self.set],
                &[],
            );
            if !push.is_empty() {
                device.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
            }
            device.cmd_dispatch(cmd, workgroups, 1, 1);
        }
    }

    /// # Safety
    /// Call exactly once, when the GPU has finished all work using this pipeline.
    pub(crate) unsafe fn destroy(&self, device: &Device) {
        // SAFETY: forwarded from the caller; the set is freed with its pool.
        unsafe {
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_pipeline(self.handle, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

/// Result of `run_compute_test` (§ 3 checkpoint).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComputeTest {
    pub count: u32,
    pub dispatch: DispatchSize,
    /// The first value that isn't `index × 2`: `(index, value found)`. `None` = all right.
    pub first_wrong: Option<(u32, u32)>,
}

/// § 3's self-test: a `Readable` test buffer of `count` values, `FILL_TEST_SHADER`
/// run once on it at `local_size`, then every value checked against `index × 2`.
/// The test buffer is not particle data — it exists to be read back.
pub fn run_compute_test(
    gfx: &mut Gfx<'_>,
    count: u32,
    local_size: u32,
) -> Result<ComputeTest, RunError> {
    let dispatch = DispatchSize::for_items(count, local_size);
    let compute = gfx.create_compute(&ComputeShader {
        spirv: FILL_TEST_SHADER,
        local_size,
        buffers: 1,
        push_bytes: 4,
    })?;
    let buffer = gfx.create_storage(u64::from(count) * 4, StorageMemory::Readable)?;
    gfx.bind_storage(compute, &[buffer])?;
    gfx.dispatch_once(compute, &count.to_ne_bytes(), dispatch.workgroups)?;

    let bytes = gfx.read_storage(buffer)?;
    let first_wrong = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_ne_bytes(*b))
        .enumerate()
        .find(|&(i, value)| value != (i as u32).wrapping_mul(2))
        .map(|(i, value)| (i as u32, value));
    Ok(ComputeTest {
        count,
        dispatch,
        first_wrong,
    })
}

/// The barrier at the end of a one-off dispatch (§ 3, step 5): compute-shader writes
/// → visible to host reads (tests), and since § 6 also to shader reads (the vertex
/// shader drawing the particles, later compute passes). Why "finished" (the fence)
/// isn't enough on its own: § 7.
pub(crate) fn compute_once_barrier() -> vk::MemoryBarrier<'static> {
    vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
        .dst_access_mask(vk::AccessFlags::HOST_READ | vk::AccessFlags::SHADER_READ)
}

/// The stages that wait on `compute_once_barrier`.
pub(crate) const COMPUTE_ONCE_READERS: vk::PipelineStageFlags = vk::PipelineStageFlags::from_raw(
    vk::PipelineStageFlags::HOST.as_raw()
        | vk::PipelineStageFlags::VERTEX_SHADER.as_raw()
        | vk::PipelineStageFlags::COMPUTE_SHADER.as_raw(),
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounds_up_to_whole_workgroups() {
        let d = DispatchSize::for_items(1_000_000, 256);
        assert_eq!(
            (d.workgroups, d.invocations, d.idle),
            (3907, 1_000_192, 192)
        );
        let d = DispatchSize::for_items(10, 4);
        assert_eq!((d.workgroups, d.invocations, d.idle), (3, 12, 2));
    }

    #[test]
    fn exact_multiples_have_no_idle_invocations() {
        let d = DispatchSize::for_items(2_000_000, 64);
        assert_eq!((d.workgroups, d.idle), (31_250, 0));
        assert_eq!(DispatchSize::for_items(1_048_576, 256).idle, 0);
    }

    #[test]
    fn zero_items_need_no_workgroups() {
        assert_eq!(DispatchSize::for_items(0, 256).workgroups, 0);
    }

    #[test]
    fn huge_counts_do_not_overflow() {
        let d = DispatchSize::for_items(u32::MAX, 256);
        assert_eq!(d.workgroups, 16_777_216);
        assert_eq!(d.idle, 1);
    }
}
