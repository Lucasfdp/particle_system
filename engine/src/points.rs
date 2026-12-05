//! Points drawn straight from storage buffers (particle_system § 6): no vertex
//! buffer, topology `POINT_LIST`, and the vertex shader pulls particle
//! `gl_VertexIndex` out of set 2.

use ash::{Device, vk};

use crate::gpu::GpuError;
use crate::pipeline::{DrawStyle, Pipeline, Shaders, VertexSource};
use crate::shader_inputs::ShaderInputs;

/// A points pipeline with its own set 2 (storage buffers for the vertex stage).
pub(crate) struct PointsPipeline {
    storage_layout: vk::DescriptorSetLayout,
    pub(crate) layout: vk::PipelineLayout,
    pool: vk::DescriptorPool,
    pub(crate) set: vk::DescriptorSet,
    pub(crate) pipeline: Pipeline,
}

impl PointsPipeline {
    /// Set 2 = `buffers.len()` storage buffers (bindings 0, 1, …) read by the
    /// vertex shader, pointed at `buffers` straight away.
    pub(crate) fn new(
        device: &Device,
        inputs: &ShaderInputs,
        formats: (vk::Format, vk::Format),
        shaders: Shaders<'_>,
        buffers: &[vk::Buffer],
    ) -> Result<Self, GpuError> {
        let bindings: Vec<_> = (0..buffers.len() as u32)
            .map(|binding| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::VERTEX) // drawing reads, never writes
            })
            .collect();
        let pool_size = vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count((buffers.len() as u32).max(1));

        // SAFETY: plain creation on a live device; on failure everything already
        // made is destroyed, newest first.
        unsafe {
            let storage_layout = device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?;
            let layout = match inputs.layout_with_set_2(device, storage_layout) {
                Ok(l) => l,
                Err(e) => {
                    device.destroy_descriptor_set_layout(storage_layout, None);
                    return Err(e);
                }
            };
            let undo = |pool: Option<vk::DescriptorPool>| {
                if let Some(pool) = pool {
                    device.destroy_descriptor_pool(pool, None);
                }
                device.destroy_pipeline_layout(layout, None);
                device.destroy_descriptor_set_layout(storage_layout, None);
            };
            let pool = match device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(std::slice::from_ref(&pool_size)),
                None,
            ) {
                Ok(p) => p,
                Err(e) => {
                    undo(None);
                    return Err(e.into());
                }
            };
            let set_layouts = [storage_layout];
            let set = match device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&set_layouts),
            ) {
                Ok(sets) => sets[0],
                Err(e) => {
                    undo(Some(pool));
                    return Err(e.into());
                }
            };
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
                        .dst_set(set)
                        .dst_binding(binding as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(std::slice::from_ref(info))
                })
                .collect();
            device.update_descriptor_sets(&writes, &[]);

            let pipeline = match Pipeline::new(
                device,
                layout,
                formats,
                shaders,
                DrawStyle::Points, // POINT_LIST; the shader must write gl_PointSize
                true,
                VertexSource::Pulled,
            ) {
                Ok(p) => p,
                Err(e) => {
                    undo(Some(pool));
                    return Err(e);
                }
            };
            Ok(PointsPipeline {
                storage_layout,
                layout,
                pool,
                set,
                pipeline,
            })
        }
    }

    /// # Safety
    /// Call exactly once, after the GPU has finished all work using this pipeline.
    pub(crate) unsafe fn destroy(&self, device: &Device) {
        // SAFETY: forwarded from the caller; the set goes with its pool.
        unsafe {
            self.pipeline.destroy(device);
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_descriptor_set_layout(self.storage_layout, None);
        }
    }
}
