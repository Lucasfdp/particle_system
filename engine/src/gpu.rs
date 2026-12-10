//! GPU context: the Vulkan loader, instance, debug messenger, window surface,
//! logical device and swapchain.
//!
//! Creation order: loader → instance → debug messenger → surface → physical device
//! (chosen) → logical device → queue (fetched) → swapchain → image views → frame slots
//! → shader inputs (§ 10: layouts, descriptor pool, per-slot camera buffers)
//! → depth image (§ 11) → textures (§ 14: sampler, pool, white texture 0).
//! Pipelines and meshes are added later, by the app, through `Gfx` (§ 8).
//! `Drop` waits for the GPU to go idle, then destroys in the mirror order.

use std::ffi::{CStr, c_char, c_void};
use std::fmt;

use ash::{Device, Entry, Instance, ext, khr, vk};
use raw_window_handle::{HandleError, HasDisplayHandle, HasWindowHandle};

use crate::app::{Frame, GpuInfo, MeshId, Overlay, PipelineId, TextureId};
use crate::buffer::{Buffer, Uploader};
use crate::compute::{
    COMPUTE_ONCE_READERS, ComputePipeline, ComputeShader, StorageMemory, compute_once_barrier,
};
use crate::defaults::TEXT_SHADERS;
use crate::depth::DepthImage;
use crate::frames::{
    self, DispatchRecord, Draw, DrawList, FRAMES_IN_FLIGHT, FrameTarget, Frames, PointsDraw,
    ProbePass,
};
use crate::mesh::{Mesh, MeshData, Vertex};
use crate::overlay;
use crate::pipeline::VertexSource;
use crate::pipeline::{DrawStyle, Pipeline, Shaders};
use crate::points::PointsPipeline;
use crate::probe::{PROBE_SIZE, ReflectionProbe, face_cameras};
use crate::shader_inputs::{INSTANCE_CAPACITY, MAIN_VIEW, ShaderInputs, push_bytes};
use crate::spirv::SpirvError;
use crate::swapchain::{PresentPreference, Swapchain};
use crate::texture::{Textures, WHITE_CUBE};
use crate::tga::{Image, load_tga};

const VALIDATION_LAYER: &CStr = c"VK_LAYER_KHRONOS_validation";

/// Everything that can go wrong while setting up the GPU.
#[derive(Debug)]
pub(crate) enum GpuError {
    /// The Vulkan loader library (`libvulkan`) could not be opened.
    Load(ash::LoadingError),
    /// A Vulkan call returned an error code.
    Vulkan(vk::Result),
    /// No GPU has a queue family that can draw *and* present to the window.
    NoSuitableGpu,
    /// The window couldn't hand over its platform handles.
    WindowHandle(HandleError),
    /// The GPU or surface lacks something scop needs.
    Unsupported(&'static str),
    /// Shader bytes that aren't valid SPIR-V.
    Spirv(SpirvError),
    /// A draw request named a pipeline or mesh this context never created.
    UnknownHandle,
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GpuError::Load(e) => write!(f, "could not load the Vulkan library: {e}"),
            GpuError::Vulkan(e) => write!(f, "Vulkan error: {e}"),
            GpuError::NoSuitableGpu => {
                write!(f, "no GPU can both draw and present to this window")
            }
            GpuError::WindowHandle(e) => write!(f, "could not get the window's handles: {e}"),
            GpuError::Unsupported(what) => write!(f, "unsupported: {what}"),
            GpuError::Spirv(e) => write!(f, "bad shader: {e}"),
            GpuError::UnknownHandle => {
                write!(f, "draw request with an unknown pipeline, mesh or texture")
            }
        }
    }
}

impl std::error::Error for GpuError {}

impl From<ash::LoadingError> for GpuError {
    fn from(e: ash::LoadingError) -> Self {
        GpuError::Load(e)
    }
}

impl From<SpirvError> for GpuError {
    fn from(e: SpirvError) -> Self {
        GpuError::Spirv(e)
    }
}

impl From<HandleError> for GpuError {
    fn from(e: HandleError) -> Self {
        GpuError::WindowHandle(e)
    }
}

impl From<vk::Result> for GpuError {
    fn from(e: vk::Result) -> Self {
        GpuError::Vulkan(e)
    }
}

/// Owns every Vulkan object needed before anything can be drawn.
///
/// Deliberately not `Clone` or `Copy`: one owner, so one destroy.
/// **Must be dropped before the window it was created from** (the surface points at it).
pub(crate) struct GpuContext {
    _entry: Entry, // keeps the loader library open for as long as the instance lives
    instance: Instance,
    debug: Option<DebugMessenger>,
    surface_loader: khr::surface::Instance,
    surface: vk::SurfaceKHR,
    physical_device: vk::PhysicalDevice,
    device: Device,
    queue: vk::Queue,
    queue_family_index: u32,
    swapchain_loader: khr::swapchain::Device,
    swapchain: Swapchain,
    /// particle_system § 1: vsync or uncapped — kept so a resize rebuilds the same way.
    present: PresentPreference,
    rendering_loader: khr::dynamic_rendering::Device,
    /// § 18: whether `fillModeNonSolid` was enabled at device creation (wireframe).
    wireframe: bool,
    /// § 22: already said that copies didn't fit in the instance list (say it once).
    warned_instances: bool,
    memory_types: vk::PhysicalDeviceMemoryProperties,
    frames: Frames,
    inputs: ShaderInputs,
    depth: DepthImage,
    textures: Textures,
    // Owned here, handed out to the app as `PipelineId(i)` / `MeshId(i)` (§ 8).
    pipelines: Vec<Pipeline>,
    /// particle_system § 3: compute pipelines (`ComputeId` indexes this).
    computes: Vec<ComputePipeline>,
    /// particle_system § 6: points pipelines pulling from storage (`PointsId`).
    points: Vec<PointsPipeline>,
    /// particle_system § 7 experiment: `ENGINE_SKIP_HANDOVER=1` in a debug build
    /// leaves out barrier B. Always false in release builds.
    skip_handover: bool,
    /// particle_system § 3: storage buffers (`StorageId` indexes this): buffer, size, memory.
    storage: Vec<(Buffer, vk::DeviceSize, StorageMemory)>,
    /// `None` = destroyed (§ 19). Slots are never reused, so an old `MeshId` can
    /// only ever fail, never draw a different mesh.
    meshes: Vec<Option<Mesh>>,
    /// § 25: the reflection probe (one, reused every frame that asks for it).
    probe: ReflectionProbe,
    /// § 23/25: the fixed environment (view, sampler), to go back to.
    environment: (vk::ImageView, vk::Sampler),
    /// § 25: per frame slot, whether its main view's binding 2 is the probe's cube.
    main_reads_probe: [bool; FRAMES_IN_FLIGHT],
    /// § 25 extra: the text kit (`None` only while being built).
    overlay: Option<Overlay>,
}

/// What happened when a frame was drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FrameStatus {
    /// Drawn and shown.
    Presented,
    /// Drawn and shown, but the swapchain no longer matches the window exactly:
    /// the caller should `rebuild_for_window` before the next frame (§ 16).
    Suboptimal,
    /// Skipped: the swapchain no longer matches the window and can't be used.
    /// The caller must `rebuild_for_window` before the next frame (§ 16).
    OutOfDate,
}

impl GpuContext {
    /// Sets up Vulkan for drawing into `window`.
    ///
    /// `size` is the window's size in **physical** pixels (not logical points).
    /// The caller must drop the returned context before dropping the window.
    pub(crate) fn new(
        app_name: &CStr,
        window: &(impl HasDisplayHandle + HasWindowHandle),
        size: (u32, u32),
        present: PresentPreference,
    ) -> Result<Self, GpuError> {
        let display_handle = window.display_handle()?.as_raw();
        let window_handle = window.window_handle()?.as_raw();
        // The instance extensions this platform's windows need
        // (on macOS: VK_KHR_surface + VK_EXT_metal_surface).
        let window_extensions = ash_window::enumerate_required_extensions(display_handle)?;

        let entry = load_entry()?;

        let mut validation = cfg!(debug_assertions) && has_layer(&entry, VALIDATION_LAYER)?;
        if cfg!(debug_assertions) && !validation {
            eprintln!("warning: validation layer not found, running without it");
        }
        let portability = has_instance_extension(&entry, khr::portability_enumeration::NAME)?;

        // The layer can be listed (its JSON description was found) yet fail to load
        // (its library wasn't). Run without it rather than refusing to start.
        let instance =
            match create_instance(&entry, app_name, window_extensions, validation, portability) {
                Err(GpuError::Vulkan(vk::Result::ERROR_LAYER_NOT_PRESENT)) if validation => {
                    eprintln!("warning: validation layer failed to load, running without it");
                    validation = false;
                    create_instance(&entry, app_name, window_extensions, validation, portability)?
                }
                result => result?,
            };

        // From here on, `Drop` can't clean up if a step fails (there's no struct yet),
        // so each failure destroys what already exists, children first, by hand.
        let debug = if validation {
            match create_debug_messenger(&entry, &instance) {
                Ok(d) => Some(d),
                Err(e) => {
                    destroy_instance_level(&instance, &None);
                    return Err(e);
                }
            }
        } else {
            None
        };

        let surface_loader = khr::surface::Instance::new(&entry, &instance);
        // SAFETY: the handles come from a live window that the caller keeps alive
        // for longer than this context.
        let surface = match unsafe {
            ash_window::create_surface(&entry, &instance, display_handle, window_handle, None)
        } {
            Ok(s) => s,
            Err(e) => {
                destroy_instance_level(&instance, &debug);
                return Err(e.into());
            }
        };
        let fail = |e: GpuError| -> GpuError {
            // SAFETY: nothing created from the surface exists yet.
            unsafe { surface_loader.destroy_surface(surface, None) };
            destroy_instance_level(&instance, &debug);
            e
        };

        let (physical_device, queue_family_index) =
            pick_physical_device(&instance, &surface_loader, surface).map_err(fail)?;
        let (device, wireframe) =
            create_device(&instance, physical_device, queue_family_index).map_err(fail)?;

        // SAFETY: family `queue_family_index` was requested with 1 queue, so index 0 exists.
        let queue = unsafe { device.get_device_queue(queue_family_index, 0) };

        let swapchain_loader = khr::swapchain::Device::new(&instance, &device);
        let swapchain = Swapchain::new(
            &device,
            &swapchain_loader,
            &surface_loader,
            surface,
            physical_device,
            size,
            vk::SwapchainKHR::null(), // first one: nothing to replace
            present,
        )
        .map_err(|e| {
            // SAFETY: the swapchain cleaned up after itself; nothing else uses the device.
            unsafe { device.destroy_device(None) };
            fail(e)
        })?;

        // On Vulkan 1.2 the dynamic rendering functions come from the extension's
        // own function table, not from `Device`.
        let rendering_loader = khr::dynamic_rendering::Device::new(&instance, &device);
        let frames = Frames::new(&device, queue_family_index).map_err(|e| {
            // SAFETY: Frames cleaned up after itself; nothing has been submitted yet.
            unsafe {
                swapchain.destroy(&device, &swapchain_loader);
                device.destroy_device(None);
            }
            fail(e)
        })?;

        // Which kinds of memory this GPU has (§ 7: buffers pick from these).
        // SAFETY: plain query on a live instance.
        let memory_types =
            unsafe { instance.get_physical_device_memory_properties(physical_device) };

        // § 10: the shared pipeline layout and one camera buffer per frame slot.
        let inputs = ShaderInputs::new(&device, &memory_types, FRAMES_IN_FLIGHT).map_err(|e| {
            // SAFETY: ShaderInputs cleaned up after itself; nothing has been submitted yet.
            unsafe {
                frames.destroy(&device);
                swapchain.destroy(&device, &swapchain_loader);
                device.destroy_device(None);
            }
            fail(e)
        })?;

        // § 11: the depth buffer, the same size as the swapchain images.
        let depth = DepthImage::new(
            &instance,
            physical_device,
            &device,
            &memory_types,
            swapchain.extent,
        )
        .map_err(|e| {
            // SAFETY: DepthImage cleaned up after itself; nothing has been submitted yet.
            unsafe {
                inputs.destroy(&device);
                frames.destroy(&device);
                swapchain.destroy(&device, &swapchain_loader);
                device.destroy_device(None);
            }
            fail(e)
        })?;

        // § 14: the shared sampler, the texture pool, and texture 0 (1×1 white).
        let uploader = Uploader {
            device: &device,
            memory_types: &memory_types,
            pool: frames.pool(),
            queue,
        };
        let textures = Textures::new(&uploader, inputs.texture_set_layout).map_err(|e| {
            // SAFETY: Textures cleaned up after itself; its uploads were waited for.
            unsafe {
                depth.destroy(&device);
                inputs.destroy(&device);
                frames.destroy(&device);
                swapchain.destroy(&device, &swapchain_loader);
                device.destroy_device(None);
            }
            fail(e)
        })?;
        // § 23: until the app sets one, the environment is the white cube. Written
        // before the first frame, so nothing is using the sets yet.
        let environment = textures
            .cube(WHITE_CUBE)
            .expect("texture 1 is always the white cube");
        // SAFETY: no frame has been submitted.
        unsafe { inputs.set_environment(&device, environment.0, environment.1) };
        // § 25: the reflection probe, same colour format as the screen.
        let probe = ReflectionProbe::new(
            &instance,
            physical_device,
            &device,
            &memory_types,
            swapchain.format.format,
        )
        .map_err(|e| {
            // SAFETY: as above — nothing submitted, each destroyed once.
            unsafe {
                textures.destroy(&device);
                depth.destroy(&device);
                inputs.destroy(&device);
                frames.destroy(&device);
                swapchain.destroy(&device, &swapchain_loader);
                device.destroy_device(None);
            }
            fail(e)
        })?;

        let mut gpu = GpuContext {
            _entry: entry,
            instance,
            debug,
            surface_loader,
            surface,
            physical_device,
            device,
            queue,
            queue_family_index,
            swapchain_loader,
            swapchain,
            present,
            rendering_loader,
            wireframe,
            warned_instances: false,
            memory_types,
            frames,
            inputs,
            depth,
            textures,
            pipelines: Vec::new(),
            computes: Vec::new(),
            points: Vec::new(),
            skip_handover: cfg!(debug_assertions) && env_flag("ENGINE_SKIP_HANDOVER"),
            storage: Vec::new(),
            meshes: Vec::new(),
            probe,
            environment,
            main_reads_probe: [false; FRAMES_IN_FLIGHT],
            overlay: None,
        };
        // From here `gpu` is whole: on error its `Drop` cleans up everything.
        gpu.overlay = Some(gpu.create_overlay()?);
        Ok(gpu)
    }

    /// § 25 extra: the text pipeline (a background one: tests depth, never writes
    /// it), a unit quad (corners 0..1) and the font, as a texture.
    fn create_overlay(&mut self) -> Result<Overlay, GpuError> {
        let font = load_tga(overlay::FONT_TGA)
            .map_err(|_| GpuError::Unsupported("the built-in font is unreadable"))?;
        let corner = |x: f32, y: f32| Vertex {
            position: [x, y, 0.0],
            colour: [1.0; 3],
            uv: [x, y],
            normal: [0.0, 0.0, -1.0],
        };
        let quad = MeshData {
            vertices: vec![
                corner(0.0, 0.0),
                corner(1.0, 0.0),
                corner(1.0, 1.0),
                corner(0.0, 1.0),
            ],
            indices: vec![0, 1, 2, 0, 2, 3],
        };
        Ok(Overlay {
            pipeline: self.create_background_pipeline(TEXT_SHADERS)?,
            quad: self.create_mesh(&quad)?,
            font: TextureId(self.create_texture(&font)?),
        })
    }

    /// § 25: the engine's text kit and the image's size, for `Frame`.
    pub(crate) fn overlay(&self) -> Option<Overlay> {
        self.overlay
    }

    pub(crate) fn size(&self) -> (f32, f32) {
        let e = self.swapchain.extent;
        (e.width as f32, e.height as f32)
    }

    /// Whether this device can draw in `style` (§ 18). Fill and points always;
    /// wireframe only if `fillModeNonSolid` was enabled at device creation.
    pub(crate) fn supports(&self, style: DrawStyle) -> bool {
        match style {
            DrawStyle::Fill | DrawStyle::Points => true,
            DrawStyle::Wireframe => self.wireframe,
        }
    }

    /// Builds a pipeline drawing in `style` for the swapchain's format and returns
    /// its ticket.
    pub(crate) fn create_pipeline(
        &mut self,
        shaders: Shaders<'_>,
        style: DrawStyle,
    ) -> Result<PipelineId, GpuError> {
        let pipeline = self.build_pipeline(shaders, style, true)?;
        self.pipelines.push(pipeline);
        Ok(PipelineId(self.pipelines.len() - 1))
    }

    /// § 23: a solid pipeline with depth writing off, for backgrounds (the sky): drawn
    /// first, it paints the background and leaves the depth image untouched.
    pub(crate) fn create_background_pipeline(
        &mut self,
        shaders: Shaders<'_>,
    ) -> Result<PipelineId, GpuError> {
        let pipeline = self.build_pipeline(shaders, DrawStyle::Fill, false)?;
        self.pipelines.push(pipeline);
        Ok(PipelineId(self.pipelines.len() - 1))
    }

    /// § 21, the pipeline swap: builds the new pipeline first — if that fails, the
    /// old one is untouched and still drawn. Then waits for the GPU (frames in flight
    /// may use the old one), destroys the old one and puts the new one in its slot:
    /// same id, so the app's tickets keep working.
    pub(crate) fn replace_pipeline(
        &mut self,
        id: PipelineId,
        shaders: Shaders<'_>,
        style: DrawStyle,
    ) -> Result<(), GpuError> {
        let Some(old) = self.pipelines.get(id.0) else {
            return Err(GpuError::UnknownHandle);
        };
        // § 23: a background pipeline stays a background pipeline.
        let new = self.build_pipeline(shaders, style, old.depth_write)?;
        // SAFETY: after the wait nothing on the GPU uses the old pipeline; it's
        // replaced in its slot, so it's destroyed exactly once.
        unsafe {
            if let Err(e) = self.device.device_wait_idle() {
                new.destroy(&self.device); // never used: safe to destroy now
                return Err(e.into());
            }
            let old = std::mem::replace(&mut self.pipelines[id.0], new);
            old.destroy(&self.device);
        }
        Ok(())
    }

    /// One pipeline for the swapchain's format, after checking the style is possible.
    fn build_pipeline(
        &self,
        shaders: Shaders<'_>,
        style: DrawStyle,
        depth_write: bool,
    ) -> Result<Pipeline, GpuError> {
        // Checked here, so a missing feature is a clear error, not a validation
        // message (Q-18.4) — or, without validation, undefined behaviour.
        if !self.supports(style) {
            return Err(GpuError::Unsupported(
                "fillModeNonSolid (wireframe drawing) on this GPU",
            ));
        }
        Pipeline::new(
            &self.device,
            self.inputs.pipeline_layout,
            (self.swapchain.format.format, self.depth.format),
            shaders,
            style,
            depth_write,
            VertexSource::Mesh,
        )
    }

    /// Uploads a mesh to device-local memory and returns its ticket.
    /// particle_system § 3: builds a compute pipeline. Refuses a local size this GPU
    /// can't run (§ 2's limits) instead of letting pipeline creation fail obscurely.
    pub(crate) fn create_compute(&mut self, shader: &ComputeShader<'_>) -> Result<usize, GpuError> {
        let limits = self.properties().limits;
        if shader.local_size == 0
            || shader.local_size > limits.max_compute_work_group_invocations
            || shader.local_size > limits.max_compute_work_group_size[0]
        {
            return Err(GpuError::Unsupported(
                "compute local size is 0 or above this GPU's workgroup limit",
            ));
        }
        let pipeline = ComputePipeline::new(&self.device, shader)?;
        self.computes.push(pipeline);
        Ok(self.computes.len() - 1)
    }

    /// particle_system § 6: a points pipeline whose vertex shader pulls from these
    /// storage buffers (set 2, bindings in order). Drawing only reads them.
    pub(crate) fn create_points(
        &mut self,
        shaders: Shaders<'_>,
        buffers: &[usize],
    ) -> Result<usize, GpuError> {
        let handles = buffers
            .iter()
            .map(|&id| self.storage.get(id).map(|(b, _, _)| b.handle))
            .collect::<Option<Vec<_>>>()
            .ok_or(GpuError::UnknownHandle)?;
        let points = PointsPipeline::new(
            &self.device,
            &self.inputs,
            (self.swapchain.format.format, self.depth.format),
            shaders,
            &handles,
        )?;
        self.points.push(points);
        Ok(self.points.len() - 1)
    }

    /// particle_system § 3: a storage buffer of `size` bytes in `memory`. Never
    /// zero-sized (invalid in Vulkan, Q-1.5).
    pub(crate) fn create_storage(
        &mut self,
        size: vk::DeviceSize,
        memory: StorageMemory,
    ) -> Result<usize, GpuError> {
        if size == 0 {
            return Err(GpuError::Unsupported("a storage buffer of 0 bytes"));
        }
        // § 4: the app should check first (with a friendlier message); this is the
        // engine's own guard so no app can ask for an allocation the driver refuses.
        if size > self.extra_properties().max_memory_allocation_size {
            return Err(GpuError::Unsupported(
                "storage buffer bigger than this GPU's largest allocation",
            ));
        }
        let buffer = Buffer::new(
            &self.device,
            &self.memory_types,
            size,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            memory.flags(),
        )?;
        self.storage.push((buffer, size, memory));
        Ok(self.storage.len() - 1)
    }

    /// particle_system § 3: points a compute pipeline's set 0 at these storage
    /// buffers, in binding order. Waits for the GPU first: a frame in flight may be
    /// using the set.
    pub(crate) fn bind_compute(
        &mut self,
        compute: usize,
        buffers: &[usize],
    ) -> Result<(), GpuError> {
        let handles = buffers
            .iter()
            .map(|&id| self.storage.get(id))
            .collect::<Option<Vec<_>>>()
            .ok_or(GpuError::UnknownHandle)?;
        // § 4: bindings cover the whole buffer, so each must fit the range limit.
        let range = vk::DeviceSize::from(self.properties().limits.max_storage_buffer_range);
        if handles.iter().any(|(_, size, _)| *size > range) {
            return Err(GpuError::Unsupported(
                "storage buffer bigger than this GPU's maxStorageBufferRange",
            ));
        }
        let handles: Vec<_> = handles.iter().map(|(b, _, _)| b.handle).collect();
        let pipeline = self
            .computes
            .get_mut(compute)
            .ok_or(GpuError::UnknownHandle)?;
        // SAFETY: after the wait nothing submitted uses the set.
        unsafe {
            self.device.device_wait_idle()?;
            pipeline.bind_buffers(&self.device, &handles)
        }
    }

    /// particle_system § 3: runs `workgroups` workgroups of `compute` once and
    /// **waits** until the GPU has finished — setup and tests only, never per frame.
    /// Ends with a barrier making the writes visible to the host, so a `read_storage`
    /// right after sees them.
    pub(crate) fn dispatch_once(
        &mut self,
        compute: usize,
        push: &[u8],
        workgroups: u32,
    ) -> Result<(), GpuError> {
        let pipeline = self.computes.get(compute).ok_or(GpuError::UnknownHandle)?;
        let uploader = Uploader {
            device: &self.device,
            memory_types: &self.memory_types,
            pool: self.frames.pool(),
            queue: self.queue,
        };
        uploader.run_once(|device, cmd| {
            // SAFETY: `cmd` is recording; the pipeline and its buffers outlive the
            // wait inside `run_once`.
            unsafe {
                pipeline.record(device, cmd, push, workgroups);
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    COMPUTE_ONCE_READERS,
                    vk::DependencyFlags::empty(),
                    &[compute_once_barrier()],
                    &[],
                    &[],
                );
            }
        })
    }

    /// particle_system § 3: copies a `Readable` storage buffer to the CPU. Waits for
    /// the GPU first. Refuses `Gpu` buffers: the CPU can't see them (and particles
    /// must never come back to RAM anyway).
    pub(crate) fn read_storage(&mut self, id: usize) -> Result<Vec<u8>, GpuError> {
        let (buffer, size, memory) = self.storage.get(id).ok_or(GpuError::UnknownHandle)?;
        if *memory != StorageMemory::Readable {
            return Err(GpuError::Unsupported(
                "reading a GPU-only storage buffer back to the CPU",
            ));
        }
        // SAFETY: Readable = HOST_VISIBLE | HOST_COHERENT, never kept mapped; after
        // the wait every submitted write has finished (dispatch_once's barrier made
        // its writes visible to the host).
        unsafe {
            self.device.device_wait_idle()?;
            buffer.read_bytes(&self.device, *size)
        }
    }

    pub(crate) fn create_mesh(&mut self, data: &MeshData) -> Result<MeshId, GpuError> {
        let uploader = Uploader {
            device: &self.device,
            memory_types: &self.memory_types,
            pool: self.frames.pool(),
            queue: self.queue,
        };
        let mesh = Mesh::upload(&uploader, data)?;
        self.meshes.push(Some(mesh));
        Ok(MeshId(self.meshes.len() - 1))
    }

    /// Destroys a mesh mid-run (§ 19). Waits for the GPU first: frames still in
    /// flight may have been recorded with this mesh's buffers (Q-19.3).
    pub(crate) fn destroy_mesh(&mut self, id: MeshId) -> Result<(), GpuError> {
        let Some(slot) = self.meshes.get_mut(id.0) else {
            return Err(GpuError::UnknownHandle);
        };
        let Some(mesh) = slot.take() else {
            return Err(GpuError::UnknownHandle); // destroyed already
        };
        // SAFETY: after the wait nothing on the GPU uses the mesh; it was taken out
        // of its slot, so it's destroyed exactly once.
        unsafe {
            if let Err(e) = self.device.device_wait_idle() {
                *slot = Some(mesh); // not destroyed: leave it where it was
                return Err(e.into());
            }
            mesh.destroy(&self.device);
        }
        Ok(())
    }

    /// Uploads a picture as a texture (§ 14). Returns its index for a `TextureId`.
    pub(crate) fn create_texture(&mut self, image: &Image) -> Result<usize, GpuError> {
        let uploader = Uploader {
            device: &self.device,
            memory_types: &self.memory_types,
            pool: self.frames.pool(),
            queue: self.queue,
        };
        self.textures
            .add(&uploader, self.inputs.texture_set_layout, image)
    }

    /// § 23: uploads six square faces as one cube map (+x, −x, +y, −y, +z, −z).
    pub(crate) fn create_cube_texture(&mut self, faces: [&Image; 6]) -> Result<usize, GpuError> {
        let uploader = Uploader {
            device: &self.device,
            memory_types: &self.memory_types,
            pool: self.frames.pool(),
            queue: self.queue,
        };
        self.textures
            .add_cube(&uploader, self.inputs.texture_set_layout, faces)
    }

    /// § 23: makes cube map `index` the environment every draw can read (set 0,
    /// binding 2). Waits for the GPU first: frames in flight use the sets.
    pub(crate) fn set_environment(&mut self, index: usize) -> Result<(), GpuError> {
        let Some((view, sampler)) = self.textures.cube(index) else {
            return Err(GpuError::Unsupported("the environment must be a cube map"));
        };
        // SAFETY: after the wait no submitted frame uses the sets.
        unsafe {
            self.device.device_wait_idle()?;
            self.inputs.set_environment(&self.device, view, sampler);
        }
        // § 25: every set now reads the fixed one (the main views included).
        self.environment = (view, sampler);
        self.main_reads_probe = [false; FRAMES_IN_FLIGHT];
        Ok(())
    }

    /// After a resize (§ 16): waits for the GPU, then replaces the swapchain and the
    /// depth image with ones of `size` (physical pixels). Pipelines, camera buffers,
    /// meshes and textures don't depend on the window size, so they stay.
    pub(crate) fn rebuild_for_window(&mut self, size: (u32, u32)) -> Result<(), GpuError> {
        // SAFETY: after the wait, nothing submitted uses the old swapchain or depth image.
        unsafe {
            // The CPU waits until the GPU has finished all submitted work.
            self.device.device_wait_idle()?;

            let swapchain = Swapchain::new(
                &self.device,
                &self.swapchain_loader,
                &self.surface_loader,
                self.surface,
                self.physical_device,
                size,
                self.swapchain.handle, // hand over the old one
                self.present,          // same preference as the first one
            )?;
            let old = std::mem::replace(&mut self.swapchain, swapchain);
            old.destroy(&self.device, &self.swapchain_loader);

            // The pipelines were built for one colour format; a resize never changes
            // it in practice, but if it ever did, drawing would be wrong — say so.
            if self.swapchain.format != old.format {
                return Err(GpuError::Unsupported("swapchain format changed on resize"));
            }

            // The depth image must match the new size exactly (one depth slot per pixel).
            let depth = DepthImage::new(
                &self.instance,
                self.physical_device,
                &self.device,
                &self.memory_types,
                self.swapchain.extent,
            )?;
            let old_depth = std::mem::replace(&mut self.depth, depth);
            old_depth.destroy(&self.device);
        }
        Ok(())
    }

    /// Width ÷ height of the swapchain images, i.e. of what the next frame draws into.
    pub(crate) fn aspect(&self) -> f32 {
        let vk::Extent2D { width, height } = self.swapchain.extent;
        if height == 0 {
            return 1.0; // minimised: nothing is drawn anyway, avoid dividing by zero
        }
        width as f32 / height as f32
    }

    /// Draws one frame from the app's draw list: clears the next swapchain image,
    /// draws each requested mesh, and shows it. The § 5 loop, in order:
    /// wait fence → write camera → acquire → reset fence → record → submit → present.
    pub(crate) fn draw_frame(&mut self, frame: &Frame) -> Result<FrameStatus, GpuError> {
        let slot_index = self.frames.index();
        if frame.instances_dropped && !self.warned_instances {
            eprintln!(
                "engine: more copies than the instance list holds ({}): drawing the ones that fit",
                INSTANCE_CAPACITY - 1
            );
            self.warned_instances = true;
        }

        // Turn tickets into the real objects before touching the GPU, so a bad
        // ticket fails cleanly instead of half-way through a frame.
        let mut list = DrawList {
            clear_colour: frame.clear_colour,
            layout: self.inputs.pipeline_layout,
            camera_set: self.inputs.camera_set(slot_index, MAIN_VIEW),
            draws: Vec::with_capacity(frame.draws.len()),
            points: Vec::with_capacity(frame.points.len()),
            dispatches: Vec::with_capacity(frame.dispatches.len()),
            skip_handover: self.skip_handover,
        };
        for (id, push, workgroups) in &frame.dispatches {
            let pipeline = self.computes.get(id.0).ok_or(GpuError::UnknownHandle)?;
            if push.len() != pipeline.push_bytes as usize {
                return Err(GpuError::Unsupported(
                    "compute push constants of the wrong size for this pipeline",
                ));
            }
            list.dispatches.push(DispatchRecord {
                pipeline,
                push,
                workgroups: *workgroups,
            });
        }
        for &(id, count) in &frame.points {
            let points = self.points.get(id.0).ok_or(GpuError::UnknownHandle)?;
            list.points.push(PointsDraw {
                pipeline: points.pipeline.handle,
                layout: points.layout,
                set: points.set,
                count,
            });
        }
        let mut in_reflections = Vec::with_capacity(frame.draws.len());
        for call in &frame.draws {
            match (
                self.pipelines.get(call.pipeline.0),
                self.meshes.get(call.mesh.0).and_then(Option::as_ref),
                self.textures.set(call.texture.0),
            ) {
                (Some(p), Some(m), Some(t)) => list.draws.push(Draw {
                    pipeline: p.handle,
                    mesh: m,
                    texture_set: t,
                    push: push_bytes(call.model, call.params),
                    instances: call.instances,
                }),
                _ => return Err(GpuError::UnknownHandle),
            }
            in_reflections.push(call.in_reflections);
        }
        // § 25: the probe's draws = the same list minus the excluded ones.
        let probe = frame.probe.map(|_| ProbePass {
            image: self.probe.image,
            face_views: self.probe.face_views,
            extent: vk::Extent2D {
                width: PROBE_SIZE,
                height: PROBE_SIZE,
            },
            depth: &self.probe.depth,
            sets: std::array::from_fn(|face| self.inputs.camera_set(slot_index, face + 1)),
            draws: list
                .draws
                .iter()
                .zip(&in_reflections)
                .filter(|&(_, &keep)| keep)
                .map(|(draw, _)| *draw)
                .collect(),
        });

        let slot = self.frames.current();

        // SAFETY: every handle below belongs to this context and is alive; the fence
        // wait guarantees the GPU has finished with this slot's command buffer.
        unsafe {
            // 1. Wait until the GPU has finished the work last submitted from this slot.
            self.device.wait_for_fences(&[slot.fence], true, u64::MAX)?;

            // 1b. Only now is this slot's camera buffer free: the GPU has finished the
            //     last frame that read it (Q-10.2). Write this frame's camera.
            self.inputs.write_camera(
                (slot_index, MAIN_VIEW),
                frame.camera,
                frame.light,
                frame.eye,
            );
            // § 25: the probe's six face cameras (same light; the "eye" is the probe).
            if let Some((position, near, far)) = frame.probe {
                let eye = [position.x, position.y, position.z, 1.0];
                for (face, camera) in face_cameras(position, near, far).into_iter().enumerate() {
                    self.inputs
                        .write_camera((slot_index, face + 1), camera, frame.light, eye);
                }
            }
            // § 25: the main view reads the probe's cube while a probe is captured,
            // the fixed environment otherwise. Safe to rewrite: this slot's last frame
            // is finished (the fence), and only the main view's set changes.
            let wants_probe = frame.probe.is_some();
            if wants_probe != self.main_reads_probe[slot_index] {
                let (view, sampler) = if wants_probe {
                    (self.probe.cube_view, self.textures.sampler())
                } else {
                    self.environment
                };
                self.inputs.set_view_environment(
                    &self.device,
                    (slot_index, MAIN_VIEW),
                    view,
                    sampler,
                );
                self.main_reads_probe[slot_index] = wants_probe;
            }
            // § 22: and this frame's instance list (position 0 stays the identity).
            self.inputs.write_instances(slot_index, &frame.instances);

            // 2. Which image do we draw into? `image_free` is raised once it's off screen.
            let acquired = self.swapchain_loader.acquire_next_image(
                self.swapchain.handle,
                u64::MAX,
                slot.image_free,
                vk::Fence::null(),
            );
            let (image_index, acquire_suboptimal) = match acquired {
                Ok(result) => result,
                // Return *before* resetting the fence, or this slot would wait forever.
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => return Ok(FrameStatus::OutOfDate),
                Err(e) => return Err(e.into()),
            };
            let target = FrameTarget {
                image: self.swapchain.images[image_index as usize],
                view: self.swapchain.views[image_index as usize],
                extent: self.swapchain.extent,
                depth: &self.depth,
            };
            let render_done = self.swapchain.render_done[image_index as usize];

            // 3. Acquire succeeded, so we're definitely submitting: switch the light off.
            self.device.reset_fences(&[slot.fence])?;

            // 4. Write the instruction sheet.
            frames::record_frame(
                &self.device,
                &self.rendering_loader,
                slot.command_buffer,
                &target,
                &list,
                probe.as_ref(),
            )?;

            // 5. Hand it over: wait for `image_free` before the first write to the
            //    image (COLOR_ATTACHMENT_OUTPUT stage); when finished, raise
            //    `render_done` and switch the fence on.
            let wait_semaphores = [slot.image_free];
            let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
            let command_buffers = [slot.command_buffer];
            let signal_semaphores = [render_done];
            let submit = vk::SubmitInfo::default()
                .wait_semaphores(&wait_semaphores)
                .wait_dst_stage_mask(&wait_stages)
                .command_buffers(&command_buffers)
                .signal_semaphores(&signal_semaphores);
            self.device
                .queue_submit(self.queue, &[submit], slot.fence)?;

            // 6. Ask for it to be shown once `render_done` is raised.
            let swapchains = [self.swapchain.handle];
            let image_indices = [image_index];
            let present = vk::PresentInfoKHR::default()
                .wait_semaphores(&signal_semaphores)
                .swapchains(&swapchains)
                .image_indices(&image_indices);
            let presented = self.swapchain_loader.queue_present(self.queue, &present);

            // The work is submitted whatever present said, so move on to the next slot.
            self.frames.advance();

            match presented {
                Ok(false) if !acquire_suboptimal => Ok(FrameStatus::Presented),
                Ok(_) => Ok(FrameStatus::Suboptimal),
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Ok(FrameStatus::OutOfDate),
                Err(e) => Err(e.into()),
            }
        }
    }
    /// Facts about the GPU and swapchain, as plain values for the app to print.
    pub(crate) fn info(&self) -> GpuInfo {
        let extra = self.extra_properties();
        let props = self.properties();
        let v = props.api_version;
        GpuInfo {
            name: props
                .device_name_as_c_str()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_else(|_| String::from("<unnamed GPU>")),
            vulkan_version: (
                vk::api_version_major(v),
                vk::api_version_minor(v),
                vk::api_version_patch(v),
            ),
            queue_family: self.queue_family_index,
            swapchain_format: format!("{:?}", self.swapchain.format.format),
            present_mode: format!("{:?}", self.swapchain.present_mode),
            depth_format: format!("{:?}", self.depth.format),
            extent: (self.swapchain.extent.width, self.swapchain.extent.height),
            image_count: self.swapchain.images.len(),
            point_size_range: (
                props.limits.point_size_range[0],
                props.limits.point_size_range[1],
            ),
            max_workgroup_invocations: props.limits.max_compute_work_group_invocations,
            max_workgroup_size: props.limits.max_compute_work_group_size,
            max_workgroup_count: props.limits.max_compute_work_group_count,
            max_shared_memory: props.limits.max_compute_shared_memory_size,
            subgroup_size: extra.subgroup_size,
            max_storage_buffer_range: u64::from(props.limits.max_storage_buffer_range),
            max_memory_allocation_size: extra.max_memory_allocation_size,
        }
    }

    /// Numbers that aren't in the plain limits: they come from extra structs
    /// chained onto the "properties 2" query (Vulkan 1.1+; the instance asks for 1.2),
    /// all filled by one call.
    fn extra_properties(&self) -> ExtraProperties {
        let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
        let mut maintenance3 = vk::PhysicalDeviceMaintenance3Properties::default();
        let mut props = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut subgroup)
            .push_next(&mut maintenance3);
        // SAFETY: `physical_device` came from this instance, which is still alive;
        // the chained structs outlive the call.
        unsafe {
            self.instance
                .get_physical_device_properties2(self.physical_device, &mut props)
        };
        ExtraProperties {
            subgroup_size: subgroup.subgroup_size,
            max_memory_allocation_size: maintenance3.max_memory_allocation_size,
        }
    }

    fn properties(&self) -> vk::PhysicalDeviceProperties {
        // SAFETY: `physical_device` came from this instance, which is still alive.
        unsafe {
            self.instance
                .get_physical_device_properties(self.physical_device)
        }
    }
}

/// § 2 + § 4: the numbers `extra_properties` reads in one query.
struct ExtraProperties {
    subgroup_size: u32,
    max_memory_allocation_size: vk::DeviceSize,
}

impl Drop for GpuContext {
    fn drop(&mut self) {
        // SAFETY: mirror of creation order; children before parents; each object
        // is owned only by this struct, so each is destroyed exactly once.
        unsafe {
            // Nothing may be destroyed while the GPU might still be using it. If the
            // wait itself fails, the device is lost and there's nothing left to wait for.
            let _ = self.device.device_wait_idle();
            for mesh in self.meshes.iter().flatten() {
                mesh.destroy(&self.device);
            }
            for pipeline in &self.pipelines {
                pipeline.destroy(&self.device);
            }
            for compute in &self.computes {
                compute.destroy(&self.device);
            }
            for points in &self.points {
                points.destroy(&self.device);
            }
            for (buffer, _, _) in &self.storage {
                buffer.destroy(&self.device);
            }
            self.probe.destroy(&self.device);
            // Before `inputs`: the texture sets were made with its set-1 layout.
            self.textures.destroy(&self.device);
            // After the pipelines: they were built with its layout.
            self.inputs.destroy(&self.device);
            self.depth.destroy(&self.device);
            self.frames.destroy(&self.device);
            self.swapchain.destroy(&self.device, &self.swapchain_loader);
            self.device.destroy_device(None);
            self.surface_loader.destroy_surface(self.surface, None);
        }
        destroy_instance_level(&self.instance, &self.debug);
    }
}

type DebugMessenger = (ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT);

/// Destroys the debug messenger (if any), then the instance.
/// Everything created from the device must already be gone.
fn destroy_instance_level(instance: &Instance, debug: &Option<DebugMessenger>) {
    // SAFETY: called once, after the device (if any) is destroyed; messenger before instance.
    unsafe {
        if let Some((loader, messenger)) = debug {
            loader.destroy_debug_utils_messenger(*messenger, None);
        }
        instance.destroy_instance(None);
    }
}

// --------------------------------------------------------------------- creation steps

/// Opens the Vulkan loader library (`libvulkan`).
///
/// On macOS, Homebrew and the LunarG SDK install it in folders the system doesn't
/// search by default, so if the normal lookup fails, try those folders by full path.
/// (Setting `DYLD_FALLBACK_LIBRARY_PATH` in `.cargo/config.toml` doesn't work:
/// `cargo run` overwrites that variable with its own value.)
fn load_entry() -> Result<Entry, GpuError> {
    // SAFETY: opens the system loader; the caller keeps the `Entry` alive
    // for as long as anything created through it.
    let default = unsafe { Entry::load() };

    #[cfg(target_os = "macos")]
    if default.is_err() {
        use std::path::PathBuf;
        let mut candidates = Vec::new();
        if let Some(sdk) = std::env::var_os("VULKAN_SDK") {
            candidates.push(PathBuf::from(sdk).join("lib/libvulkan.dylib"));
        }
        candidates.push(PathBuf::from("/opt/homebrew/lib/libvulkan.dylib"));
        for path in candidates {
            // SAFETY: as above, from an explicit path.
            if let Ok(entry) = unsafe { Entry::load_from(&path) } {
                return Ok(entry);
            }
        }
    }

    Ok(default?)
}

fn has_layer(entry: &Entry, name: &CStr) -> Result<bool, GpuError> {
    // SAFETY: plain query on a loaded entry.
    let layers = unsafe { entry.enumerate_instance_layer_properties()? };
    Ok(layers.iter().any(|l| l.layer_name_as_c_str() == Ok(name)))
}

fn has_instance_extension(entry: &Entry, name: &CStr) -> Result<bool, GpuError> {
    // SAFETY: plain query on a loaded entry.
    let exts = unsafe { entry.enumerate_instance_extension_properties(None)? };
    Ok(exts.iter().any(|e| e.extension_name_as_c_str() == Ok(name)))
}

/// particle_system § 7: true when environment variable `name` is set to `1`.
fn env_flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v == "1")
}

fn create_instance(
    entry: &Entry,
    app_name: &CStr,
    window_extensions: &[*const c_char],
    validation: bool,
    portability: bool,
) -> Result<Instance, GpuError> {
    let app_info = vk::ApplicationInfo::default()
        .application_name(app_name)
        .application_version(vk::make_api_version(0, 0, 1, 0))
        .engine_name(c"engine")
        .engine_version(vk::make_api_version(0, 0, 1, 0))
        .api_version(vk::API_VERSION_1_2);

    // Pointers into 'static data (constants and c"" literals), so they never dangle.
    let mut extensions = window_extensions.to_vec();
    let mut flags = vk::InstanceCreateFlags::empty();
    if portability {
        extensions.push(khr::portability_enumeration::NAME.as_ptr());
        flags |= vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR;
    }
    if validation {
        extensions.push(ext::debug_utils::NAME.as_ptr());
    }
    // particle_system § 7: synchronisation validation on demand (it's slow). The
    // validation layer itself provides VK_EXT_validation_features.
    let sync_validation = validation && env_flag("ENGINE_SYNC_VALIDATION");
    if sync_validation {
        extensions.push(ext::validation_features::NAME.as_ptr());
        eprintln!("engine: synchronisation validation on");
    }
    let enabled_features = [vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION];
    let mut validation_features =
        vk::ValidationFeaturesEXT::default().enabled_validation_features(&enabled_features);
    let layers = if validation {
        vec![VALIDATION_LAYER.as_ptr()]
    } else {
        Vec::new()
    };

    // The real messenger only exists between instance creation and destruction.
    // Chaining this copy onto the create info also reports problems found *during*
    // `create_instance` and `destroy_instance` (e.g. "a child object was not destroyed").
    let mut debug_info = debug_messenger_info();
    let mut create_info = vk::InstanceCreateInfo::default()
        .application_info(&app_info)
        .enabled_extension_names(&extensions)
        .enabled_layer_names(&layers)
        .flags(flags);
    if validation {
        create_info = create_info.push_next(&mut debug_info);
    }
    if sync_validation {
        create_info = create_info.push_next(&mut validation_features);
    }

    // SAFETY: every pointer in `create_info` points to data alive until this call returns.
    Ok(unsafe { entry.create_instance(&create_info, None)? })
}

fn create_debug_messenger(entry: &Entry, instance: &Instance) -> Result<DebugMessenger, GpuError> {
    let loader = ext::debug_utils::Instance::new(entry, instance);
    let info = debug_messenger_info();
    // SAFETY: the instance was created with VK_EXT_debug_utils enabled.
    let messenger = unsafe { loader.create_debug_utils_messenger(&info, None)? };
    Ok((loader, messenger))
}

/// What the messenger reports (warnings and errors only: MoltenVK's info is chatty)
/// and which function it calls.
fn debug_messenger_info() -> vk::DebugUtilsMessengerCreateInfoEXT<'static> {
    vk::DebugUtilsMessengerCreateInfoEXT::default()
        .message_severity(
            vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
                | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
        )
        .message_type(
            vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
        )
        .pfn_user_callback(Some(debug_callback))
}

/// Called by the validation layer (C code) whenever it has something to report.
unsafe extern "system" fn debug_callback(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _types: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user_data: *mut c_void,
) -> vk::Bool32 {
    let level = if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
        "ERROR"
    } else {
        "WARNING"
    };
    // SAFETY: the layer passes a valid pointer for the duration of this call.
    let message = unsafe { data.as_ref() }
        .and_then(|d| unsafe { d.message_as_c_str() })
        .map(|m| m.to_string_lossy())
        .unwrap_or_default();
    eprintln!("[vulkan {level}] {message}");
    vk::FALSE // "don't abort the call that triggered this"
}

/// Returns the first GPU that supports the swapchain and dynamic rendering, and has
/// one queue family that can both draw and present to `surface`, plus that family's index.
fn pick_physical_device(
    instance: &Instance,
    surface_loader: &khr::surface::Instance,
    surface: vk::SurfaceKHR,
) -> Result<(vk::PhysicalDevice, u32), GpuError> {
    // SAFETY: plain queries on a live instance and surface.
    let devices = unsafe { instance.enumerate_physical_devices()? };
    let mut lacks_dynamic_rendering = false;
    let mut lacks_compute = false;
    for device in devices {
        if !has_device_extension(instance, device, khr::swapchain::NAME)? {
            continue;
        }
        if !supports_dynamic_rendering(instance, device)? {
            lacks_dynamic_rendering = true;
            continue;
        }
        let families = unsafe { instance.get_physical_device_queue_family_properties(device) };
        for (index, family) in families.iter().enumerate() {
            let index = index as u32;
            let draws = family.queue_flags.contains(vk::QueueFlags::GRAPHICS);
            // particle_system § 2: the same queue runs the compute shaders, so the
            // family must do all three (one queue, no hand-over between families).
            let computes = family.queue_flags.contains(vk::QueueFlags::COMPUTE);
            let presents = unsafe {
                surface_loader.get_physical_device_surface_support(device, index, surface)?
            };
            if draws && presents && !computes {
                lacks_compute = true;
            }
            if draws && presents && computes {
                return Ok((device, index));
            }
        }
    }
    if lacks_dynamic_rendering {
        return Err(GpuError::Unsupported(
            "VK_KHR_dynamic_rendering (the GPU driver may be too old)",
        ));
    }
    if lacks_compute {
        return Err(GpuError::Unsupported(
            "a queue family that draws, presents *and* computes",
        ));
    }
    Err(GpuError::NoSuitableGpu)
}

/// Dynamic rendering needs both: the extension listed, and its feature switch supported.
fn supports_dynamic_rendering(
    instance: &Instance,
    device: vk::PhysicalDevice,
) -> Result<bool, GpuError> {
    if !has_device_extension(instance, device, khr::dynamic_rendering::NAME)? {
        return Ok(false);
    }
    // Ask for the feature by chaining its struct onto the query (the pNext idea from § 3).
    let mut dynamic_rendering = vk::PhysicalDeviceDynamicRenderingFeatures::default();
    let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut dynamic_rendering);
    // SAFETY: plain query on a live instance; the chained struct outlives the call.
    unsafe { instance.get_physical_device_features2(device, &mut features) };
    Ok(dynamic_rendering.dynamic_rendering == vk::TRUE)
}

fn has_device_extension(
    instance: &Instance,
    device: vk::PhysicalDevice,
    name: &CStr,
) -> Result<bool, GpuError> {
    // SAFETY: plain query on a live instance.
    let exts = unsafe { instance.enumerate_device_extension_properties(device)? };
    Ok(exts.iter().any(|e| e.extension_name_as_c_str() == Ok(name)))
}

/// Creates the logical device. Also returns whether `fillModeNonSolid` (wireframe,
/// § 18) was enabled: it's optional, so a GPU without it still gets a device.
fn create_device(
    instance: &Instance,
    physical_device: vk::PhysicalDevice,
    queue_family_index: u32,
) -> Result<(Device, bool), GpuError> {
    // Swapchain and dynamic rendering: checked by `pick_physical_device`.
    // Portability subset: MoltenVK lists it and requires it to be enabled if listed.
    let mut extensions = vec![
        khr::swapchain::NAME.as_ptr(),
        khr::dynamic_rendering::NAME.as_ptr(),
    ];
    if has_device_extension(instance, physical_device, khr::portability_subset::NAME)? {
        extensions.push(khr::portability_subset::NAME.as_ptr());
    }

    let priorities = [1.0_f32];
    let queue_info = vk::DeviceQueueCreateInfo::default()
        .queue_family_index(queue_family_index)
        .queue_priorities(&priorities);
    // Enabling the extension adds its functions; the feature switch must also be on.
    let mut dynamic_rendering =
        vk::PhysicalDeviceDynamicRenderingFeatures::default().dynamic_rendering(true);

    // § 18: supported (this query) isn't enabled — the feature must also be *asked
    // for* here, or a LINE pipeline is a validation error (Q-18.4).
    // SAFETY: plain query on a live instance.
    let supported = unsafe { instance.get_physical_device_features(physical_device) };
    let wireframe = supported.fill_mode_non_solid == vk::TRUE;
    let enabled = vk::PhysicalDeviceFeatures::default().fill_mode_non_solid(wireframe);

    let create_info = vk::DeviceCreateInfo::default()
        .queue_create_infos(std::slice::from_ref(&queue_info))
        .enabled_extension_names(&extensions)
        .enabled_features(&enabled)
        .push_next(&mut dynamic_rendering);

    // SAFETY: every pointer in `create_info` points to data alive until this call returns.
    let device = unsafe { instance.create_device(physical_device, &create_info, None)? };
    Ok((device, wireframe))
}
