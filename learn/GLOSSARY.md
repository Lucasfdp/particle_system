# Glossary — particle_system

Terms in the order they were introduced. Plain language first, then precise.
Identifiers keep their English names. Terms already learned in scop are in scop's
`learn/GLOSSARY.md` and are not repeated here.

---

## Section 1 — A new app on the old engine

### release build
**Plain:** the fast version of the program, built for running, not debugging.
**Precise:** `cargo build --release`: `opt-level = 3`, no `debug_assertions`; in this
engine the validation layer is off. The only build performance is measured in.
**Introduced in:** § 1

### debug build
**Plain:** the slow, checked version of the program, built for finding bugs.
**Precise:** `cargo build`: minimal optimisation, overflow checks, `cfg!(debug_assertions)`
code included; the engine turns the Vulkan validation layer on.
**Introduced in:** § 1

### LTO
**Plain:** letting the compiler optimise across crate boundaries at the very end.
**Precise:** *link-time optimisation*. `lto = "thin"` in `[profile.release]`: a parallel,
cheaper variant of full ("fat") LTO; allows inlining `engine` functions into the app.
**Introduced in:** § 1

### codegen units
**Plain:** how many pieces a crate is cut into so it compiles in parallel.
**Precise:** *code generation units*. Fewer = slower builds, better optimisation;
`codegen-units = 1` gives the compiler the whole crate at once.
**Introduced in:** § 1

### frame time
**Plain:** how long one frame takes.
**Precise:** milliseconds between frames, `1000 / fps`. Compare optimisations in ms;
the subject's targets are 16.7 ms (60 fps) and 50 ms (20 fps).
**Introduced in:** § 1

### present mode
**Plain:** the rule for when a finished picture replaces the one on screen.
**Precise:** `VkPresentModeKHR`, chosen at swapchain creation from the list the surface
reports. Only `FIFO` is guaranteed.
**Introduced in:** § 1

### vsync
**Plain:** waiting for the screen's refresh before showing a new picture.
**Precise:** *vertical synchronisation* — syncing to the vertical blank between screen
refreshes. Caps fps at the refresh rate; prevents tearing.
**Introduced in:** § 1

### tearing
**Plain:** two frames shown at once, split by a horizontal line.
**Precise:** a new image presented while the display is part-way through scanning out
the previous one. Happens with `IMMEDIATE`.
**Introduced in:** § 1

### FIFO
**Plain:** "wait your turn": one new picture per screen refresh.
**Precise:** `VK_PRESENT_MODE_FIFO_KHR` — *first in, first out* queue of presented
images, one taken per vertical blank. Always supported; vsync on.
**Introduced in:** § 1

### IMMEDIATE
**Plain:** show the new picture right away, even mid-refresh.
**Precise:** `VK_PRESENT_MODE_IMMEDIATE_KHR` — no waiting, may tear. Optional.
**Introduced in:** § 1

### MAILBOX
**Plain:** keep only the newest picture waiting; show it at the next refresh.
**Precise:** `VK_PRESENT_MODE_MAILBOX_KHR` — like FIFO with a one-slot queue where a newer
image replaces the waiting one. Uncapped rendering without tearing. Optional.
**Introduced in:** § 1

### command-line argument
**Plain:** a word typed after the program's name when you start it.
**Precise:** `std::env::args()` — an iterator of `String`; index 0 is the program name.
**Introduced in:** § 1

---

## Section 2 — How a GPU runs a million things at once

### invocation
**Plain:** one GPU thread — one run of the shader.
**Precise:** a single execution of a compute shader's `main`, identified by its
`gl_GlobalInvocationID`.
**Introduced in:** § 2

### workgroup
**Plain:** a team of invocations you size yourself; they share fast memory.
**Precise:** a group of `local_size_x × y × z` invocations scheduled on one compute unit,
able to share `shared` memory and synchronise with `barrier()`.
**Introduced in:** § 2

### local size
**Plain:** how many invocations in one workgroup.
**Precise:** `layout(local_size_x = N) in;` in the shader. Limited by
`maxComputeWorkGroupInvocations` (≥ 128 guaranteed).
**Introduced in:** § 2

### dispatch
**Plain:** launching a compute job — the compute version of a draw call.
**Precise:** `cmd_dispatch(x, y, z)`: runs `x·y·z` workgroups of the bound compute pipeline.
**Introduced in:** § 2

### workgroup count
**Plain:** how many teams you launch.
**Precise:** the arguments of `cmd_dispatch`; `ceil(N / local_size)` for N items in 1D.
Limited per axis by `maxComputeWorkGroupCount` (≥ 65,535).
**Introduced in:** § 2

### global invocation ID
**Plain:** each invocation's own number across the whole dispatch.
**Precise:** `gl_GlobalInvocationID = gl_WorkGroupID × local size + gl_LocalInvocationID`.
**Introduced in:** § 2

### subgroup
**Plain:** the squad of invocations the hardware runs in lockstep (usually 32).
**Precise:** a hardware-defined subset of a workgroup executing as one SIMD unit. Vendor
names: warp (NVIDIA), wavefront (AMD), SIMD-group (Apple). Size from
`VkPhysicalDeviceSubgroupProperties`.
**Introduced in:** § 2

### SIMD
**Plain:** one instruction applied to many values at once.
**Precise:** *single instruction, multiple data*. A subgroup is a SIMD unit with one lane
per invocation.
**Introduced in:** § 2

### lockstep
**Plain:** everyone doing the same step at the same time.
**Precise:** all active lanes of a subgroup execute the same instruction together.
**Introduced in:** § 2

### divergence
**Plain:** invocations in one squad disagreeing on a branch — the squad does both.
**Precise:** lanes of one subgroup taking different control-flow paths; the subgroup
executes each path with the other lanes masked off.
**Introduced in:** § 2

### latency hiding
**Plain:** keeping busy with other squads while one waits for memory.
**Precise:** the compute unit switches to a ready subgroup whenever one stalls on a memory
access; needs many resident subgroups.
**Introduced in:** § 2

### occupancy
**Plain:** how many squads a counter can keep ready at once.
**Precise:** resident subgroups per compute unit ÷ the hardware maximum. Limited by
registers and shared memory per workgroup.
**Introduced in:** § 2

### bounds guard
**Plain:** the line that sends extra invocations home.
**Precise:** `if (id >= count) return;` at the top of a compute shader whose invocation
count is rounded up to whole workgroups.
**Introduced in:** § 2

### embarrassingly parallel
**Plain:** a job that splits into independent identical pieces with no coordination.
**Precise:** standard term for workloads with no dependencies between elements, like
updating each particle from its own data.
**Introduced in:** § 2

### compute unit
**Plain:** one "counter" of the GPU that runs several workgroups at once.
**Precise:** AMD's term; NVIDIA: streaming multiprocessor (SM); Apple: GPU core. Holds the
registers and shared memory its resident workgroups use.
**Introduced in:** § 2

### device limits
**Plain:** the numbers a GPU reports about what it can do.
**Precise:** `VkPhysicalDeviceLimits` (from `get_physical_device_properties`), plus
extension structs such as `VkPhysicalDeviceSubgroupProperties` via `…properties2`.
Vulkan guarantees minimums; real devices report more.
**Introduced in:** § 2

---

## Section 3 — Programs that compute instead of draw

### compute shader
**Plain:** a GPU program that computes instead of drawing: no vertices in, no pixels out.
**Precise:** a shader of the compute stage (`.comp`), run by `cmd_dispatch`; declares its
workgroup size with `layout(local_size_x…) in;` and works only through descriptors and
push constants.
**Introduced in:** § 3

### compute pipeline
**Plain:** the GPU object that holds one compute shader, ready to run.
**Precise:** created with `vkCreateComputePipelines` from a `VkComputePipelineCreateInfo`:
one shader stage (with optional specialisation info) and a pipeline layout.
**Introduced in:** § 3

### storage buffer
**Plain:** a buffer shaders can read and write, as big as you like.
**Precise:** descriptor type `STORAGE_BUFFER` (buffer usage `STORAGE_BUFFER`); declared in
GLSL with `buffer`, may end in an unsized array. Contrast: uniform buffers are small and
read-only.
**Introduced in:** § 3

### SSBO
**Plain:** another name for a storage buffer.
**Precise:** *shader storage buffer object* — the OpenGL term, common in tutorials.
**Introduced in:** § 3

### bind point
**Plain:** which kind of pipeline a bind command is for — drawing or computing.
**Precise:** `vk::PipelineBindPoint::GRAPHICS` / `::COMPUTE`. A command buffer keeps the
bound pipeline and descriptor sets separately per bind point.
**Introduced in:** § 3

### specialisation constant
**Plain:** a shader constant filled in by Rust when the pipeline is created.
**Precise:** `layout(constant_id = N) const …` (or `local_size_x_id = N` for the workgroup
size), set through `VkSpecializationInfo` (map entries + data bytes) on the shader stage.
Lets one SPIR-V file serve several configurations.
**Introduced in:** § 3

### readonly / writeonly
**Plain:** promises in the shader that a buffer is only read, or only written.
**Precise:** GLSL memory qualifiers on a `buffer` block; let the compiler optimise and
make intent explicit.
**Introduced in:** § 3

### test buffer
**Plain:** a throwaway buffer used only to check a shader's output.
**Precise:** a host-visible (and host-coherent) storage buffer the CPU maps after the
dispatch. Never used for particle data.
**Introduced in:** § 3

### readback
**Plain:** copying GPU results back to the CPU to look at them.
**Precise:** GPU writes → barrier (shader write → host read) → fence wait → map and read.
Slow; for tests and debugging only.
**Introduced in:** § 3

---

## Section 4 — The particle buffer and its memory layout

### std430
**Plain:** the rule for how a storage buffer's contents are laid out in bytes.
**Precise:** GLSL layout qualifier for storage buffers (from GLSL 4.30): scalars align 4,
`vec2` 8, `vec3`/`vec4` 16 (`vec3` size 12); structs align to their largest member and
are padded to a multiple of it.
**Introduced in:** § 4

### alignment
**Plain:** the multiple of bytes a value must start on.
**Precise:** a value with alignment *n* must sit at an offset divisible by *n*.
**Introduced in:** § 4

### padding
**Plain:** unused bytes left so the next value starts in the right place.
**Precise:** bytes inserted between members (or at a struct's end) to satisfy alignment.
Both Rust and GLSL must agree where it is.
**Introduced in:** § 4

### stride
**Plain:** how far apart two neighbouring array elements are, in bytes.
**Precise:** element size including trailing padding; element `i` starts at `i × stride`.
**Introduced in:** § 4

### repr(C)
**Plain:** "lay this Rust struct out like C would": fields in order.
**Precise:** `#[repr(C)]` — C-compatible layout: declaration order, each field aligned to
its own alignment. Default Rust layout may reorder fields.
**Introduced in:** § 4

### unified memory
**Plain:** one pool of memory shared by the CPU and the GPU.
**Precise:** no separate video memory: every memory type is physically the same RAM
(Apple M-series, integrated GPUs). Device-local and host-visible can be the same type.
**Introduced in:** § 4

### device-local memory
**Plain:** the memory the GPU reads fastest.
**Precise:** `MemoryPropertyFlags::DEVICE_LOCAL`; on a graphics card, its own VRAM
(across from the CPU's RAM on the PCIe bus). `StorageMemory::Gpu`.
**Introduced in:** § 4

### maxStorageBufferRange
**Plain:** the most bytes one storage buffer binding can cover.
**Precise:** `VkPhysicalDeviceLimits::maxStorageBufferRange`; guaranteed ≥ 2²⁷ (128 MiB).
**Introduced in:** § 4

### maxMemoryAllocationSize
**Plain:** the biggest single block of memory the driver will hand out.
**Precise:** `VkPhysicalDeviceMaintenance3Properties::maxMemoryAllocationSize`; guaranteed
≥ 2³⁰ (1 GiB).
**Introduced in:** § 4

### uninitialised memory
**Plain:** memory nobody has written yet — it holds leftovers, not zeros.
**Precise:** contents of a new allocation are undefined; reading them gives arbitrary
values, possibly NaN for floats.
**Introduced in:** § 4

### AoS / SoA
**Plain:** one row per particle (all its fields together) vs one list per field.
**Precise:** *array of structs* vs *struct of arrays*; same data, different memory order,
different access patterns and speed.
**Introduced in:** § 4

---

## Section 5 — Creating particles without touching RAM

### init shader
**Plain:** the compute shader that gives every particle its starting state.
**Precise:** `init.comp`: one invocation per particle, writes every field of its own slot;
run once at setup and again on re-initialisation.
**Introduced in:** § 5

### hash function
**Plain:** a number scrambler: similar inputs give unrelated outputs.
**Precise:** a function mapping an input to a fixed-size output with good bit mixing; used
on the GPU as a stateless source of pseudo-random numbers.
**Introduced in:** § 5

### PCG hash
**Plain:** the small, fast number scrambler this project uses.
**Precise:** a hash from the *permuted congruential generator* family: a linear
congruential step (`v × a + c`) followed by a data-dependent bit permutation.
**Introduced in:** § 5

### seed
**Plain:** an extra number mixed in so the whole result changes.
**Precise:** a value XORed into every hash input (push constant); new seed → new cloud.
**Introduced in:** § 5

### deterministic
**Plain:** same input, same output, every time.
**Precise:** no hidden state; the init shader's output depends only on id, seed, shape and
scale — so a test buffer reproduces exactly what the real buffer gets.
**Introduced in:** § 5

### uniform distribution
**Plain:** every place in the shape equally likely — no clumps, no gaps.
**Precise:** probability proportional to volume; checked by the share of points in a
sub-region (inner half: 1/8).
**Introduced in:** § 5

### cube-root radius
**Plain:** the correction that stops a filled sphere clumping in the middle.
**Precise:** `r = cbrt(u)`, `u` uniform in [0, 1): volume grows with r³, so r must grow
with u^(1/3) for each shell to get points in proportion to its volume.
**Introduced in:** § 5

### rejection sampling
**Plain:** throw darts in the box, keep the ones that land in the shape, retry the rest.
**Precise:** sampling a region by drawing from an enclosing one and discarding misses;
variable iteration count → divergence on a GPU.
**Introduced in:** § 5

### include directive
**Plain:** "paste that file in here" inside a shader.
**Precise:** `#include "file"`, enabled in GLSL by
`#extension GL_GOOGLE_include_directive : require` (supported by `glslc`/glslang).
**Introduced in:** § 5

### re-initialisation
**Plain:** rebuilding every particle from scratch (e.g. switching shape).
**Precise:** re-running the init shader on the same buffer; overwrites every field.
**Introduced in:** § 5

---

## Section 6 — Drawing a million points

### vertex pulling
**Plain:** the vertex shader fetches its own data by number instead of being handed it.
**Precise:** reading per-vertex data from a storage buffer indexed by `gl_VertexIndex`,
with no vertex buffers or attributes bound (attributeless rendering).
**Introduced in:** § 6

### gl_VertexIndex
**Plain:** "which vertex am I" inside a draw.
**Precise:** built-in vertex-shader input; for a non-indexed draw, `first_vertex + i` for
the i-th vertex.
**Introduced in:** § 6

### point list
**Plain:** draw every vertex as its own dot.
**Precise:** `vk::PrimitiveTopology::POINT_LIST`; each vertex is one point primitive.
**Introduced in:** § 6

### gl_PointSize
**Plain:** how many pixels wide each dot is.
**Precise:** built-in vertex-shader output; required when drawing point lists; clamped to
the device's `pointSizeRange`.
**Introduced in:** § 6

### non-indexed draw
**Plain:** "draw vertices 0 to N−1 in order" — no index buffer.
**Precise:** `cmd_draw(vertex_count, instance_count, first_vertex, first_instance)`.
**Introduced in:** § 6

### overdraw
**Plain:** drawing the same pixel several times in one frame.
**Precise:** multiple primitives covering one pixel; the hidden ones cost work and add
nothing visible.
**Introduced in:** § 6

---

## Section 7 — Handing the buffer from compute to graphics

### execution dependency
**Plain:** "don't start this until that has finished".
**Precise:** an ordering between a source and destination synchronisation scope, set by
stage masks; moves no data.
**Introduced in:** § 7

### memory dependency
**Plain:** wait *and* make the written data reach the reader.
**Precise:** an execution dependency plus availability of the source accesses' writes and
visibility to the destination accesses; set by access masks.
**Introduced in:** § 7

### available
**Plain:** pushed out of the writer's private caches so others can reach it.
**Precise:** writes in the source access scope made available to the memory domain;
chosen by `srcAccessMask`.
**Introduced in:** § 7

### visible
**Plain:** the reader sees the fresh data, not an old cached copy.
**Precise:** available data made visible to the destination access scope (reader caches
invalidated); chosen by `dstAccessMask`.
**Introduced in:** § 7

### pipeline stage
**Plain:** one station of the GPU's factory line.
**Precise:** `vk::PipelineStageFlags` — `COMPUTE_SHADER`, `VERTEX_SHADER`,
`FRAGMENT_SHADER`, `HOST`, `TOP_OF_PIPE`, `BOTTOM_OF_PIPE`, `ALL_COMMANDS`, …
**Introduced in:** § 7

### access mask
**Plain:** what kind of memory use happens at a stage.
**Precise:** `vk::AccessFlags` — `SHADER_WRITE`, `SHADER_READ`, `HOST_READ`,
`MEMORY_READ`, …; OR-ed bit flags.
**Introduced in:** § 7

### synchronisation scope
**Plain:** the "before" side and the "after" side of a barrier.
**Precise:** source scope (earlier commands in submission order, at `srcStageMask` /
`srcAccessMask`) and destination scope (later commands, at `dstStageMask` /
`dstAccessMask`). The source scope includes earlier submissions on the same queue.
**Introduced in:** § 7

### hazard
**Plain:** two uses of the same memory whose order matters but isn't guaranteed.
**Precise:** an unsynchronised pair of accesses where at least one writes; reported by
synchronisation validation as `SYNC-HAZARD-…`.
**Introduced in:** § 7

### RAW / WAR / WAW
**Plain:** read-after-write, write-after-read, write-after-write.
**Precise:** RAW and WAW need a memory dependency; WAR needs only an execution dependency.
**Introduced in:** § 7

### global memory barrier
**Plain:** a barrier for all memory at once.
**Precise:** `VkMemoryBarrier` in `vkCmdPipelineBarrier`.
**Introduced in:** § 7

### buffer memory barrier
**Plain:** a barrier that names one buffer (and a range of it).
**Precise:** `VkBufferMemoryBarrier`; also carries queue-family ownership transfers.
**Introduced in:** § 7

### sharing mode
**Plain:** whether a buffer belongs to one queue family at a time or to several.
**Precise:** `vk::SharingMode::EXCLUSIVE` (ownership transfers needed between families)
or `CONCURRENT` (listed families may use it at once).
**Introduced in:** § 7

### queue family ownership transfer
**Plain:** handing an exclusive buffer from one queue family to another.
**Precise:** a release barrier on the source family's queue and a matching acquire barrier
on the destination family's queue (same families, same range), ordered by a semaphore.
**Introduced in:** § 7

### release / acquire barrier
**Plain:** "I'm done with it" on one queue, "I'm taking it" on the other.
**Precise:** the two halves of an ownership transfer — the subject's "memory acquire and
release" in Vulkan form.
**Introduced in:** § 7

### async compute
**Plain:** running compute on a separate queue so it can overlap drawing.
**Precise:** submitting compute work to a (usually compute-only) queue family; needs
semaphores and ownership transfers (or concurrent sharing).
**Introduced in:** § 7

### synchronisation validation
**Plain:** a checker that spots races between GPU commands.
**Precise:** Khronos validation layer feature
(`VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT`) that reports hazards.
**Introduced in:** § 7

### synchronization2
**Plain:** a newer, tidier way to write barriers.
**Precise:** `VK_KHR_synchronization2` / Vulkan 1.3 core: `vkCmdPipelineBarrier2` with
per-barrier stage masks. Same concepts.
**Introduced in:** § 7
