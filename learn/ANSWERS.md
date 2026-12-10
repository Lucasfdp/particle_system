# Answers — particle_system

Read after attempting. Answers explain the reasoning, not just the fact.

## Section 1

**A-1.1** Any two of: (a) the validation layer is on — it inspects every Vulkan call,
which costs CPU time per call; (b) Rust code is barely optimised (`opt-level = 0`): no
inlining, every iterator and bounds check kept; (c) overflow checks and
`debug_assertions` code run. All three slow the program for reasons that have nothing
to do with the GPU work you're trying to measure.

**A-1.2** `FIFO`: **60 fps** — the GPU finishes in 4 ms and then waits for the next
refresh; the title measures the screen. `IMMEDIATE`: about **250 fps** (1000 / 4) — the
GPU's real speed. With `IMMEDIATE` you may see **tearing**: a horizontal line where the
top part of the screen shows one frame and the bottom part the next, most visible when
things move quickly sideways.

**A-1.3** 250 fps = 4 ms per frame → 8 ms → **125 fps** (−125). 50 fps = 20 ms →
24 ms → **≈ 42 fps** (−8). Same cost, wildly different-looking drops. fps is the inverse
of time, so equal savings or costs look huge at high fps and tiny at low fps. Compare
milliseconds; convert to fps only to check the subject's targets (60 fps = 16.7 ms,
20 fps = 50 ms).

**A-1.4** **Vsync/uncapped → engine setting**: it's about the swapchain, which belongs
to the engine, and every app will want the same choice (ft_vox, ft_newton).
**Particle count → app**: only particle_system knows what a particle is; the engine
just creates buffers of whatever size the app asks for.

**A-1.5** Print a usage line (`usage: particle_system [count]  e.g. 1000000, 500k, 3m`)
to stderr and exit with a non-zero code, without opening a window. Checking first means
the error is clear and immediate, and no GPU resource is ever created with a nonsense
size: `0` would make zero-sized buffers (invalid in Vulkan — a validation error, or
undefined behaviour without validation), and an unchecked parse failure would panic
mid-setup with a less helpful message, possibly after creating half the Vulkan objects.

## Section 2

**A-2.1** **invocation** (one thread — the hardware runs one per lane) < **subgroup**
(fixed by the hardware: 32 on your Mac; you don't choose it) < **workgroup** (you choose
it in the shader: `local_size_x`) < **dispatch** (you choose the workgroup count when you
record `cmd_dispatch`). The dispatch is the whole job.

**A-2.2** `ceil(3,000,000 / 128)` = **23,438 workgroups** (23,437.5 rounded up).
Total invocations: 23,438 × 128 = **3,000,064**, so **64** are extra. They must hit the
bounds guard — `if (id >= count) return;` — as the first thing they do, before reading or
writing the particle buffer, otherwise they read and write past its end.

**A-2.3** **Shader B is faster.** In A, every subgroup of 32 contains 16 even and 16 odd
invocations, so every subgroup runs *both* paths one after the other (lanes switched off
in turn): the expensive path runs for every subgroup, with half the lanes idle.
In B, all 32 invocations of a subgroup belong to the same workgroup, so they all take the
same branch: no divergence, half the subgroups run only the expensive path, half only the
cheap one. On the expensive path, A spends roughly **twice** the time B does (every
subgroup pays it, instead of half of them).

**A-2.4** Anything from **1 to 1,000,000** (in practice, a small number, far below a
million). Each invocation reads the value, adds one in a register, writes it back; many
read the same old value at the same moment and their writes overwrite each other —
the classic lost update you know from C threads. A mutex doesn't work because waiting
means blocking: a blocked invocation stalls its whole subgroup in lockstep, and the
invocation holding the lock may be in a subgroup that can't run until the waiting one
finishes → deadlock (the GPU hangs or the driver kills it as *device lost*). The GPU
answer is an **atomic** operation (`atomicAdd`) — one indivisible read-add-write done by
the memory system — or, better, a design where invocations don't share the value at all
(§ 19).

**A-2.5** **Slower.** With one invocation per lane, there are no spare subgroups: when a
subgroup waits hundreds of cycles for memory, nothing else is ready, and the lanes sit
idle. With one invocation per particle, each compute unit has many subgroups queued and
switches to a ready one whenever another waits — memory waits are hidden. (A modest
loop — a few particles per invocation — can sometimes help by reusing setup work, but
only while enough subgroups remain to hide latency. § 13 measures this.)

## Section 3

**A-3.1** Any three of: vertex input (vertex layout / vertex buffers), the rasteriser
(and topology, culling, polygon mode), the fragment stage, colour/depth attachments
(the images it draws into), blending, depth testing, viewport/scissor. A compute
pipeline has one shader stage and a layout, nothing else. Inputs arrive only through
**push constants** (small values handed in with the command) and **descriptors**
(buffers/images it reads — and can write). Its own invocation ID is the only thing
given for free.

**A-3.2** It's invalid: `cmd_dispatch` must not be recorded inside a rendering (render
pass) instance — the validation layer reports it at the dispatch; without validation
the behaviour is undefined. Record the dispatch **before** `cmd_begin_rendering` (or
after `cmd_end_rendering`), in the same command buffer if you like.

**A-3.3** Rust dispatches `ceil(1,000,000 / 256)` = 3,907 workgroups, but each runs only
128 invocations: 3,907 × 128 = **500,096 invocations**, with IDs 0 … 500,095. All of
them pass the guard (`id < 1,000,000`), so **values 0 … 500,095 are written and
500,096 … 999,999 never are** (they keep whatever was there — zeros for a new buffer).
Nothing warns you: both numbers are legal. The checkpoint avoids it with a
**specialisation constant**: the shader's local size is filled in from `LOCAL_SIZE` when
the pipeline is created, so Rust and the shader can't disagree.

**A-3.4** Any two, with how to tell:
- **Read before the GPU finished** (no fence wait): submit returns immediately. Symptom
  may vary run to run (sometimes partly filled). Check the code waits on the fence first.
- **Writes not made visible to the host** (missing compute → host barrier, or memory
  that isn't `HOST_COHERENT` without an invalidate). Often works on one machine and not
  another. Validation's synchronisation checks can flag it.
- **Zero workgroups dispatched / `count` pushed as 0** (wrong push-constant bytes or
  offset): every invocation fails the guard. Print the dispatch size and the pushed count.
- **Descriptor points at a different buffer** than the one read back. Check the
  descriptor write's buffer handle.
- **Bound at the wrong bind point** — but this one gives a validation error at the dispatch.
Consistent zeros with no validation errors → suspect the count or the descriptor;
timing-dependent results → suspect synchronisation.

**A-3.5** At **pipeline creation** (`create_compute_pipelines`): that's the first moment
the shader (which uses a push-constant block in the compute stage) meets the layout
(whose only push-constant range is for the vertex stage). `glslc` compiles the shader on
its own and never sees the layout, so compilation succeeds. The validation layer reports
that the shader's push-constant block isn't covered by a range for `COMPUTE`.
`cmd_push_constants` with `COMPUTE` would also be flagged later, but creation fails first.

## Section 4

**A-4.1** Size **32**, stride **32**. `a` at 0–11; **bytes 12–15 unused** because `b`
is a `vec3`, which must start on a multiple of 16; `b` at 16–27; **bytes 28–31 unused**
because a struct's size is rounded up to its alignment (16, from the `vec3`s), so the
next array element starts on a multiple of 16. 24 bytes of data, 8 of padding.

**A-4.2** Put each 4-byte field in the gap after a `vec3`:
```glsl
struct Particle {
    vec3  position;  // 0
    uint  colour;    // 12
    vec3  velocity;  // 16
    float mass;      // 28
};                   // 32, no padding
```
(`colour` and `mass` can swap places — any 4-byte scalar fits either gap.)

**A-4.3** The buffer is **24,000 bytes**. The shader reads particle `i` at `i × 32`, so a
whole particle fits while `i × 32 + 32 ≤ 24,000` → **particles 0 … 749** are complete.
Particles 750 … 999 (a quarter) lie partly or wholly **past the end of the buffer**:
out-of-bounds reads and writes. Depending on the driver: garbage values, writes into
someone else's memory, nothing at all, or a lost device. Validation doesn't see it —
the shader indexes freely; GPU-assisted validation or robust buffer access can catch it.

**A-4.4** 5,000,000 × 32 = 160,000,000 bytes ≈ 152.6 MiB > 128 MiB. The program should
**refuse before creating anything**: print that 5M particles need 152.6 MiB but this GPU
allows 128 MiB per storage buffer (≈ 4.19M particles), and exit with an error (or offer
the maximum). Without the check, the descriptor write with a range above the limit is a
validation error, and without validation the shader may only see part of the buffer — the
particles past 128 MiB would be undefined.

**A-4.5** On a PC the graphics card has its own memory chips right next to the GPU, on a
very wide private connection. System RAM is on the other side of the PCIe bus, which is
much narrower and slower — a GPU reading across it can be 10–20× slower. So device-local
memory is the GPU's "own" fast memory. On the M2, CPU and GPU share **one** pool of memory
(unified memory): there is no separate card memory and no bus between them, so
device-local and host-visible are physically the same memory and the gap mostly vanishes.
(It's not about flushing — that's visibility, § 3's barrier.)

## Section 5

**A-5.1** C's `rand()` keeps **hidden shared state** that changes on every call; a million
invocations calling it at once would all read and write that one state — the § 2 race —
and serialising them would destroy the parallelism. The init shader uses a **hash
function** (PCG) on the invocation's own id (mixed with a seed). It works because it is
(1) **stateless/deterministic** — the output depends only on the input, so nothing is
shared and nobody waits — and (2) **well scrambled** — neighbouring inputs (517, 518)
give unrelated outputs, so the results look random.

**A-5.2** A bright, dense clump in the centre that thins out towards the edge. With
`r = u`, half the points have `r < 0.5`, so **about half** the points sit in the inner
half of the radius — which holds only **1/8** of the volume. That inner region is about
4× too dense.

**A-5.3** Every invocation hashes the same input, so all get the same three numbers and
compute the **same position**: a million particles stacked on one single point (it looks
like one dot, or nothing at all).

**A-5.4** A new buffer holds **leftovers**, not zeros (§ 4). If `life` and `age` aren't
written, they hold arbitrary bits — possibly NaN. When § 20 starts using them (or
anything reads the whole struct), those garbage values would make particles die at
random or poison calculations. Writing every field is what makes the buffer's contents
fully defined.

**A-5.5** A sphere fills π/6 ≈ **52 %** of the cube around it, so about **48 %** of first
tries fail. Lanes in a subgroup run in lockstep (§ 2): the subgroup keeps looping until
its *unluckiest* lane finds a point inside, and lanes that succeeded early sit idle
(masked off) through every extra round. The direct formula takes the same fixed steps
for every lane: no loop, no divergence, no waiting for the slowest.

## Section 6

**A-6.1** Nothing is bound as a vertex buffer: the draw is `cmd_draw(count, 1, 0, 0)` with
no vertex input at all. The vertex shader's built-in `gl_VertexIndex` is 517 for vertex
517, and it uses it as an index into the particle storage buffer:
`particles.p[gl_VertexIndex].position` — it **pulls** its own data, the same way a compute
invocation uses its id.

**A-6.2** With a point list, Vulkan requires the last vertex stage to write
`gl_PointSize`; without it the point size is undefined. The **validation layer** reports
it (when running the debug build). What you see depends on the driver: nothing at all,
1-pixel points by luck, or oversized points.

**A-6.3** It reads `particles.p[1500000]`, which is **past the end** of the buffer (only
0 … 999,999 exist) — the § 4 out-of-bounds problem in the vertex shader. Undefined:
garbage positions (stray points scattered anywhere, or none), or a lost device. Nothing
warns you unless robust buffer access / GPU-assisted validation is on.

**A-6.4** As a vertex buffer it needs: the buffer created with `VERTEX_BUFFER` usage too,
and a vertex input description in the pipeline (binding with stride 32, an attribute for
position at offset 0 with format `R32G32B32_SFLOAT`) — a second copy of the layout that
must match `particle.glsl`. Pulling needs neither: the shader includes the one struct
definition and reads whatever fields it wants (e.g. velocity or age later for colour),
from any particle. One layout, one source of truth.

**A-6.5** Disc area ≈ π × 200² ≈ 125,700 pixels; 1,000,000 ÷ 125,700 ≈ **8 points per
pixel** on average (more in the middle, where the sphere is thickest). The GPU runs the
vertex shader for all million points and the fragment work for every point that lands on
screen, but you see at most one per pixel (with the depth test, the nearest): roughly
**7 of every 8 points' pixel work is wasted** — overdraw, § 14's topic.

## Section 7

**A-7.1** (1) **Execution dependency** — later work doesn't start a given stage until
earlier work has finished a given stage: carried by `srcStageMask` and `dstStageMask`.
(2) **Memory dependency** — the earlier writes are made *available* (out of the writer's
caches) and then *visible* (the reader sees fresh data, not stale cached copies): carried
by `srcAccessMask` (what to make available) and `dstAccessMask` (to which accesses to make
it visible). For a buffer/image barrier, the `buffer`/`image` and range say *which* memory.

**A-7.2** The destination scope now starts at the fragment shader, so the **vertex
shader** of the draw — the stage that actually reads the particles — isn't made to wait.
It can run while the compute shader is still writing, and its reads aren't guaranteed to
see the new data: some particles drawn at last frame's position or half-updated, flicker
or a slight lag. On the M2 you'd probably **not** see it every frame (or at all): the timing
rarely lines up and unified memory hides cache problems. **Synchronisation validation**
catches it (a read-after-write hazard naming the draw and the dispatch).

**A-7.3** (a) **RAW** (read-after-write) → **memory** dependency: the reader must see the
writes. (b) **WAR** (write-after-read) → **execution** dependency is enough: the writer
must wait until the reader is done, but no data needs carrying (reads don't produce any).
(c) **WAW** (write-after-write) → **memory** dependency: the second pass's writes must land
after the first's, and if it also reads them (as a "move" pass does) it's RAW too.

**A-7.4** One queue: the release/acquire is the **pipeline barrier between the compute
dispatch and the draw** — `COMPUTE_SHADER / SHADER_WRITE → VERTEX_SHADER / SHADER_READ` on
the particle buffer. It *releases* the compute shader's writes (made available) and
*acquires* them for the vertex shader (made visible and ordered), in one command, because
both sides are on the same queue (`QUEUE_FAMILY_IGNORED`). Show it in the code and the
sync-validation run. With a separate compute queue (and `EXCLUSIVE` sharing): an explicit
**queue family ownership transfer** — a **release** buffer barrier on the compute queue
(src family = compute, dst family = graphics), a **semaphore** signalled by that
submission and waited on by the graphics submission, then the matching **acquire** buffer
barrier on the graphics queue before the draw — and the reverse each frame before compute
writes again. (Or `CONCURRENT` sharing, which avoids transfers at some cost.) Same idea as
OpenCL's acquire/release of an OpenGL buffer.

**A-7.5** **Correct**, but **slow**: every barrier makes *all* later work wait for *all*
earlier work and flushes/invalidates every cache, so nothing can overlap — the GPU drains
and refills at each barrier (a full pipeline stall). It matters here because the subject
grades **performance** (1M at 60 fps, 3M at 20 fps) and this project's goal includes
running on weaker GPUs: needless stalls eat directly into those budgets. It also hides
*which* dependency is really needed, so it teaches nothing and can't be defended.

**A-7.6** (1) **Timing luck**: the compute pass usually finishes before the vertex shader
would start anyway, so the race rarely happens. (2) **Unified memory / forgiving caches**:
on the M2, CPU and GPU (and GPU units) share memory and the driver may flush more than
asked, so missing availability/visibility steps don't show. Plus: MoltenVK translates to
Metal, which tracks some hazards automatically. Undefined behaviour that happens to work
is still undefined — another GPU or driver can break it. The proof: the Khronos
**synchronisation validation** layer, which reports the RAW hazard regardless of timing.
