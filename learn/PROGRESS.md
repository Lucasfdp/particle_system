# Progress

**Current section:** 7
**Last session:** 2026-11-24

## Sections

| # | Status | Gate | Date | ES synced | Notes |
|---|---|---|---|---|---|
| 1 | done | passed after misses (Q-1.2: 4 ms = 250 fps, *higher* — ms and fps move opposite ways; Q-1.3: 250 fps = 4 ms not 0.4, gave ms not fps — fresh variant (5 ms → 200 fps, +5 ms → 100 fps) passed; Q-1.5: 0 isn't just 'no particles' — a zero-sized Vulkan buffer is invalid, so check before the GPU) — checkpoint code by Claude (engine: PresentPreference Vsync/Uncapped in WindowConfig, choose_present_mode picks IMMEDIATE → MAILBOX → FIFO from what's offered, kept for resize; app: count.rs parser, title with count/fps/ms, Esc) — 125 tests, clippy/fmt clean; walkthrough given after owner asked for the information first (do this every time: walk through, *then* ask); explain-back passed with misses (stored `present` = the app's preference kept for resize rebuilds, not device specs; fresh variant: default on rebuild → silently capped to 60 after a resize — owner thought validation would catch it: it can't, FIFO is valid, it's a logic bug); verified on Mac (0 → message window, lots → random count, --vsync → 60, uncapped resize: brief dip then back up) | 2026-11-24 | no | Owner's scope: fun parser (pi, 42, lots, max, googol, 1e6, 2^20, 1.5m); `0` opens an empty window saying "Well..... This is what you asked for" — no particle buffer is ever created for 0 |
| 2 | done | passed after misses (Q-2.1: subgroup size is the hardware's, no partial workgroups — count rounds up; Q-2.2: didn't compute, thought extras aren't dispatched and the guard makes groups whole — re-taught with 10 items / size 4, fresh variant (2M / 64 = 31,250, 0 idle) passed; Q-2.3: gave 'no wasted lanes' — it's divergence inside a subgroup; fresh variants: `< 32` (said diverges — no, line between squads), `< 16` (said both — only A), `< 48` (only B) passed; Q-2.4 precision: result 1…1M, fix = atomics; Q-2.5 precision: waiting on memory) — checkpoint code by Claude (engine: GpuInfo compute limits + subgroup size via properties2, queue family must also COMPUTE, compute.rs DispatchSize::for_items; app: startup compute report + warnings) — 129 tests, clippy/fmt clean; walkthrough given first; explain-back passed with misses (Q1: one *queue family* for all three → one queue, barriers only, no release/acquire between families — said 'device'; Q2: question was misleading (96 warns on nothing on the Mac; on 64-wide AMD it does) — fresh variant 16 @ 3M: got subgroup warning, missed 187,500 > 65,535 workgroups — 'always do the division'; follow-up (smallest multiple of 32 for 3M: 3M / 65,535 = 45.8 → 64) passed; Q3 precision: invocations = groups × size can pass u32::MAX); verified on Mac (Apple M2, Vulkan 1.2.357, family 0 does all three, 1024 invocations, 1,073,741,824 workgroups per axis — far above the 65,535 guarantee, 32 KB shared, subgroup 32; 3,907 groups / 192 idle). Nitpick fixed after: invocations printed with commas | 2026-11-24 | no | |
| 3 | done | passed with precisions (Q-3.3: which values — 0…500,095 written, the rest never; nothing warns; Q-3.4: gave fence + zero workgroups, missing writes-not-visible (no compute→host barrier) and wrong descriptor; telling apart: timing-dependent = sync, consistent zeros = count/descriptor) — checkpoint code by Claude (build.rs compiles .comp; fill_test.comp + committed spv; engine compute.rs ComputePipeline (set layout → pipeline layout → pipeline, spec constant 0 = local size, own pool/set), ComputeShader/StorageMemory/ComputeId/StorageId, Gfx::create_compute/create_storage/bind_storage/dispatch_once/read_storage, compute→host barrier, run_compute_test; app --compute-test) — 130 tests, clippy/fmt clean; verified in Claude's workspace on software Vulkan (llvmpipe, validation on): OK for 1M / 1000 / 1,048,576 / 0, no validation errors; walkthrough given first; explain-back passed with misses (Q1: unsure what breaks → dispatch finds no set on the COMPUTE shelf: validation error at the dispatch; fresh variant (graphics bind between two dispatches) — said unbound, re-taught as two shelves/hooks, then B-replaces-A passed (precision: B is *bound*, nothing is rebuilt; A still exists); Q2: thought the barrier converts — re-taught as fence = cook finished, barrier = plates carried out of the kitchen (caches → memory the CPU reads); fresh variant (no barrier, passes on M2) passed — precision: still undefined, a works-on-my-machine bug; Q3 passed, + device-local is fastest for the GPU); verified on Mac (M2: --compute-test OK for 1M and 1000) | 2026-11-30 | no | Pre-existing validation *performance* warning from the inherited text pipeline (vertex attributes 2, 3 not consumed) → § 15 audit |
| 4 | done | passed after going through the idea together (owner's request: own summary first — layout right; adjusted: alignment is std430's rule for shaders, not a VRAM thing; struct isn't smaller, it's fuller (32 either way, gaps used); second job = Rust ↔ GLSL byte agreement; also worked out the bad order = 48 B). Q-4.1–4.4 passed (precisions: trailing pad is for the next element; complete particles 0–749; 5M = 152.6 MiB > 128 MiB → refuse first); Q-4.5 missed again as flushing (same as diagnostic Q6) — re-taught as distance (desk vs warehouse across PCIe) vs visibility (§ 3 barrier); fresh variant passed (precision: more barriers don't help B — distance, not visibility) — checkpoint code by Claude (engine: GpuInfo max_storage_buffer_range + max_memory_allocation_size via Maintenance3 in one properties2 chain, engine-side guards in create_storage/bind_compute, RunError::app; app: particle.rs ParticleLayout repr(C) + offset tests + GLSL-copy test, shaders/particle.glsl, buffer_bytes/TooBig, create_particle_buffer (Gpu memory, none for 0)) — 136 tests, clippy/fmt clean; verified in Claude's workspace on llvmpipe (validation on): 3m → 91.6 MiB, 0 → no buffer, max → refused (llvmpipe reports exactly the guaranteed 128 MiB: real Q-4.4); walkthrough given first; explain-back passed with precisions (Q1: had size 28, added velocity → 12 in Rust vs 16 in GLSL; Q2: smaller limit = guarantees both, max count is a by-product; Q3 badly worded by Claude — answered, then clearer defence variant passed: DEVICE_LOCAL only / read_storage refuses Gpu / ParticleLayout never built); verified on Mac (cargo test, make run N=3m, N=0) | 2026-12-01 | no | |
| 5 | done | passed with precisions (Q-5.2 without maths by choice: ≈ half in the inner half; Q-5.4: first reason off — the fields already exist since § 4, the reason is leftovers; asked *how* leftovers poison → explained (NaN spreads through every sum and makes comparisons false: age += dt stays NaN, `age > life` never true → never dies); Q-5.5 asked for a picture of the direct formula → explained as three fixed moves (latitude ring, spot on the ring, depth inwards), every lane done together) — checkpoint code by Claude (app build.rs with `-I shaders`; shaders/init.comp (PCG, sphere with cube root, cube, every field written); init.rs Shape/push block/run_init/next_seed/check_cloud/run_init_test; main.rs Mode enum, init at setup, Tab = switch shape, R = new cloud, --init-test; Makefile: app shaders in `spv`, `init-test` target — sent as a file, Makefile is protected) — 144 tests, clippy/fmt clean; verified in Claude's workspace on llvmpipe (validation on): init test sphere 12.46 %, cube 12.73 % inner, 0 outside, 0 unwritten; `1m` starts clean; walkthrough given first; explain-back passed with precisions (Q1: the test buffer isn't particles — same deterministic shader, so its output stands in for the real buffer's; Q2: new seed → new hash input `id ^ seed` for every particle; Q3 ✓ — same push value for every lane vs. the loop's per-lane iteration count); verified on Mac (M2: init test identical numbers to llvmpipe — deterministic hash; `make run N=1m` → 1M sphere, buffer limit 4096 MiB; owner: Tab/R fine). init.comp.spv stale warning on Mac = Claude's compiler ≠ glslc → owner runs `make spv` | 2026-12-01 | no | |
| 6 | done | passed after re-explanations (Q-6.2 precision: gl_PointSize is written in the shader, the device only sets the range; Q-6.3 ✓ — past the end, not repeated data; Q-6.4: named the benefit vaguely → re-taught (VERTEX_BUFFER usage + vertex-input description = a second copy of the layout), fresh variant passed; Q-6.5: lost on the area maths → re-taught as marbles on a chessboard; owner asked for no-calculation questions (override); then had overdraw backwards (thought it was the fix) → corrected: overdraw *is* the waste; a/b check passed) — checkpoint code by Claude (engine: pipeline VertexSource Mesh/Pulled, points.rs PointsPipeline (own set 2 layout, compatible layout via ShaderInputs::layout_with_set_2), frames.rs PointsDraw + record_points (before meshes/text), Gfx::create_points, Frame::draw_points, PointsId; dispatch_once barrier widened to SHADER_READ at vertex + compute stages; app: shaders/points.vert (pulls by gl_VertexIndex, gl_PointSize 1) + points.frag (white), orbit camera (drag/wheel/C)) — 144 tests, clippy/fmt clean; verified in Claude's workspace on llvmpipe (validation on, screenshot: 200k-point white sphere, no validation errors); walkthrough given first; explain-back passed after re-explanations (Q1 lost on compatible layouts → re-taught as power strips: same-shaped sockets 0–1 keep the camera plugged in; fresh variant passed (different socket 0 → rebind or validation complains); Q2 ✓; Q3 thought the compute shader draws → corrected: compute writes, vertex reads and draws; set 2 for COMPUTE only → fails at pipeline creation; fresh variant passed); verified on Mac (owner: make run N=1m + debug all good) | 2026-12-05 | no | |
| 7 | not written | — | | no | |
| 8 | not written | — | | no | |
| 9 | not written | — | | no | |
| 10 | not written | — | | no | |
| 11 | not written | — | | no | |
| 12 | not written | — | | no | |
| 13 | not written | — | | no | |
| 14 | not written | — | | no | |
| 15 | not written | — | | no | |
| 16 | not written | — | | no | |
| 17 | not written | — | | no | |
| 18 | not written | — | | no | |
| 19 | not written | — | | no | |
| 20 | not written | — | | no | |
| 21 | not written | — | | no | |

## Prerequisite audit (2026-11-24)
- Known from scop: Vulkan setup, swapchain, frame loop, fences/semaphores, image
  barriers, pipelines, buffers + staging, descriptors, storage buffer (instancing),
  FPS counter, orbit camera, engine/app split.
- Known from C: threads, data races, mutexes.
- Diagnostic (9 questions):
  - Q1 dispatch sizing — no idea → § 2 full.
  - Q2 shared counter — race spotted; fix given as mutex (wrong on GPU) → §§ 2, 19.
  - Q3 no barrier between compute and draw — right that the draw can start early;
    missed that a barrier also makes the writes *visible* (caches) → § 7 (T3).
  - Q4 two frames in flight, one buffer — right (mixed/flickering frames) → § 8.
  - Q5 std430 size of two vec3 — no idea → § 4.
  - Q6 device-local vs host-visible — framed as flushing; it's where the memory
    physically sits (VRAM vs system RAM across the bus); unified memory point right → §§ 4, 16.
  - Q7 gravity singularity — no idea → § 9.
  - Q8 60 fps cap — right (FIFO, screen refresh) → § 1 at T0/T1.
  - Q9 cursor → 3D — depth needed (right), missed undoing the camera → § 10.
- Maths depth: T1 by owner's standing choice.

## Overrides
- 2026-12-05: gate questions without calculations from now on (owner: "can you not give me the question in a way that I don't need to do any calculations?") — reason through pictures and comparisons; numbers only as given facts.
- 2026-11-24: method override carried over from scop — Claude writes checkpoint code
  after each gate, owner explains it back (DECISIONS.md).
- 2026-11-24: Spanish mirror paused (owner's choice, as in scop); `learn_es/` has the
  required files only, sections caught up in batches.
- 2026-11-24: optimisation added as an explicit goal (owner) → Phase 4 (§§ 12–16).

## Review queue

| Question | Source | Clean recalls | Next due |
|---|---|---|---|
| Compatible layouts: sets bound with one layout stay valid for another if every set up to it (and the push range) is identical — power-strip sockets — fresh variant | § 6 explain-back | 0 | after § 8 |
| Roles: compute shaders write the particle buffer, the vertex shader reads it to draw — fresh variant | § 6 explain-back | 0 | after § 8 |
| Overdraw = the waste (hidden points still processed), not the fix — fresh variant | § 6 | 0 | after § 8 |
| Device-local = *distance* (on-card VRAM vs RAM across PCIe), not visibility/flushing (that's barriers); unified memory = same physical memory — fresh variant (missed twice: diagnostic Q6, Q-4.5) | § 4 | 0 | after § 5 |
| Bind points are separate shelves: binding at GRAPHICS never unbinds COMPUTE; a bind only replaces its own shelf — fresh variant | § 3 explain-back | 0 | after § 5 |
| Fence = GPU finished; barrier = writes made visible (caches → memory); no barrier = undefined even if it works on unified memory — fresh variant | § 3 explain-back | 0 | after § 5 |
| Divergence = a branch line falling *inside* a subgroup (lanes of one squad disagree); different squads on different paths is free — fresh variant | § 2 | 0 | after § 4 |
| Extras: all invocations of the last group run; guard sends ids ≥ count home before touching the buffer — fresh variant | § 2 | 0 | after § 4 |
| Workgroup-count limit: always divide count ÷ local size and compare with 65,535 (e.g. 3M at 16 → 187,500, too many) — fresh variant | § 2 explain-back | 0 | after § 4 |
| fps ↔ ms: 1000 ÷ fps; same added ms costs far more fps at high fps — fresh numeric variant | § 1 | 0 | after § 3 |
| Validation catches *invalid* Vulkan use, not wrong-but-valid choices (FIFO after resize = silent logic bug) — fresh variant | § 1 explain-back | 0 | after § 3 |
| Zero-sized Vulkan buffer is invalid → handle 0 in the app, never create the buffer — fresh variant | § 1 | 0 | after § 3 |

## Open threads
- Engine copied from scop on 2026-11-24 (scop's engine at § 25). Not yet a git repo — owner to `git init` and commit.
- **Engine coupling found:** engine unit tests read `../resources/*.obj` (scop's files). Copied `resources/42.obj`, `teapot.obj` and `resources/test/` here so `cargo test` passes (112 tests, clippy clean, 2026-11-24). Fix properly in § 21: engine test fixtures inside `engine/`.
- Creativity extras: choose after § 17.
- GitHub issues configured (`learn/issues.json`, 21 sections + 10 tasks, 6 milestones). Claude's session had read-only GitHub access → owner runs the first `sync`.
