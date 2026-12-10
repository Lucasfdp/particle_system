---
section: 7
slug: compute-graphics-handover
tier: T3
status: done
prereqs: [5, 6]
terms: [execution dependency, memory dependency, available, visible, pipeline stage, access mask, synchronisation scope, hazard, RAW / WAR / WAW, global memory barrier, buffer memory barrier, sharing mode, queue family ownership transfer, release / acquire barrier, async compute, synchronisation validation, synchronization2]
---

# Section 7 — Handing the buffer from compute to graphics (the interop rule)

**Depth: T3** — the deepest section in the plan, on purpose. The subject makes it a
requirement ("interoperability … the shared memory must be synchronised … memory acquire
and release"), the defence will ask about it, and every later project that mixes compute
and drawing (ft_vox, ft_newton) depends on getting it right. You'll go past "add a
barrier" to *why each field of it is what it is*, the two-queue version, and how to
prove there's no race.
**You'll be able to:** write the barrier between a compute pass and a draw from first
principles, name the hazard it prevents, explain the subject's acquire/release in Vulkan
terms for both one and two queues, and show the synchronisation validator agreeing.

No calculations anywhere in this section — every question is about cause and effect.

---

## The idea

**From now on, every frame does two jobs on the same buffer.** First a compute pass
*writes* the particles (this section: turns them a little; § 9: real gravity). Then the
draw *reads* them. Same buffer, same frame, same queue, one after the other.

**"One after the other" is the part that isn't true.** You record the dispatch first and
the draw second, and the GPU *starts* them in that order. But the GPU is a factory with
many stations working at once: nothing stops the vertex shader from starting on the draw
while the compute shader is still busy on the last workgroups. Without instructions, the
draw can read particles that haven't been moved yet — half last frame, half this frame.

**And even "finished" isn't enough** — you met this in § 3's kitchen. When the cook
finishes (compute is done), the plates may still be on the kitchen counter: the GPU's
caches near the compute units. The waiter (the vertex shader) looks at the dining-room
table (its own caches / memory) and sees yesterday's plates.

So the handover needs **two separate promises**:

1. **Wait** — the reader doesn't start until the writer has finished.
   *"The waiter waits for the bell."*
2. **Carry the data across** — the writer's results are pushed out of the writer's caches
   (made **available**), and the reader's stale copies are thrown away so it fetches fresh
   ones (made **visible**).
   *"The plates are carried out of the kitchen, and the old ones are cleared off the table."*

A **barrier** is one command that makes both promises, and its fields say exactly *who*
waits for *whom*, and *which* data is carried to *whom*. Everything in this section is
about choosing those fields — not too few (a race), not too many (a stall).

**That handover is the subject's "interoperability".** The subject was written for
OpenCL (computing) + OpenGL (drawing): two separate APIs and drivers sharing one buffer,
with explicit calls to *release* it from one and *acquire* it in the other. In Vulkan,
compute and drawing are the same API on the same device, so the handover is the barrier
— and if compute runs on a **different queue**, it is literally a *release* barrier on one
queue and an *acquire* barrier on the other. Same idea, Vulkan's spelling.

## The names for it

**The two promises**

- **execution dependency** — "these commands don't start (a given stage) until those
  commands have finished (a given stage)". Promise 1. On its own it orders work but moves
  no data.
- **memory dependency** — an execution dependency *plus* the data promise: the first
  commands' writes are made available and then visible to the second commands' accesses.
  Promise 2.
- **available** — written out of the writer's private caches to where others can reach
  it (the GPU's shared cache / memory). Decided by the *source* access mask.
- **visible** — the reader's caches no longer hold stale copies; its reads see the
  available data. Decided by the *destination* access mask.

**The barrier's fields** (`vkCmdPipelineBarrier` — *Cmd* = recorded into a command buffer)

- **pipeline stage** — which station of the GPU factory: `COMPUTE_SHADER`,
  `VERTEX_SHADER`, `FRAGMENT_SHADER`, `COLOR_ATTACHMENT_OUTPUT`, `HOST`, … plus the two
  edges `TOP_OF_PIPE` (before anything) and `BOTTOM_OF_PIPE` (after everything), and the
  sledgehammer `ALL_COMMANDS`.
- **access mask** — *what kind of memory use* at that stage: `SHADER_WRITE`,
  `SHADER_READ`, `HOST_READ`, `COLOR_ATTACHMENT_WRITE`, … (*mask* = a set of bit flags
  you can OR together).
- **synchronisation scope** — the two "sides" of a barrier. The **source scope** (`src`)
  = the work *before* the barrier that must finish / whose writes must be carried; the
  **destination scope** (`dst`) = the work *after* it that must wait / must see them. Each
  side has a stage mask and an access mask.

**What goes wrong without one**

- **hazard** — two accesses to the same memory whose order matters but isn't guaranteed.
- **RAW / WAR / WAW** — *read-after-write* (a reader must see a write: needs a **memory**
  dependency), *write-after-read* (a writer must not overwrite data a reader still needs:
  an **execution** dependency is enough — nothing was written that needs carrying),
  *write-after-write* (the second write must land last: memory dependency).

**The kinds of barrier**

- **global memory barrier** — `VkMemoryBarrier`: applies to *all* memory. Simple; what
  § 3's `dispatch_once` uses.
- **buffer memory barrier** — `VkBufferMemoryBarrier`: names one buffer (and a range of
  it). Same cost on most drivers, clearer intent, and the only kind that can carry a
  **queue family ownership transfer**.

**Queues and ownership**

- **sharing mode** — how a buffer may be used across queue families:
  `EXCLUSIVE` (owned by one family at a time — the default, and what the engine uses) or
  `CONCURRENT` (usable by several at once, sometimes slower).
- **queue family ownership transfer** — moving an `EXCLUSIVE` buffer from one queue
  family to another: a **release barrier** recorded on the old family's queue
  (`srcQueueFamilyIndex` = old, `dstQueueFamilyIndex` = new) and a matching **acquire
  barrier** on the new family's queue, with a **semaphore** between the two submissions
  so the acquire waits for the release. This is the subject's "acquire and release",
  word for word.
- **async compute** — running compute on a separate queue (often a compute-only family)
  so it can overlap with drawing. Faster on some GPUs, more synchronisation. This project
  uses one queue (§ 2's family does all three); async compute stays T0 unless § 12's
  measurements say otherwise.

**Proving it**

- **synchronisation validation** — an optional part of the Khronos validation layer that
  tracks every access and reports hazards by name, e.g. `SYNC-HAZARD-READ-AFTER-WRITE`.
  Off by default (it's slow); switched on with `VkValidationFeaturesEXT` when the
  instance is created.
- **synchronization2** — a newer, cleaner barrier API (`vkCmdPipelineBarrier2`,
  `VK_KHR_synchronization2`, core in Vulkan 1.3) where each barrier carries its own stages.
  Same concepts; the engine stays on the original call (MoltenVK reports Vulkan 1.2). T0.

## How it actually works

### 1. What the GPU does and doesn't promise

Within one queue, commands **start** in the order they were submitted ("submission
order"). Nothing else is promised: they may overlap, finish in any order, and their
memory writes may sit in caches. Every guarantee beyond "start in order" comes from a
synchronisation command you record. Across the CPU ↔ GPU boundary that's fences (scop § 5),
across queues semaphores, and inside a queue **barriers**.

### 2. The frame, from now on

```
command buffer (one per frame)
 ├─ [barrier A]  previous frame's draw  ──►  this frame's compute        (WAR)
 ├─ dispatch     update.comp  (writes particles)
 ├─ [barrier B]  compute writes         ──►  vertex-shader reads          (RAW)
 ├─ begin rendering
 │   ├─ draw points  (vertex shader reads particles)
 │   └─ draw text
 ├─ end rendering
 └─ (barrier to present — scop § 5)
```

Barriers can't go inside `begin/end rendering` (except special self-dependencies we don't
need), so compute and its barrier come before the rendering starts.

### 3. Barrier B — the handover (RAW)

```
srcStageMask  = COMPUTE_SHADER      ← wait for: the compute shader stage of earlier work
srcAccessMask = SHADER_WRITE        ← carry out: what it wrote (make it available)
dstStageMask  = VERTEX_SHADER       ← make wait: the vertex shader stage of later work
dstAccessMask = SHADER_READ         ← carry to: its reads (make it visible)
```

Read it as one sentence: *"The vertex shader of anything after this point may not start
until the compute shader of everything before it has finished, and what the compute
shader wrote is made available and then visible to what the vertex shader reads."*

Why each choice, and what happens with the wrong one:

- **src = `COMPUTE_SHADER`.** That's where the writes happen. `TOP_OF_PIPE` here would
  wait for *nothing* (a stage that's already passed) — a race.
- **dst = `VERTEX_SHADER`.** That's the first stage that reads particles (we *pull* them —
  § 6; with a vertex buffer it would be `VERTEX_INPUT`). `FRAGMENT_SHADER` would let the
  vertex shader start early — a race, because the fragment stage isn't the one reading.
- **`SHADER_WRITE` → `SHADER_READ`.** Exactly the accesses involved. Missing the source
  access: written data may never be carried out of the cache. Missing the destination
  access: the reader may keep using stale cached copies.
- **Too broad** — `ALL_COMMANDS` → `ALL_COMMANDS` with `MEMORY_WRITE` →
  `MEMORY_READ | MEMORY_WRITE`: *correct*, but it makes everything after wait for
  everything before and flushes every cache — a full stall. Fine for debugging ("does the
  bug disappear?"), not for shipping.

As a buffer barrier it also names `particles` (offset 0, `WHOLE_SIZE`) and
`QUEUE_FAMILY_IGNORED` for both queue families (no ownership change).

### 4. Barrier A — next frame's compute vs this frame's draw (WAR)

The next frame's compute pass *writes* the particles that this frame's draw may still be
*reading*. Nothing needs carrying (reads produce no data), so an **execution dependency**
is enough:

```
srcStageMask  = VERTEX_SHADER     dstStageMask  = COMPUTE_SHADER
srcAccessMask = (none)            dstAccessMask = (none)
```

A barrier's source scope covers **all** earlier work on the queue — including earlier
submissions, i.e. the previous frame. That's how one barrier at the top of frame N+1 waits
for frame N's draw. (With frames in flight there's more to it — one buffer, two frames
being prepared — that's § 8.)

### 5. Also within compute

From § 9 on there may be several compute passes per frame on the same buffer (e.g. move,
then colour). Pass 2 reading pass 1's results is RAW again: `COMPUTE_SHADER/SHADER_WRITE →
COMPUTE_SHADER/SHADER_READ`. The engine inserts that between consecutive dispatches.

### 6. Who places the barriers — engine or app?

Two designs:
- **The app writes each barrier.** Maximum control; every app must get it right every time.
- **The engine owns the frame's phases.** The app queues dispatches (`Frame::dispatch`)
  and draws; the engine records *compute phase → barrier B → draw phase*, plus barrier A
  at the top and compute→compute barriers between dispatches. Apps can't forget them.

This project takes the second: the phases are fixed (compute, then draw), and the
barriers depend only on that order, not on what each shader does. The cost: an app that
needed an unusual order (draw → compute → draw) couldn't express it — `DECISIONS.md`
records that.

### 7. Two queues — the literal acquire/release

If the compute pass ran on a separate compute-only queue family (async compute), the
particle buffer (`EXCLUSIVE`) would have to change owner every frame:

```
compute queue:   dispatch → RELEASE barrier (src family = compute, dst family = graphics,
                                             src SHADER_WRITE, dst access ignored)
                 submit, signal semaphore S
graphics queue:  wait on S → ACQUIRE barrier (same two families, src access ignored,
                                              dst VERTEX_SHADER / SHADER_READ) → draw
                 … and the reverse transfer back to compute before the next update
```

The release and acquire must name the same families and buffer range; the semaphore
gives the cross-queue execution order. Alternatives: `CONCURRENT` sharing (no transfers,
possibly slower access) — or one queue, as here, where barrier B *is* release and acquire
in one command. **This is the defence answer.**

### 8. Proving there's no race

A race may never show on your M2: unified memory and a forgiving driver can make wrong
code look right (§ 3's "works on my machine"). The proof is the synchronisation validator:
it tracks every read and write and reports the hazard by name, e.g.

```
SYNC-HAZARD-READ-AFTER-WRITE: … vkCmdDraw … reads … written by vkCmdDispatch … without
a barrier
```

The checkpoint lets you switch it on, and lets you deliberately drop barrier B in a debug
build to watch it fire — then put it back and watch it go quiet.

## Known traps

- **Barrier recorded inside rendering** → validation error; it must sit before
  `cmd_begin_rendering`.
- **Wrong destination stage** (`FRAGMENT_SHADER`, `VERTEX_INPUT` when pulling) → the
  vertex shader may start early: occasional flicker or particles "a frame behind", often
  invisible on unified memory. Sync validation catches it.
- **Empty access masks on a RAW barrier** → execution order only; stale caches possible.
  Also caught by sync validation.
- **`TOP_OF_PIPE` as source / `BOTTOM_OF_PIPE` as destination** → they mean "no stage"
  for memory: the barrier waits for or blocks nothing useful.
- **`ALL_COMMANDS` everywhere** → correct but slow: the compute and draw work can never
  overlap anything. A debugging tool, not a fix.
- **Release without acquire (or mismatched families)** → undefined contents on the new
  queue; validation reports the mismatch.
- **"It works on my Mac"** → not evidence. Sync validation or a different GPU is.

## Checkpoint

Claude writes this after the gate, then walks through it:

1. Engine: `Frame::dispatch(compute, push, workgroups)` — dispatches recorded each frame
   *before* rendering, in request order; the engine inserts barrier A at the top of the
   command buffer, compute→compute barriers between dispatches, and barrier B (a buffer
   barrier on each storage buffer dispatched this frame) before `begin_rendering`.
2. Engine: synchronisation validation on demand in debug builds
   (`ENGINE_SYNC_VALIDATION=1`), and a debug-only switch that skips barrier B
   (`ENGINE_SKIP_HANDOVER=1`) for the experiment.
3. App: `shaders/spin.comp` — every frame, turns each particle a little around the
   vertical axis (angle from `dt`), so compute → draw happens every frame and is visible.
   **P** pauses the spin. Replaced by gravity in § 9.
4. `DECISIONS.md`: "engine owns the frame's phases and barriers"; `00-PLAN.md` → Defence
   prep: the acquire/release answer (one queue and two queues).

**Verify:** `make run N=1m` shows the cloud turning; `make debug` with
`ENGINE_SYNC_VALIDATION=1` is silent; adding `ENGINE_SKIP_HANDOVER=1` produces a
`SYNC-HAZARD-READ-AFTER-WRITE` report naming the draw and the dispatch.

## Questions

Q-7.1 (recall) A barrier makes two separate promises. Name them, and say which fields of
`vkCmdPipelineBarrier` carry each one.

Q-7.2 (prediction) Barrier B is written with `dstStageMask = FRAGMENT_SHADER` instead of
`VERTEX_SHADER` (access masks correct). What can go wrong, would you notice it every
frame on your M2, and what would catch it?

Q-7.3 (application) Name the hazard in each case, and say whether it needs a memory
dependency or only an execution dependency:
(a) the draw reads positions the compute pass just wrote;
(b) next frame's compute pass overwrites positions this frame's draw may still be reading;
(c) a second compute pass rewrites positions the first compute pass just wrote.

Q-7.4 (application — defence) An evaluator says: "The subject requires memory acquire and
release for interoperability. Where are yours?" Answer for this project (one queue), and
then say what would change with a separate compute queue.

Q-7.5 (prediction) A teammate "fixes" every synchronisation problem by using
`ALL_COMMANDS → ALL_COMMANDS` with `MEMORY_WRITE → MEMORY_READ | MEMORY_WRITE` for every
barrier. Is the result correct? What does it cost, and why does that matter for this
project in particular?

Q-7.6 (prediction) You remove barrier B and your M2 still looks perfect. Give two reasons
it can look right while being wrong, and the tool that would prove it wrong.

Answers: `ANSWERS.md` § 7
