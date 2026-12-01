---
section: 4
slug: particle-buffer-layout
tier: T2
status: not-started
prereqs: [3]
terms: [std430, alignment, padding, stride, repr(C), unified memory, device-local memory, maxStorageBufferRange, maxMemoryAllocationSize, uninitialised memory, AoS / SoA]
---

# Section 4 — The particle buffer and its memory layout

**Depth: T2** — this buffer is the whole project: every shader reads or writes it, it's
what the "never in RAM" rule is about, and its layout decides how fast everything runs
(§ 13). A layout mistake here doesn't crash — it silently scrambles every particle.
**You'll be able to:** design a particle struct that Rust and GLSL agree on byte for byte,
size the buffer and check it against the GPU's limits, and explain where that memory
physically is and why that matters.

---

## The idea

**A particle is a row of numbers.** To move a particle you need where it is and how fast
it's going: a position (x, y, z) and a velocity (x, y, z). The bonus adds a life span and
an age. That's it — colour is worked out from the distance to the cursor every frame, so
it doesn't need storing. A million particles is a million of these rows, side by side in
one long buffer.

**Two programs must read the rows the same way.** Rust decides how big the buffer is
(rows × row size). The shaders read row number `id` by jumping `id × row size` bytes in
and picking fields at fixed offsets. If Rust thinks a row is 24 bytes and the shader
thinks it's 32, particle 1 is read from the middle of particle 0's data — and nothing
complains: it's all just numbers.

**The GPU likes its numbers lined up.** Picture a shelf with dividers every 16 cm. Small
boxes (4 cm) can go anywhere on a 4 cm mark. But a box of three things (12 cm) must
start right at a divider — so if one is followed by another three-thing box, there's a
4 cm gap before the next divider. Those gaps are real bytes in the buffer, and both sides
must leave them in exactly the same places. The trick is to put a small box *into* the
gap yourself, so nothing is wasted.

**Where the shelf is.** On a PC with a graphics card, "video memory" is a separate set of
chips on the card, right next to the GPU, connected by a very wide, very fast path. The
computer's RAM is on the other side of a narrower path (the PCIe bus, *Peripheral
Component Interconnect Express*). A GPU reading its own memory can be 10–20× faster than
reading across the bus. On your M2, CPU and GPU share one pool of memory — there's no
"other side" — so the gap mostly disappears. The rule "particles live in video memory"
is about performance on the first kind of machine *and* about the subject; your Mac
happens to be forgiving.

## The names for it

- **std430** — the memory-layout rule GLSL uses for storage buffers (*std* = standard;
  430 = introduced in GLSL 4.30). Written in the shader: `layout(std430, …) buffer`.
- **alignment** — the multiple of bytes a value's offset must be: an `align 16` value can
  only start at 0, 16, 32… (the shelf dividers).
- **padding** — unused bytes inserted so the next value is aligned (the gaps).
- **stride** — the distance in bytes from one array element to the next — the row size,
  including any padding at the end of the struct.
- **`repr(C)`** — a Rust attribute (*representation C*): lay this struct out in field
  order, like C does. Without it Rust may reorder fields to save space, and the shader
  would read the wrong ones.
- **unified memory** — one pool of memory shared by CPU and GPU (Apple M-series, phones,
  most integrated GPUs).
- **device-local memory** — `MemoryPropertyFlags::DEVICE_LOCAL`: memory that is fastest
  for the GPU. On a graphics card it's the card's own memory; on unified memory, all of it.
  Our `StorageMemory::Gpu` (§ 3).
- **`maxStorageBufferRange`** — the most bytes one storage-buffer descriptor may cover.
  Vulkan only guarantees **2²⁷ bytes = 128 MiB**; real GPUs usually allow far more.
- **`maxMemoryAllocationSize`** — the biggest single memory allocation the driver
  accepts. Guaranteed at least 2³⁰ = 1 GiB (`VkPhysicalDeviceMaintenance3Properties` —
  *maintenance 3* = the third batch of small additions to Vulkan, core since 1.1).
- **uninitialised memory** — memory that was allocated but never written: it holds
  whatever was there before. Not zeros.
- **AoS / SoA** — *array of structs* (one row per particle, all fields together — what
  this section builds) versus *struct of arrays* (one array per field: all positions,
  then all velocities). Same data, different order. § 13 measures which is faster here.

## How it actually works

### 1. The std430 rules you need

| Type | Size | Alignment |
|---|---|---|
| `float`, `uint`, `int` | 4 | 4 |
| `vec2` | 8 | 8 |
| `vec3` | **12** | **16** |
| `vec4` | 16 | 16 |
| a struct | its members + padding, rounded up to its alignment | the largest alignment among its members |
| an array element | the struct's size (its **stride**) | the struct's alignment |

The `vec3` line is the trap: 12 bytes of data, but it must start on a multiple of 16.

### 2. Working one out

```glsl
struct Particle { vec3 position; vec3 velocity; };
```

```
offset  0 ─ 11  position   (vec3: align 16 ✓, 12 bytes)
offset 12 ─ 15  padding    (velocity can't start at 12: not a multiple of 16)
offset 16 ─ 27  velocity
offset 28 ─ 31  padding    (struct size rounded up to its alignment, 16)
size 32, stride 32 — 24 bytes of data, 8 bytes of holes
```

Now fill the holes yourself:

```glsl
struct Particle {
    vec3  position;  // offset  0
    float life;      // offset 12 — fits the gap exactly (align 4)
    vec3  velocity;  // offset 16
    float age;       // offset 28
};                   // size 32, no padding anywhere
```

Same 32 bytes, and the bonus fields (§ 20) are already in place. Until then the
init shader just writes something sensible into them.

### 3. The Rust side

Particles never exist in Rust's memory — no `Vec<Particle>` is ever filled. Rust only
needs the **size** to create the buffer. The safest way to state that size is a Rust
struct that mirrors the GLSL one, used for nothing but its layout:

```rust
#[repr(C)]                     // field order and C layout, no reordering
struct ParticleLayout {
    position: [f32; 3],        // offset 0
    life: f32,                 // offset 12
    velocity: [f32; 3],        // offset 16
    age: f32,                  // offset 28
}
// tests: size_of::<ParticleLayout>() == 32, offset_of!(…, velocity) == 16, …
```

Rust's `[f32; 3]` has alignment 4, not 16 — so the Rust struct only matches the GLSL one
*because* the floats fill the gaps. If someone later removes `life`, Rust packs `velocity`
at 12 while the shader still puts it at 16. The tests on offsets are what catch that.

### 4. Size and limits

```
bytes = count × 32
1,000,000  →  32 MB
3,000,000  →  96 MB
16,776,960 →  537 MB   (the current MAX_COUNT)
```

Two limits apply, and both are checked *before* creating anything:
- `bytes ≤ maxStorageBufferRange` — or the shader can't see the whole buffer.
  With only the guaranteed 128 MiB, that's ~4.19M particles.
- `bytes ≤ maxMemoryAllocationSize` — or the allocation itself fails.

### 5. What the buffer holds at first

Nothing useful. `create_storage(bytes, StorageMemory::Gpu)` allocates video memory and
writes nothing into it. There's no staging buffer to copy from (that would be RAM), and
no CPU mapping (`Gpu` memory can't be mapped, and `read_storage` refuses it — § 3). The
first thing to ever write the particles is § 5's init shader, and it must write **every
field of every particle**.

## Known traps

- **`vec3` followed by `vec3`** → hidden 4-byte gaps; Rust (`[f32; 3]`, align 4) and GLSL
  (align 16) disagree. Symptom: particle 0 looks right, the rest drift into nonsense.
- **Missing `repr(C)`** → Rust may reorder fields; sizes can still match, offsets don't.
- **Buffer sized with the wrong stride** (e.g. `count × 24`) → the shader reads past the
  end for the last quarter of particles: garbage or a lost device, depending on the driver.
- **Trusting the 128 MiB guarantee isn't a problem "because my Mac allows more"** → the
  campus machines may not. Check the limit the device reports.
- **Expecting a new buffer to be zeros** → it holds leftovers. Uninitialised particles
  can be NaN (*not a number*), which poisons every calculation that touches them.
- **Creating a 0-byte buffer for a count of 0** → invalid (Q-1.5). The app skips it.

## Checkpoint

Claude writes this after the gate, then walks through it:

1. Engine: `GpuInfo` gains `max_storage_buffer_range` and `max_memory_allocation_size`
   (the second via `PhysicalDeviceMaintenance3Properties`, chained like § 2's subgroup query).
2. App: `particle.rs` with `ParticleLayout` (`repr(C)`, 32 bytes) and tests on its size
   and every field's offset; a GLSL copy of the struct in a comment block that § 5's
   shader will include.
3. App: in `setup`, check `count × 32` against both limits (clear error if too big),
   then create the particle buffer as `StorageMemory::Gpu` — and nothing for a count of 0.
   Print `particles: 1,000,000 × 32 B = 32.0 MB in GPU memory (limit … MB)`.

**Verify:** `cargo test` (layout tests); `cargo run --release -p particle_system -- 3m`
prints the buffer line and runs; `-- 0` still shows the message window and creates no
buffer; a debug run is silent from validation.

## Questions

Q-4.1 (recall) In std430, what is the size and stride of `struct { vec3 a; vec3 b; }`?
Where exactly are the unused bytes, and why are they there?

Q-4.2 (application) Design a 32-byte std430 particle holding a position (`vec3`), a
velocity (`vec3`), a colour index (`uint`) and a mass (`float`) with no padding at all.
Give every field's offset.

Q-4.3 (prediction) The shader uses the 32-byte struct, but a bug makes Rust size the
buffer as `count × 24`. With 1,000 particles: how big is the buffer, which particle
numbers can the shader read completely, and what happens to the rest?

Q-4.4 (prediction) A campus GPU reports `maxStorageBufferRange` = 128 MiB exactly. Someone
runs `particle_system 5m` (32-byte particles). What should the program do, and what would
happen if it didn't check?

Q-4.5 (application) Why can reading the particle buffer be many times faster for a PC's
graphics card when it's device-local, and why does that difference mostly disappear on
your M2? (This was diagnostic Q6.)

Answers: `ANSWERS.md` § 4
