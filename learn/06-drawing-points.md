---
section: 6
slug: drawing-points
tier: T1
status: not-started
prereqs: [5]
terms: [vertex pulling, gl_VertexIndex, point list, gl_PointSize, non-indexed draw, overdraw]
---

# Section 6 — Drawing a million points

**Depth: T1** — almost every piece is from scop (pipelines § 6, the camera § 20, the
points draw style § 18). What's new is *where the vertices come from*: not from a vertex
buffer filled by the CPU, but straight out of the particle buffer the compute shader wrote.
**You'll be able to:** draw every particle as a point with no vertex buffer at all, look
at the cloud with the orbit camera, and explain why a million one-pixel points pile up on
far fewer pixels than you'd think.

---

## The idea

**The draw call doesn't need to be handed anything.** In scop, drawing meant: fill a
vertex buffer on the CPU, upload it (staging, § 7 of scop), describe its layout to the
pipeline, then draw. The GPU's vertex-fetch hardware read each vertex's position and
colour for you and handed them to the vertex shader.

Here, the data is already on the GPU, in the particle buffer, and the rule says the CPU
must never touch it. So turn it around: draw "1,000,000 vertices" **with no vertex
buffer bound at all**. Each run of the vertex shader gets one thing for free — its own
number, 0 to 999,999 — exactly like a compute invocation gets its id (§ 2). It uses that
number to go and fetch particle *n* from the storage buffer itself, then places a point
there. The vertex shader *pulls* its data instead of having it pushed in.

**Points, not triangles.** Each particle becomes one dot. The pipeline's topology is
"point list": every vertex is its own primitive, no triangles to assemble, nothing to
fill in between. The vertex shader also says how big each dot is (1 pixel for now).

**Looking at it.** A cloud of radius 1 around the origin, seen from the engine's orbit
camera (scop § 20): drag to turn around it, scroll to zoom. The camera's view-projection
matrix goes into the vertex shader exactly as in scop; only the input changed.

**A million points, far fewer pixels.** A sphere filling the middle of an 800-pixel-high
window covers a disc of maybe 400 pixels across — about 125,000 pixels. A million points
landing on 125,000 pixels means about **8 points per pixel** on average, more near the
middle (the sphere is thickest there). Every one of them is still processed by the GPU,
even though you see at most one per pixel. That pile-up has a name, and § 14 is about its
cost.

## The names for it

- **vertex pulling** — the vertex shader fetches its own data from a storage buffer using
  its vertex number, instead of receiving it from a bound vertex buffer. Also called
  *attributeless rendering* (the pipeline declares no vertex attributes).
- **`gl_VertexIndex`** — the vertex's number inside the draw, a built-in GLSL input
  (*gl_* = OpenGL heritage). For a non-indexed draw of N vertices it runs 0 … N−1.
- **point list** — `vk::PrimitiveTopology::POINT_LIST`: each vertex is drawn as one point
  (*topology* = how vertices connect into shapes; scop used `TRIANGLE_LIST`).
- **`gl_PointSize`** — the built-in output that sets a point's width in pixels. With a
  point list, Vulkan requires the vertex shader to write it; the allowed range is the
  device's `point_size_range` (scop § 18).
- **non-indexed draw** — `cmd_draw(vertex_count, instance_count, first_vertex,
  first_instance)`: vertices numbered in order, no index buffer (scop's meshes used
  `cmd_draw_indexed`).
- **overdraw** — the same pixel being drawn more than once in a frame; wasted work for
  everything hidden behind the front.

## How it actually works

### 1. The vertex shader

```glsl
#version 450
#extension GL_GOOGLE_include_directive : require
#include "particle.glsl"

layout(std430, set = 2, binding = 0) readonly buffer Particles {
    Particle p[];
} particles;                                     // the same buffer the compute shaders write

layout(set = 0, binding = 0) uniform Camera {    // the engine's camera block (scop § 10)
    mat4 view_proj;
    // …
} camera;

void main() {
    vec3 position = particles.p[gl_VertexIndex].position;   // pull particle n
    gl_Position = camera.view_proj * vec4(position, 1.0);
    gl_PointSize = 1.0;                                      // required for point lists
}
```

No `layout(location = …) in` lines: nothing comes from vertex input. The fragment shader
just outputs white for now (colour by distance is § 11).

Note `readonly`: the draw only reads particles. Only compute shaders write them.

### 2. The pipeline

Built like scop's, with three differences:
- **No vertex input state**: zero bindings, zero attributes.
- **Topology `POINT_LIST`.**
- **One more descriptor set** for the particle buffer, visible to the **vertex** stage.
  The engine's sets 0 (camera, instances, environment) and 1 (texture) stay as they are;
  the storage buffer goes in set 2. The same storage buffer is now pointed at by two
  descriptor sets: the compute pipeline's (§ 3) and this one.

### 3. The draw

Inside the frame's rendering (between `cmd_begin_rendering` and `cmd_end_rendering`):

```
bind the points pipeline     cmd_bind_pipeline(GRAPHICS, …)
bind sets 0, 2               cmd_bind_descriptor_sets(GRAPHICS, …)
draw count vertices          cmd_draw(count, 1, 0, 0)        — no vertex/index buffer bound
```

### 4. Is the buffer ready when it's drawn?

For now, yes, because the init shader runs with `dispatch_once`: the CPU waits on a fence
until the GPU has finished, and only then records frames that draw. But "finished" isn't
"visible" (§ 3's kitchen): the barrier at the end of `dispatch_once` currently makes the
writes visible to **host** reads only. The checkpoint widens it to **vertex-shader** reads
too. Why that's needed, and what to do when compute and drawing happen in *every* frame,
is § 7 — the T3 section.

### 5. The camera

The engine's `OrbitCamera` (scop § 20/§ 24) with the cloud's radius (`SCALE`) as the
framing radius: mouse drag orbits, the wheel zooms, the depth range comes from
`depth_range`. Points use the depth test like any other draw, so nearer particles hide
the ones behind.

## Known traps

- **Not writing `gl_PointSize`** with a point list → undefined point size: the validation
  layer reports it; on some drivers nothing is drawn, on others points are huge.
- **Drawing more vertices than particles** → `gl_VertexIndex` runs past the end of the
  buffer: the § 4 out-of-bounds problem, now in the vertex shader. Draw exactly `count`.
- **Particle buffer in the wrong set or stage** (e.g. bound with `COMPUTE` stage flags
  only) → pipeline creation fails: the vertex shader uses a set the layout doesn't give it.
- **Forgetting `readonly`** → still works, but you lose the promise that drawing never
  changes particles (and the compiler's chance to optimise for it).
- **Points vanishing when zooming in** → the near plane cuts them; the depth range must
  come from the cloud's radius and the camera distance (`depth_range`, scop § 24).
- **A uniform grey blob instead of a cloud** → 8+ points per pixel and all white: you
  can't see depth. Expected for now; § 11's colours and blending fix it.

## Checkpoint

Claude writes this after the gate, then walks through it:

1. Engine: graphics pipelines that read storage buffers — a "points from storage"
   pipeline (no vertex input, `POINT_LIST`, set 2 = storage buffers for the vertex
   stage) and `Frame::draw_points(pipeline, count)` → `cmd_draw(count, 1, 0, 0)`.
2. Engine: `dispatch_once`'s barrier also makes compute writes visible to vertex-shader reads.
3. App: `shaders/points.vert` + `points.frag` (white); the points pipeline bound to the
   particle buffer; the orbit camera (drag, wheel, framing from `SCALE`).
4. Tab and R now visibly rebuild the cloud.

**Verify:** `make run N=1m` shows a white sphere of points you can orbit and zoom; Tab
gives a cube, R a new cloud; `make debug` is silent from validation; the title's fps is
far above 60 on your M2 (nothing moves yet — no simulation until § 9).

## Questions

Q-6.1 (recall) What replaces the vertex buffer here, and how does the vertex shader run
for vertex 517 find particle 517?

Q-6.2 (prediction) You forget `gl_PointSize = 1.0;` in the vertex shader. What happens,
and who tells you?

Q-6.3 (prediction) A typo draws `count * 2` vertices. What does vertex 1,500,000 read when
`count` is 1,000,000, and what might you see?

Q-6.4 (application) The particle buffer *could* be bound as a vertex buffer instead (stride
32, position attribute at offset 0). Give one thing that approach needs which vertex
pulling doesn't, and one reason this project prefers pulling.

Q-6.5 (prediction) Your sphere covers a disc about 400 pixels across. Roughly how many of
the 1,000,000 points land on each pixel of that disc, and what does that mean for the
work the GPU does compared with what you see?

Answers: `ANSWERS.md` § 6
