---
section: 5
slug: creating-particles-on-the-gpu
tier: T1
status: done
prereqs: [4]
terms: [init shader, hash function, PCG hash, seed, deterministic, uniform distribution, cube-root radius, rejection sampling, include directive, re-initialisation]
---

# Section 5 — Creating particles without touching RAM

**Depth: T1, light maths** (owner's standing choice): what each formula does and why it
looks right, not where it comes from. The skill here is *thinking from the particle's
side*: a million invocations, each knowing only its own number, must together build a
sphere or a cube.
**You'll be able to:** fill the particle buffer on the GPU as a sphere or a cube, switch
shape with a key, get a different random spread every time — and check the result without
ever reading a particle back.

---

## The idea

**Everyone builds their own brick.** You have a million empty slots in video memory
(§ 4) and the rule says the CPU may not fill them. So the GPU does: an **init shader** runs
once, one invocation per particle, and each invocation writes *its own* slot. Nobody
coordinates, nobody waits — the embarrassingly parallel job of § 2.

The catch: invocation 517 knows only "I am 517". To land somewhere inside a sphere it
needs three numbers that look random — and a GPU has no `rand()`. In C, `rand()` keeps a
hidden state that changes on every call; a million invocations calling it at once would
fight over that state (the § 2 shared-counter race, again).

**A blender for numbers.** The trick is a function that *scrambles* its input: feed it
517 and out comes 2,914,038,211; feed it 518 and out comes something completely
unrelated. Same input → same output, every time, but neighbouring inputs give answers
that look like dice rolls. Each invocation scrambles its own number, so no state is shared
and no one waits. Add a **seed** — an extra number mixed in, different on every key
press — and the whole cloud comes out differently each time.

**Spreading evenly in a sphere is a trap.** The obvious recipe — pick a random direction,
then a random distance from 0 to the radius — piles particles up in the middle. Picture
the sphere as an onion: the outer layers are far bigger than the inner ones, but that
recipe puts the same number of particles in every layer. The fix is to push the distances
outwards: use the **cube root** of the random number. A cube is easy: three independent
random numbers, one per axis, each from −1 to 1.

**Checking without looking.** You can't read the particles back (that would be RAM).
But you *can* run the very same shader on a throwaway **test buffer** (§ 3) and check it
statistically: every point inside the shape, the cloud centred, and about the right share
of points near the middle. If the shader passes on the test buffer, it's the same code
writing the real one.

## The names for it

- **init shader** — the compute shader that writes the starting state of every particle
  (*init* = initialise). Here `init.comp`.
- **hash function** — a function that turns an input into a scrambled number of the same
  size, so similar inputs give unrelated outputs (to *hash* = to chop and mix).
- **PCG hash** — the one this project uses, from the *permuted congruential generator*
  family: multiply-and-add (the "congruential" part), then shuffle the bits depending on
  their own top bits (the "permuted" part). Small, fast, good-looking output — the usual
  choice in GPU code.
- **seed** — the starting number mixed into every hash; change it and every result changes.
- **deterministic** — same input, same output, always. Hashes are deterministic, which is
  why the test buffer can stand in for the real buffer.
- **uniform distribution** — every place inside the shape is equally likely (no clumps,
  no empty patches).
- **cube-root radius** — `radius = cbrt(u)` with `u` uniform in 0…1: the correction that
  makes a filled sphere uniform.
- **rejection sampling** — "throw darts at the cube, keep only those inside the sphere,
  throw again otherwise". Simple and correct on a CPU; a poor fit for a GPU (below).
- **include directive** — `#include "particle.glsl"` in a shader: paste another file in
  here. GLSL doesn't have it natively; `glslc` supports it with
  `#extension GL_GOOGLE_include_directive : require` (an extension Google added to the
  compiler). This is how every particle shader shares § 4's one struct definition.
- **re-initialisation** — running the init shader again on the same buffer (the shape
  key). Overwrites every particle.

## How it actually works

### 1. From a number to a dice roll

```glsl
uint pcg(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word  = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// 32 random bits → a float in [0, 1): keep the top 24 bits (a float holds 24 exactly).
float unit(uint bits) { return float(bits >> 8) * (1.0 / 16777216.0); }
```

Each particle needs three numbers. Chain the hash so each one feeds the next:

```glsl
uint h1 = pcg(id ^ push.seed);   // ^ = XOR: mixes the seed in
uint h2 = pcg(h1);
uint h3 = pcg(h2);
```

You don't need to follow the constants — they were chosen by people who tested millions
of outputs. What matters: no shared state, one call per number, and the seed changes
everything.

### 2. The two shapes

**Cube** (side 2 × scale, centred on the origin):
```glsl
vec3 p = vec3(unit(h1), unit(h2), unit(h3)) * 2.0 - 1.0;   // each axis −1 … 1
```

**Filled sphere** (radius = scale):
```glsl
float z     = unit(h1) * 2.0 - 1.0;            // height: −1 … 1, uniform
float angle = unit(h2) * 6.2831853;            // around the vertical axis: 0 … 2π
float ring  = sqrt(1.0 - z * z);               // radius of the circle at that height
vec3  dir   = vec3(ring * cos(angle), z, ring * sin(angle));   // a point on the surface
float r     = pow(unit(h3), 1.0 / 3.0);        // cube root: push points outwards
vec3  p     = dir * r;
```
The first four lines pick a direction evenly over the sphere's surface (picking the
height uniformly turns out to spread points evenly on a sphere — a happy fact, no proof
needed). The last line chooses how far along that direction, with the onion correction.

Both are then scaled: `position = p * push.scale`.

### 3. Why not rejection sampling?

Only about **52 %** of random points in a cube fall inside the sphere that fits in it
(π/6). So each invocation loops until it hits — some on the first try, some on the
fifth. In a subgroup of 32 running in lockstep (§ 2), the whole squad keeps going until
its *unluckiest* lane succeeds. The direct formula takes the same few steps for everyone:
no loop, no divergence.

### 4. Writing every field

```glsl
particles.p[id].position = position;
particles.p[id].velocity = vec3(0.0);   // still, until § 9 adds gravity
particles.p[id].life     = 0.0;         // bonus fields (§ 20): written anyway —
particles.p[id].age      = 0.0;         // the buffer starts as leftovers (§ 4)
```

### 5. The Rust side

- The app gets its own `build.rs` (a copy of the engine's: compile `particle_system/shaders/*.comp`
  with the include path, fall back to committed SPIR-V). The duplication is noted for § 21.
- One compute pipeline: `init.comp`, local size `LOCAL_SIZE`, 1 buffer (the particles),
  push block of 16 bytes: `count`, `shape` (0 = sphere, 1 = cube), `seed`, `scale`.
- In `setup`: run it once (`dispatch_once`) on the particle buffer.
- On the shape key: run it again with the other shape and a new seed.

`dispatch_once` waits for the GPU to finish (§ 3) — fine for a key press, where one
stalled frame is invisible. It would be wrong every frame; § 7 is about doing per-frame
compute properly.

### 6. The statistical check

`--init-test` runs `init.comp` on a `Readable` test buffer (100,000 points, both shapes)
and checks, for each shape:
- **inside**: every point within the shape (sphere: length ≤ scale; cube: each axis ≤ scale);
- **centred**: the average position is close to the origin;
- **uniform**: the share of points in the inner half matches what an even spread gives —
  a ball of half the radius holds **1/8** of the volume (½³); for the cube, the inner half
  on every axis also holds **1/8**. With the plain `r = u` mistake, the sphere's inner half
  would hold about half the points.

## Known traps

- **Forgetting the id in the hash** (`pcg(push.seed)`) → every invocation computes the same
  "random" numbers: a million particles on one single point.
- **`r = u` instead of `cbrt(u)`** → a bright clump in the centre, thin edges.
- **Same seed on every key press** → switching shape back gives exactly the old cloud
  (deterministic). Not a bug — but the subject's evaluators may like to see it change.
- **Not writing velocity / life / age** → leftovers in memory, possibly NaN, which later
  poisons the simulation (§ 9): particles vanish or jump.
- **Re-initialising while a frame is drawing the buffer** → `dispatch_once` waits for the
  GPU first, so it's safe now; § 7 explains what "waits" would mean per frame.
- **`#include` without the extension line** → `glslc` refuses with "'#include' : required
  extension not requested".

## Checkpoint

Claude writes this after the gate, then walks through it:

1. `particle_system/build.rs`: compiles the app's `.comp` shaders (with `#include`
   support), committed fallback in `particle_system/shaders/spv/`.
2. `particle_system/shaders/init.comp`: PCG hash, sphere and cube, every field written.
3. App: `setup` creates the init pipeline, binds the particle buffer, runs it once
   (sphere by default). A key switches shape (re-run with a new seed); the title shows
   the shape.
4. App: `--init-test` runs `init.comp` on a `Readable` test buffer for both shapes and
   prints the three checks per shape (inside / centred / inner-half share ≈ 1/8).

**Verify:** `make run N=1m` starts with no validation errors (nothing is drawn yet — § 6);
pressing the shape key prints the new shape; `particle_system --init-test` prints both
shapes OK.

## Questions

Q-5.1 (recall) Why can't each invocation just call a `rand()` like in C, and what does
the init shader use instead? Give the two properties that make it work.

Q-5.2 (prediction) Someone writes the sphere with `r = unit(h3)` (no cube root). What
does the cloud look like, and roughly what share of the points ends up in the inner half
of the radius?

Q-5.3 (prediction) A typo makes the hash `pcg(push.seed)` — the id is missing. What do you
see after the init shader runs on a million particles?

Q-5.4 (application) The bonus fields `life` and `age` aren't used until § 20. Why does the
init shader still write them now?

Q-5.5 (prediction) The init shader uses rejection sampling: "pick a point in the cube;
if it's outside the sphere, try again". About what share of first tries fail, and why does
that make the whole subgroup slower than the direct formula — even for the lanes that hit
first time?

Answers: `ANSWERS.md` § 5
