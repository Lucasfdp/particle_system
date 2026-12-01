// particle_system § 4 — one particle, std430, 32 bytes, no padding.
// Must match `ParticleLayout` in particle_system/src/particle.rs byte for byte
// (its tests check every offset). Included by the particle shaders from § 5.

struct Particle {
    vec3  position; // offset  0 (vec3: 12 bytes, starts on a multiple of 16)
    float life;     // offset 12 — fills the gap after position (bonus, § 20)
    vec3  velocity; // offset 16
    float age;      // offset 28 — fills the gap after velocity (bonus, § 20)
};                  // size 32, stride 32
