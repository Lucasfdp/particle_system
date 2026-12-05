#version 450
#extension GL_GOOGLE_include_directive : require
// particle_system § 6 — one point per particle, with no vertex buffer: each vertex
// pulls particle number gl_VertexIndex out of the particle buffer itself.

#include "particle.glsl"

// Set 2: the particle buffer — the same one the compute shaders write. Drawing only
// reads it.
layout(std430, set = 2, binding = 0) readonly buffer Particles {
    Particle p[];
} particles;

// Set 0, binding 0: the engine's camera block (same declaration as engine/shaders).
layout(set = 0, binding = 0) uniform Camera {
    mat4 view_proj;
    vec4 light; // unused here
    vec4 eye;   // unused here
} camera;

void main() {
    vec3 position = particles.p[gl_VertexIndex].position; // pull particle n
    gl_Position = camera.view_proj * vec4(position, 1.0);
    gl_PointSize = 1.0; // required with a point list
}
