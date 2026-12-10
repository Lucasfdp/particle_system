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

// Debug marker (temporary, § 7 flicker hunt): particle 0 is drawn big and red so
// one particle can be followed by eye. § 11 replaces this with real colours.
const uint TRACKED = 0u;
layout(location = 0) out vec3 colour;

void main() {
    vec3 position = particles.p[gl_VertexIndex].position; // pull particle n
    gl_Position = camera.view_proj * vec4(position, 1.0);
    bool tracked = gl_VertexIndex == TRACKED;
    gl_PointSize = tracked ? 8.0 : 1.0; // required with a point list
    colour = tracked ? vec3(1.0, 0.1, 0.1) : vec3(1.0);
}
