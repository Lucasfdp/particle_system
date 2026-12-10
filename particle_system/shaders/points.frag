#version 450
// particle_system § 6 — white points; § 7 debug: the tracked particle in red (from
// the vertex shader). § 11: colour by distance to the cursor, and blending.

layout(location = 0) in vec3 colour;
layout(location = 0) out vec4 out_colour;

void main() {
    out_colour = vec4(colour, 1.0);
}
