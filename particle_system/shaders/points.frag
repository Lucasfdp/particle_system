#version 450
// particle_system § 6 — every particle white for now. § 11: colour by distance to
// the cursor, and blending.

layout(location = 0) out vec4 out_colour;

void main() {
    out_colour = vec4(1.0);
}
