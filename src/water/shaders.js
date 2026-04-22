// ───────────────────────── simulation ─────────────────────────

// Full-screen triangle vertex shader; shared by all sim passes.
export const SIM_VERT = `#version 300 es
layout(location = 0) in vec2 a_pos;
out vec2 v_uv;
void main() {
  v_uv = a_pos * 0.5 + 0.5;
  gl_Position = vec4(a_pos, 0.0, 1.0);
}`

// Height update: η -= dt * ∇·v, with mild evaporation to keep things bounded.
export const SIM_HEIGHT = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_height;
uniform sampler2D u_velocity;
uniform vec2 u_texelSize;
uniform float u_dt;
uniform float u_evaporation;
out vec4 outColor;
void main() {
  float vxL = texture(u_velocity, v_uv - vec2(u_texelSize.x, 0.0)).x;
  float vxR = texture(u_velocity, v_uv + vec2(u_texelSize.x, 0.0)).x;
  float vyD = texture(u_velocity, v_uv - vec2(0.0, u_texelSize.y)).y;
  float vyU = texture(u_velocity, v_uv + vec2(0.0, u_texelSize.y)).y;
  float div = 0.5 * (vxR - vxL + vyU - vyD);
  float h = texture(u_height, v_uv).x;
  h -= u_dt * div;
  h *= (1.0 - u_evaporation);
  outColor = vec4(h, 0.0, 0.0, 1.0);
}`

// Velocity update: v -= dt * c² * ∇η. Damp, then zero near walls (reflective BC).
export const SIM_VELOCITY = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_height;
uniform sampler2D u_velocity;
uniform vec2 u_texelSize;
uniform float u_dt;
uniform float u_waveSpeed2;
uniform float u_damping;
out vec4 outColor;
void main() {
  float hL = texture(u_height, v_uv - vec2(u_texelSize.x, 0.0)).x;
  float hR = texture(u_height, v_uv + vec2(u_texelSize.x, 0.0)).x;
  float hD = texture(u_height, v_uv - vec2(0.0, u_texelSize.y)).x;
  float hU = texture(u_height, v_uv + vec2(0.0, u_texelSize.y)).x;
  vec2 grad = 0.5 * vec2(hR - hL, hU - hD);
  vec2 vel = texture(u_velocity, v_uv).xy;
  vel -= u_dt * u_waveSpeed2 * grad;
  vel *= (1.0 - u_damping);
  // Reflective walls: damp velocity to zero in a 1.5-cell band at the boundary.
  vec2 edge = min(v_uv, 1.0 - v_uv);
  float m =
      smoothstep(0.0, u_texelSize.x * 1.5, edge.x) *
      smoothstep(0.0, u_texelSize.y * 1.5, edge.y);
  vel *= m;
  outColor = vec4(vel, 0.0, 1.0);
}`

// Gaussian splat — additive. Same program used for height (R16F) and velocity (RG16F);
// the target format determines which channels are stored.
export const SIM_SPLAT = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_target;
uniform vec2 u_point;
uniform vec3 u_color;
uniform float u_radius;
uniform float u_aspect;
out vec4 outColor;
void main() {
  vec2 p = v_uv - u_point;
  p.x *= u_aspect;
  float g = exp(-dot(p, p) / u_radius);
  vec3 base = texture(u_target, v_uv).rgb;
  outColor = vec4(base + g * u_color, 1.0);
}`

// Encode |η| into RGBA8 for cheap CPU readback. Used by the audio layer to
// detect amplitude peaks (taps + wave collisions) directly from sim state,
// so audio events are tied to *physical* events rather than UI events.
export const SIM_AMPLITUDE = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_height;
uniform float u_scale;
out vec4 outColor;
void main() {
  float eta = texture(u_height, v_uv).r;
  outColor = vec4(clamp(abs(eta) * u_scale, 0.0, 1.0), 0.0, 0.0, 1.0);
}`

// ───────────────────────── render: water surface ─────────────────────────

// Top surface of the fluid. Vertex shader samples the heightfield and builds a
// normal from neighbor heights for shading.
export const SURFACE_VERT = `#version 300 es
precision highp float;
layout(location = 0) in vec2 a_local;  // [-0.5, 0.5] x [-0.5, 0.5]
uniform mat4 u_mvp;
uniform sampler2D u_height;
uniform vec2 u_simTexelSize;
uniform vec3 u_boxSize;
uniform float u_waterLevel;
uniform float u_heightScale;
out vec3 v_worldPos;
out vec3 v_normal;
out float v_height;
out vec2 v_local;       // pre-displacement plane UV in [0,1] — stable, used for text sampling
void main() {
  vec2 uv = a_local + 0.5;
  v_local = uv;
  float h = texture(u_height, uv).x * u_heightScale;
  vec3 worldPos = vec3(
    a_local.x * u_boxSize.x,
    u_waterLevel + h,
    a_local.y * u_boxSize.z
  );
  v_worldPos = worldPos;
  v_height = h;

  vec2 ts = u_simTexelSize;
  float hL = texture(u_height, uv - vec2(ts.x, 0.0)).x * u_heightScale;
  float hR = texture(u_height, uv + vec2(ts.x, 0.0)).x * u_heightScale;
  float hD = texture(u_height, uv - vec2(0.0, ts.y)).x * u_heightScale;
  float hU = texture(u_height, uv + vec2(0.0, ts.y)).x * u_heightScale;
  float dxW = 2.0 * ts.x * u_boxSize.x;
  float dzW = 2.0 * ts.y * u_boxSize.z;
  v_normal = normalize(vec3(-(hR - hL) / dxW, 1.0, -(hU - hD) / dzW));

  gl_Position = u_mvp * vec4(worldPos, 1.0);
}`

export const SURFACE_FRAG = `#version 300 es
precision highp float;
in vec3 v_worldPos;
in vec3 v_normal;
in float v_height;
in vec2 v_local;
uniform vec3 u_viewDir;    // camera forward in world space (from camera into scene)
uniform vec3 u_lightDir;   // direction to light
uniform vec3 u_waterShallow;
uniform vec3 u_waterDeep;
uniform vec3 u_skyColor;

// Text etching: the label is pre-rasterized to an alpha mask and carved into
// the water surface as if the liquid had solidified around the letters.
//   - gradient of the mask perturbs the surface normal → debossed feel,
//     letter edges catch the specular highlights naturally
//   - flat tint inside letters reads as frosted haze
//   - wave-reactive glow adds light proportional to local wave height,
//     so letters brighten when a ripple rolls beneath them
uniform sampler2D u_textTex;
uniform vec2 u_textTexelSize;
uniform float u_textBumpAmount;
uniform vec3 u_textEtchColor;
uniform vec3 u_textGlowColor;
uniform float u_textGlowStrength;
uniform float u_surfaceAlpha;

out vec4 outColor;
void main() {
  // Sample text mask + 4-tap gradient for the normal bump.
  vec2 ts = u_textTexelSize;
  float mC = texture(u_textTex, v_local).a;
  float mL = texture(u_textTex, v_local - vec2(ts.x, 0.0)).a;
  float mR = texture(u_textTex, v_local + vec2(ts.x, 0.0)).a;
  float mD = texture(u_textTex, v_local - vec2(0.0, ts.y)).a;
  float mU = texture(u_textTex, v_local + vec2(0.0, ts.y)).a;
  vec2 grad = vec2(mR - mL, mU - mD);

  // Positive u_textBumpAmount = debossed (surface dips into the letter).
  // Since v_normal is ≈ (0, +1, 0) and v_local.y maps to world Z,
  // tilting the XZ components with +grad pushes the surface down inside letters.
  vec3 N = normalize(v_normal + vec3(grad.x, 0.0, grad.y) * u_textBumpAmount);

  vec3 V = normalize(-u_viewDir);
  vec3 L = normalize(u_lightDir);
  vec3 H = normalize(L + V);

  float NdotV = max(dot(N, V), 0.0);
  float fresnel = pow(1.0 - NdotV, 4.0);

  // Two specular lobes — a tight hot highlight + a broader sheen.
  float specHot = pow(max(dot(N, H), 0.0), 140.0);
  float specBroad = pow(max(dot(N, H), 0.0), 30.0);

  // Base water color. Slightly shift toward shallow tint on wave peaks.
  vec3 base = mix(u_waterDeep, u_waterShallow, clamp(0.5 + v_height * 12.0, 0.0, 1.0));
  vec3 col = mix(base, u_skyColor, fresnel * 0.75);

  // Specular adds to the "wet glass" look.
  col += vec3(1.2, 1.1, 1.4) * specHot * 2.0;
  col += vec3(0.7, 0.8, 1.0) * specBroad * 0.25;

  // Wave crests catch more light (subsurface-ish cheat).
  col += u_waterShallow * max(v_height * 20.0, 0.0);

  // Frosted haze inside letters — a quiet, always-on tell that the surface is etched.
  col += u_textEtchColor * mC;

  // Wave-reactive glow: cresting water under a letter makes it flare.
  col += u_textGlowColor * mC * max(v_height * u_textGlowStrength, 0.0);

  outColor = vec4(col * u_surfaceAlpha, u_surfaceAlpha);
}`

// ───────────────────────── render: water volume sides ─────────────────────────

// The four vertical interior walls of the fluid. Top edge follows the heightfield;
// bottom edge sits at y=0. Interior gradient darker-with-depth to sell volume.
export const SIDES_VERT = `#version 300 es
precision highp float;
layout(location = 0) in vec2 a_data;  // (t ∈ [-0.5, 0.5], edge ∈ {0, 1})
uniform mat4 u_mvp;
uniform sampler2D u_height;
uniform vec3 u_boxSize;
uniform float u_waterLevel;
uniform float u_heightScale;
uniform int u_axis;        // 0: wall at x=wallSign*Wx/2, varies in z
                           // 1: wall at z=wallSign*Wz/2, varies in x
uniform float u_wallSign;  // ±1
out float v_depth;         // world-space depth below free surface (positive)
out float v_topY;
void main() {
  float t = a_data.x;
  float edge = a_data.y;

  vec3 worldPos;
  vec2 uv;
  if (u_axis == 0) {
    worldPos.x = 0.5 * u_wallSign * u_boxSize.x;
    worldPos.z = t * u_boxSize.z;
    uv = vec2(0.5 + 0.5 * u_wallSign, t + 0.5);
  } else {
    worldPos.x = t * u_boxSize.x;
    worldPos.z = 0.5 * u_wallSign * u_boxSize.z;
    uv = vec2(t + 0.5, 0.5 + 0.5 * u_wallSign);
  }

  float h = texture(u_height, uv).x * u_heightScale;
  float topY = u_waterLevel + h;
  worldPos.y = edge * topY;

  v_depth = (1.0 - edge) * topY;
  v_topY = topY;

  gl_Position = u_mvp * vec4(worldPos, 1.0);
}`

export const SIDES_FRAG = `#version 300 es
precision highp float;
in float v_depth;
in float v_topY;
uniform vec3 u_waterShallow;
uniform vec3 u_waterDeep;
uniform float u_waterLevel;
out vec4 outColor;
void main() {
  float t = clamp(v_depth / u_waterLevel, 0.0, 1.0);
  vec3 col = mix(u_waterShallow, u_waterDeep, t);
  // Meniscus bright line at the very top.
  float meniscus = smoothstep(0.02, 0.0, v_depth / u_waterLevel);
  col += vec3(0.3, 0.4, 0.6) * meniscus;
  float alpha = 0.85;
  outColor = vec4(col * alpha, alpha);
}`

// ───────────────────────── render: glass walls ─────────────────────────

// Five thin panes (four walls + floor optional). Fresnel-weighted alpha so flat-on
// panes are near-invisible and glancing-angle panes glow at their silhouettes.
// A bright rim line at the top edge reads as the lip of the glass.
export const GLASS_VERT = `#version 300 es
precision highp float;
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;
uniform mat4 u_mvp;
out vec3 v_worldPos;
out vec3 v_normal;
void main() {
  v_worldPos = a_pos;
  v_normal = a_normal;
  gl_Position = u_mvp * vec4(a_pos, 1.0);
}`

export const GLASS_FRAG = `#version 300 es
precision highp float;
in vec3 v_worldPos;
in vec3 v_normal;
uniform vec3 u_viewDir;
uniform vec3 u_glassTint;
uniform float u_boxHeight;
out vec4 outColor;
void main() {
  vec3 N = normalize(v_normal);
  vec3 V = normalize(-u_viewDir);
  float NdotV = abs(dot(N, V));
  float fresnel = pow(1.0 - NdotV, 3.0);

  // Rim at top edge of glass — the "lip" of the cup.
  float topRim = smoothstep(u_boxHeight * 0.95, u_boxHeight, v_worldPos.y);

  vec3 col =
    u_glassTint * (0.25 + fresnel * 0.9)
    + vec3(0.95, 0.97, 1.0) * topRim * 0.9;

  float alpha = 0.06 + fresnel * 0.35 + topRim * 0.55;

  outColor = vec4(col * alpha, alpha);
}`

// ───────────────────────── render: floor ─────────────────────────

// The inside bottom of the glass. Opaque, with a soft radial darkening so the
// middle reads deeper. The button label is rendered here as bright text, and
// the heightfield gradient above each floor fragment is used as a fake
// refraction offset when sampling the text — so ripples wobble the letters.
export const FLOOR_VERT = `#version 300 es
precision highp float;
layout(location = 0) in vec3 a_pos;
uniform mat4 u_mvp;
uniform vec3 u_boxSize;
out vec2 v_local;   // [-1, 1] × [-1, 1], used for vignette
out vec2 v_uv;      // [0, 1] × [0, 1], used for heightfield + text sampling
void main() {
  v_local = vec2(a_pos.x / u_boxSize.x, a_pos.z / u_boxSize.z) * 2.0;
  v_uv    = v_local * 0.5 + 0.5;
  gl_Position = u_mvp * vec4(a_pos, 1.0);
}`

export const FLOOR_FRAG = `#version 300 es
precision highp float;
in vec2 v_local;
in vec2 v_uv;
uniform vec3 u_floorColor;
uniform sampler2D u_height;
uniform vec2 u_simTexelSize;
uniform float u_heightScale;
uniform sampler2D u_textTex;
uniform float u_refractionStrength;
uniform vec3 u_textFloorColor;
uniform float u_causticStrength;
out vec4 outColor;
void main() {
  // Base floor with soft radial vignette.
  float r = length(v_local);
  float vignette = smoothstep(1.2, 0.0, r);
  vec3 col = u_floorColor * (0.55 + 0.45 * vignette);

  // 5-tap sample of the water surface above this floor fragment.
  // Center + 4 neighbors → gradient (for refraction) and Laplacian (for caustics).
  vec2 ts = u_simTexelSize;
  float hC = texture(u_height, v_uv).x;
  float hL = texture(u_height, v_uv - vec2(ts.x, 0.0)).x;
  float hR = texture(u_height, v_uv + vec2(ts.x, 0.0)).x;
  float hD = texture(u_height, v_uv - vec2(0.0, ts.y)).x;
  float hU = texture(u_height, v_uv + vec2(0.0, ts.y)).x;
  vec2 grad = 0.5 * vec2(hR - hL, hU - hD) * u_heightScale;

  // Sample text at refracted position. Negative sign: peaks shift the apparent
  // floor position inward — mimicking a converging lens effect under a bulge.
  vec2 textUv = v_uv - grad * u_refractionStrength;
  float mask = texture(u_textTex, textUv).a;

  // Caustic focus: -Laplacian is positive where the surface is convex-up,
  // which is where a water lens would focus sunlight onto the floor below.
  // In practice this produces bright RINGS around ripple fronts (not bright
  // crests) — the real pool-floor caustic pattern.
  float laplacian = (hL + hR + hU + hD) - 4.0 * hC;
  float focus = max(-laplacian * u_causticStrength, 0.0);

  // Letters always readable at rest, then flare brighter where the caustic
  // bands cross them. Pure additive so strength 0 → exact prior behavior.
  col += u_textFloorColor * mask * (1.0 + focus);

  outColor = vec4(col, 1.0);
}`
