// Water-in-a-glass-box button.
//
// The scene is a raised glass box, half-full of colored fluid, tilted ~20° toward
// the viewer so the top surface is the dominant visual. Taps on the button
// produce localized height dips that propagate as radial waves, reflect off the
// walls, and decay over ~2 seconds.
//
// Per frame:
//   1. Drain any pending splats into the height / velocity textures.
//   2. Run N CFL-safe substeps of the shallow-water update.
//   3. Clear the canvas, render: floor → water sides → water surface → glass.
//
// Simulation is on a 128×~48 grid (aspect-matched to the box footprint).
// Surface mesh is 64×64 subdivided. Everything is orthographic.

import {
  SIM_VERT, SIM_HEIGHT, SIM_VELOCITY, SIM_SPLAT, SIM_AMPLITUDE,
  SURFACE_VERT, SURFACE_FRAG,
  SIDES_VERT, SIDES_FRAG,
  GLASS_VERT, GLASS_FRAG,
  FLOOR_VERT, FLOOR_FRAG,
} from './shaders.js'
import {
  makeProgram, createFBO, createDoubleFBO, disposeFBO, disposeDoubleFBO, disposeProgram,
} from './glUtils.js'
import {
  makeFullscreenTriangle, makeSurfaceMesh, makeWallMesh, makeQuad,
  uploadMesh, drawMesh, disposeMesh,
} from './geometry.js'
import {
  mat4Multiply, mat4Perspective, mat4RotX, mat4RotY, mat4Translate,
  vec3TransformMat4Dir, vec3Normalize,
} from './math.js'
import {
  createTextTexture, createEmptyTextTexture, disposeTextTexture,
} from './textTexture.js'
import { createWaterAudio } from './audio.js'

// ────────────── config (tune here for feel) ──────────────

const CONFIG = {
  // Scene.
  pitchDeg: 82,
  yawDeg: 0,              // rotate box around Y so a front corner faces the viewer
  cameraDistance: 4.0,    // closer = stronger perspective taper; far (≥ 10) ≈ ortho
  boxHeight: 0.38,
  boxDepth: 0.52,
  boxWidthFactor: 1.45,   // box world width = boxWidthFactor × canvas aspect × boxHeight
  waterLevel: 0.19,       // half-full
  heightScale: 0.22,      // world-height per unit of sim η (purely visual scale)

  // Simulation.
  simBaseRes: 128,
  surfaceRes: 72,
  wallRes: 48,
  waveSpeed2: 6000,       // cell²/s²; higher = faster-propagating waves
  damping: 0.006,         // per-substep multiplicative damping on velocity
  evaporation: 0.0002,    // per-substep height decay
  simStepsPerFrame: 4,    // fixed substeps; keeps CFL satisfied at 60fps

  // Interaction.
  tapDip: -5,           // negative = push water down at tap point
  tapRadius: 0.005,       // splat σ² (smaller = tighter)
  hoverStrength: 0.025,   // per-frame small perturbations while hovering
  hoverRadius: 0.005,
  initialSplashDip: -0.16,

  // Audio-energy proxy: JS-side estimate of recent wave activity, used to drive
  // the ambient hum without reading back from the GPU. Taps charge it; it
  // decays exponentially to roughly match the sim's ~2s wave dissipation.
  energyPerTap: 1.0,
  energyMax: 1.5,
  energyDecayTau: 0.8,    // seconds

  // Bloop trigger — scan the heightfield each frame for amplitude peaks and
  // fire audio.tap() at every local max above threshold. Decouples bloop from
  // the click event itself: any wave peak makes a sound, including collisions
  // and the initial tap-induced dip. encodeScale of 0.15 lets |η|≤6.7 fit in
  // a byte (taps are -5, leaving headroom for collisions to exceed). Threshold
  // sits low enough to catch collisions between weakened wavefronts; the
  // spatial cooldown radius prevents a single propagating ring from firing
  // dozens of bloops as it sweeps across cells.
  peakAmpEncodeScale: 0.15,
  peakThresholdByte: 40,
  peakSuppressRadius: 20, // cells — bubble of cooldown around each fire location
  peakCooldownMs: 200,    // duration of that bubble
  peakMaxPerFrame: 3,     // sanity cap during chaos

  // Colors.
  waterShallow: [0.55, 0.75, 1.15],    // light cyan-blue (can exceed 1 for glow)
  waterDeep:    [0.18, 0.22, 0.55],    // deep indigo
  skyColor:     [0.75, 0.80, 1.00],    // fresnel reflection tint
  glassTint:    [0.65, 0.80, 1.00],
  floorColor:   [0.10, 0.10, 0.22],
  lightDir:     vec3Normalize([0.3, 1.0, 0.4]),

  // Text rendering. Two placements can coexist, controlled by intensity knobs:
  //   (a) Etched into the water surface (#1+#2): bump + frost + wave-reactive glow.
  //       Set {textBumpAmount, textEtchColor, textGlowStrength} back to nonzero to re-enable.
  //   (b) On the floor, seen through the water (#4): refracted by the surface slope
  //       above each fragment, so ripples wobble the letters.
  textFontWeight: 600,             // bolder than CSS label — etchings need mass
  textHeightFraction: 0.34,        // font size as a fraction of button height
  textLetterSpacingEm: 0.06,       // mirrors CSS .juicy-button letter-spacing

  // (a) Surface etching — disabled for this mode.
  textBumpAmount: 0.0,
  textEtchColor: [0.0, 0.0, 0.0],
  textGlowColor: [1.3, 1.1, 1.6],
  textGlowStrength: 0.0,

  // (b) Floor text, refracted through the water.
  textFloorColor: [0.9, 1.15, 1.7],    // cool violet glow — reads through the water
  textRefractionStrength: 30.0,        // gain on height gradient → UV shift
  textCausticStrength: 40.0,           // gain on -Laplacian → letters flare under caustic rings
  surfaceAlpha: 0.72,                  // water surface opacity (lowered so floor shows)
}

export function createWaterButton(canvas, opts = {}) {
  const gl = canvas.getContext('webgl2', {
    alpha: true,
    premultipliedAlpha: true,
    antialias: true,
    depth: true,
    stencil: false,
    preserveDrawingBuffer: false,
  })
  if (!gl) return null
  if (!gl.getExtension('EXT_color_buffer_float')) return null

  // Compile all programs.
  const prog = {
    simHeight: makeProgram(gl, SIM_VERT, SIM_HEIGHT),
    simVelocity: makeProgram(gl, SIM_VERT, SIM_VELOCITY),
    simSplat: makeProgram(gl, SIM_VERT, SIM_SPLAT),
    simAmplitude: makeProgram(gl, SIM_VERT, SIM_AMPLITUDE),
    surface: makeProgram(gl, SURFACE_VERT, SURFACE_FRAG),
    sides: makeProgram(gl, SIDES_VERT, SIDES_FRAG),
    glass: makeProgram(gl, GLASS_VERT, GLASS_FRAG),
    floor: makeProgram(gl, FLOOR_VERT, FLOOR_FRAG),
  }

  // Upload meshes.
  const meshes = {
    tri: uploadMesh(gl, makeFullscreenTriangle()),
    surface: uploadMesh(gl, makeSurfaceMesh(CONFIG.surfaceRes)),
    wall: uploadMesh(gl, makeWallMesh(CONFIG.wallRes)),
    // Glass walls + floor are built per-resize (they depend on box dimensions).
    glassPanes: [],
    floor: null,
  }

  const state = {
    aspect: 1,
    box: { w: 0, h: CONFIG.boxHeight, d: CONFIG.boxDepth },
    sim: { resX: 0, resZ: 0 },
    heightField: null,
    velocityField: null,
    matrices: { mvp: null, viewDir: [0, 0, -1] },
    pointer: {
      active: false, pressed: false,
      x: 0.5, y: 0.5, prevX: 0.5, prevY: 0.5,
      moveT: 0,
    },
    rafId: 0, active: true,
    lastTime: performance.now(),
    reducedMotion: !!opts.reducedMotion,
    pendingSplats: [],
    energy: 0,
    initialSplashDone: false,
    audioRead: null,        // { fbo, pixels, cooldown } — populated in resize()
    label: opts.label || '',
    fontFamily: opts.fontFamily || 'system-ui, sans-serif',
    textTex: createEmptyTextTexture(gl),
  }

  // Audio is a second view of the same pointer events; null if reduced-motion
  // or no Web Audio support.
  const audio = createWaterAudio({ reducedMotion: state.reducedMotion })

  // ────────────── size-dependent setup ──────────────

  function rebuildGlassMeshes() {
    for (const m of meshes.glassPanes) disposeMesh(gl, m)
    if (meshes.floor) disposeMesh(gl, meshes.floor)

    const W = state.box.w, H = state.box.h, D = state.box.d
    const hx = W / 2, hz = D / 2

    // Glass walls, rectangle corners CCW from lower-left when viewed from outside.
    const panes = [
      // Front (+z), outward normal (0,0,1)
      makeQuad([-hx, 0, hz], [hx, 0, hz], [hx, H, hz], [-hx, H, hz], [0, 0, 1]),
      // Back (-z), outward normal (0,0,-1)
      makeQuad([hx, 0, -hz], [-hx, 0, -hz], [-hx, H, -hz], [hx, H, -hz], [0, 0, -1]),
      // Left (-x), outward normal (-1,0,0)
      makeQuad([-hx, 0, -hz], [-hx, 0, hz], [-hx, H, hz], [-hx, H, -hz], [-1, 0, 0]),
      // Right (+x), outward normal (1,0,0)
      makeQuad([hx, 0, hz], [hx, 0, -hz], [hx, H, -hz], [hx, H, hz], [1, 0, 0]),
    ]
    meshes.glassPanes = panes.map((p) => uploadMesh(gl, p))

    // Floor, CCW when viewed from above (normal +Y).
    const floor = makeQuad(
      [-hx, 0.0001, -hz], [hx, 0.0001, -hz], [hx, 0.0001, hz], [-hx, 0.0001, hz],
      [0, 1, 0],
    )
    meshes.floor = uploadMesh(gl, floor)
  }

  function resize(cssW, cssH, dpr) {
    state.aspect = cssW / cssH
    canvas.width = Math.max(1, Math.round(cssW * dpr))
    canvas.height = Math.max(1, Math.round(cssH * dpr))

    // Box dimensions adapt to the canvas aspect ratio.
    state.box.w = CONFIG.boxWidthFactor * state.aspect * CONFIG.boxHeight
    state.box.h = CONFIG.boxHeight
    state.box.d = CONFIG.boxDepth

    // Sim grid keeps cells square in world units → match box footprint aspect.
    const ratio = state.box.w / state.box.d
    state.sim.resX = CONFIG.simBaseRes
    state.sim.resZ = Math.max(16, Math.round(CONFIG.simBaseRes / ratio))

    if (state.heightField) disposeDoubleFBO(gl, state.heightField)
    if (state.velocityField) disposeDoubleFBO(gl, state.velocityField)
    state.heightField = createDoubleFBO(
      gl, state.sim.resX, state.sim.resZ,
      gl.R16F, gl.RED, gl.HALF_FLOAT, gl.LINEAR,
    )
    state.velocityField = createDoubleFBO(
      gl, state.sim.resX, state.sim.resZ,
      gl.RG16F, gl.RG, gl.HALF_FLOAT, gl.LINEAR,
    )
    if (state.audioRead) disposeFBO(gl, state.audioRead.fbo)
    state.audioRead = {
      fbo: createFBO(
        gl, state.sim.resX, state.sim.resZ,
        gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, gl.NEAREST,
      ),
      pixels: new Uint8Array(state.sim.resX * state.sim.resZ * 4),
      cooldown: new Float32Array(state.sim.resX * state.sim.resZ),
    }

    rebuildGlassMeshes()
    rebuildMatrices()
    rebuildTextTexture()

    // Queue an opening splash so the button greets you with motion.
    if (!state.initialSplashDone && !state.reducedMotion) {
      state.pendingSplats.push({
        kind: 'height', x: 0.5, y: 0.5,
        amount: CONFIG.initialSplashDip, radius: CONFIG.tapRadius * 3,
      })
      state.initialSplashDone = true
    }
  }

  // Regenerated when label, font, or canvas pixel size changes.
  function rebuildTextTexture() {
    disposeTextTexture(gl, state.textTex)
    if (!state.label) {
      state.textTex = createEmptyTextTexture(gl)
      return
    }
    state.textTex = createTextTexture(gl, state.label, {
      pixelWidth: canvas.width,
      pixelHeight: canvas.height,
      fontFamily: state.fontFamily,
      fontWeight: CONFIG.textFontWeight,
      heightFraction: CONFIG.textHeightFraction,
      letterSpacingEm: CONFIG.textLetterSpacingEm,
    })
  }

  function setLabel(label, fontFamily) {
    state.label = label || ''
    if (fontFamily) state.fontFamily = fontFamily
    rebuildTextTexture()
  }

  function rebuildMatrices() {
    // Perspective view. FOV is derived from the tilted-box bounds at the scene
    // origin, so the box fills roughly the same screen area as the old ortho
    // while still getting perspective taper from cameraDistance.
    const pitch = CONFIG.pitchDeg * Math.PI / 180
    const yaw = CONFIG.yawDeg * Math.PI / 180
    const W = state.box.w, H = state.box.h, D = state.box.d

    // After yaw-then-pitch, the screen-space bounds of the box are:
    //   width  = |W cos(yaw)| + |D sin(yaw)|
    //   height = (yaw-projected depth) * sin(pitch) + H * cos(pitch)
    // where yaw-projected depth = |W sin(yaw)| + |D cos(yaw)|.
    const cy = Math.cos(yaw), sy = Math.abs(Math.sin(yaw))
    const projectedW = W * cy + D * sy
    const projectedD = W * sy + D * cy
    const halfYTilted = (H / 2) * Math.cos(pitch) + (projectedD / 2) * Math.sin(pitch)

    // extentY needs to cover vertical bounds AND (when the canvas is narrow)
    // the horizontal bounds divided by aspect.
    const extentY = Math.max(halfYTilted * 1.25, projectedW * 0.55 / state.aspect)

    const dist = CONFIG.cameraDistance
    const fovY = 2 * Math.atan(extentY / dist)
    const proj = mat4Perspective(fovY, state.aspect, 0.01, dist * 4)

    // Compose: yaw, then pitch, then translate scene to z = -dist (camera at origin
    // looking down -Z). tCenter shifts the box so its midpoint sits on the pivot.
    const rotX = mat4RotX(pitch)
    const rotY = mat4RotY(yaw)
    const tCenter = mat4Translate(0, -H / 2, 0)
    const tBack = mat4Translate(0, 0, -dist)
    const view = mat4Multiply(tBack, mat4Multiply(rotX, mat4Multiply(rotY, tCenter)))
    state.matrices.mvp = mat4Multiply(proj, view)

    // Fresnel uses a constant view direction — fine at this scene scale because
    // the angular spread of actual view rays across the box is only a few degrees.
    // (For exact fresnel we'd pass camera world position and compute V per-fragment.)
    const invRot = mat4Multiply(mat4RotY(-yaw), mat4RotX(-pitch))
    state.matrices.viewDir = vec3Normalize(
      vec3TransformMat4Dir([0, 0, -1], invRot),
    )
  }

  // ────────────── sim passes ──────────────

  function blitToFBO(target) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, target.fbo)
    gl.viewport(0, 0, target.w, target.h)
    gl.bindVertexArray(meshes.tri.vao)
    gl.drawArrays(gl.TRIANGLES, 0, 3)
  }

  function runSplat(target, point, color, radius) {
    const aspect = target.w / target.h
    const u = prog.simSplat.uniforms
    gl.useProgram(prog.simSplat.program)
    gl.uniform1i(u.u_target, 0)
    gl.activeTexture(gl.TEXTURE0)
    gl.bindTexture(gl.TEXTURE_2D, target.read.tex)
    gl.uniform1f(u.u_aspect, aspect)
    gl.uniform2f(u.u_point, point[0], point[1])
    gl.uniform3f(u.u_color, color[0], color[1], color[2])
    gl.uniform1f(u.u_radius, radius)
    blitToFBO(target.write)
    target.swap()
  }

  function drainSplats() {
    for (const s of state.pendingSplats) {
      if (s.kind === 'height') {
        runSplat(state.heightField, [s.x, s.y], [s.amount, 0, 0], s.radius)
      } else if (s.kind === 'velocity') {
        runSplat(state.velocityField, [s.x, s.y], [s.vx, s.vy, 0], s.radius)
      }
    }
    state.pendingSplats.length = 0
  }

  function simStep(dt) {
    gl.disable(gl.BLEND)
    gl.disable(gl.DEPTH_TEST)

    // Velocity update first (momentum), reading current height.
    let u = prog.simVelocity.uniforms
    gl.useProgram(prog.simVelocity.program)
    gl.uniform1i(u.u_height, 0)
    gl.uniform1i(u.u_velocity, 1)
    gl.activeTexture(gl.TEXTURE0)
    gl.bindTexture(gl.TEXTURE_2D, state.heightField.read.tex)
    gl.activeTexture(gl.TEXTURE1)
    gl.bindTexture(gl.TEXTURE_2D, state.velocityField.read.tex)
    gl.uniform2f(u.u_texelSize,
      state.velocityField.read.texelSize[0], state.velocityField.read.texelSize[1])
    gl.uniform1f(u.u_dt, dt)
    gl.uniform1f(u.u_waveSpeed2, CONFIG.waveSpeed2)
    gl.uniform1f(u.u_damping, CONFIG.damping)
    blitToFBO(state.velocityField.write)
    state.velocityField.swap()

    // Height update (continuity) using the new velocity.
    u = prog.simHeight.uniforms
    gl.useProgram(prog.simHeight.program)
    gl.uniform1i(u.u_height, 0)
    gl.uniform1i(u.u_velocity, 1)
    gl.activeTexture(gl.TEXTURE0)
    gl.bindTexture(gl.TEXTURE_2D, state.heightField.read.tex)
    gl.activeTexture(gl.TEXTURE1)
    gl.bindTexture(gl.TEXTURE_2D, state.velocityField.read.tex)
    gl.uniform2f(u.u_texelSize,
      state.heightField.read.texelSize[0], state.heightField.read.texelSize[1])
    gl.uniform1f(u.u_dt, dt)
    gl.uniform1f(u.u_evaporation, CONFIG.evaporation)
    blitToFBO(state.heightField.write)
    state.heightField.swap()
  }

  // ────────────── audio peak detection ──────────────

  // Render |η| → small RGBA8 FBO, read it back, find local maxima above
  // threshold, fire one bloop per peak (subject to per-cell cooldown). Keeps
  // audio events tied to the *physical* state of the sim instead of UI events.
  function detectPeaksAndPlay(nowMs) {
    if (!audio || !state.audioRead) return

    const ar = state.audioRead

    // Encode pass.
    gl.disable(gl.BLEND)
    gl.disable(gl.DEPTH_TEST)
    const u = prog.simAmplitude.uniforms
    gl.useProgram(prog.simAmplitude.program)
    gl.activeTexture(gl.TEXTURE0)
    gl.bindTexture(gl.TEXTURE_2D, state.heightField.read.tex)
    gl.uniform1i(u.u_height, 0)
    gl.uniform1f(u.u_scale, CONFIG.peakAmpEncodeScale)
    blitToFBO(ar.fbo)

    // Synchronous readback. Grid is small (~6k cells = 24KB at sim res), so
    // the GPU stall is negligible for a button-sized demo. PBO async readback
    // would be the move if this scaled up.
    gl.readPixels(0, 0, ar.fbo.w, ar.fbo.h, gl.RGBA, gl.UNSIGNED_BYTE, ar.pixels)

    // Scan for strict local maxima above threshold. Asymmetric tiebreaking
    // (>= on the "before" neighbors, > on the "after") guarantees a flat
    // plateau picks exactly one cell instead of zero or many.
    const w = ar.fbo.w, h = ar.fbo.h
    const px = ar.pixels, cd = ar.cooldown
    const thresh = CONFIG.peakThresholdByte
    const cooldownExpiry = nowMs + CONFIG.peakCooldownMs
    const r = CONFIG.peakSuppressRadius, r2 = r * r
    let events = 0
    for (let j = 0; j < h && events < CONFIG.peakMaxPerFrame; j++) {
      for (let i = 0; i < w && events < CONFIG.peakMaxPerFrame; i++) {
        const idx = i + j * w
        const v = px[idx * 4]
        if (v < thresh) continue
        if (nowMs < cd[idx]) continue
        if (i > 0     && px[(idx - 1) * 4] >= v) continue
        if (i < w - 1 && px[(idx + 1) * 4] >  v) continue
        if (j > 0     && px[(idx - w) * 4] >= v) continue
        if (j < h - 1 && px[(idx + w) * 4] >  v) continue
        const uvX = (i + 0.5) / w
        const uvY = (j + 0.5) / h
        audio.tap(uvX, uvY)
        // Suppress every cell within the radius — stops a propagating ring
        // from firing again until its leading edge has escaped the bubble.
        const j0 = Math.max(0, j - r), j1 = Math.min(h - 1, j + r)
        const i0 = Math.max(0, i - r), i1 = Math.min(w - 1, i + r)
        for (let jj = j0; jj <= j1; jj++) {
          const dy = jj - j
          for (let ii = i0; ii <= i1; ii++) {
            const dx = ii - i
            if (dx * dx + dy * dy <= r2) cd[ii + jj * w] = cooldownExpiry
          }
        }
        events++
      }
    }
  }

  // ────────────── scene render ──────────────

  function bindHeightTex(unit) {
    gl.activeTexture(gl.TEXTURE0 + unit)
    gl.bindTexture(gl.TEXTURE_2D, state.heightField.read.tex)
  }

  function renderFloor() {
    const u = prog.floor.uniforms
    gl.useProgram(prog.floor.program)
    gl.uniformMatrix4fv(u.u_mvp, false, state.matrices.mvp)
    gl.uniform3f(u.u_boxSize, state.box.w, state.box.h, state.box.d)
    gl.uniform3f(u.u_floorColor, ...CONFIG.floorColor)

    // Heightfield → refraction offset; text mask → letter shape.
    bindHeightTex(0)
    gl.uniform1i(u.u_height, 0)
    gl.uniform2f(u.u_simTexelSize,
      state.heightField.read.texelSize[0], state.heightField.read.texelSize[1])
    gl.uniform1f(u.u_heightScale, CONFIG.heightScale)

    gl.activeTexture(gl.TEXTURE1)
    gl.bindTexture(gl.TEXTURE_2D, state.textTex.tex)
    gl.uniform1i(u.u_textTex, 1)
    gl.uniform1f(u.u_refractionStrength, CONFIG.textRefractionStrength)
    gl.uniform3f(u.u_textFloorColor, ...CONFIG.textFloorColor)
    gl.uniform1f(u.u_causticStrength, CONFIG.textCausticStrength)

    drawMesh(gl, meshes.floor)
  }

  function renderSides() {
    const u = prog.sides.uniforms
    gl.useProgram(prog.sides.program)
    gl.uniformMatrix4fv(u.u_mvp, false, state.matrices.mvp)
    bindHeightTex(0)
    gl.uniform1i(u.u_height, 0)
    gl.uniform3f(u.u_boxSize, state.box.w, state.box.h, state.box.d)
    gl.uniform1f(u.u_waterLevel, CONFIG.waterLevel)
    gl.uniform1f(u.u_heightScale, CONFIG.heightScale)
    gl.uniform3f(u.u_waterShallow, ...CONFIG.waterShallow)
    gl.uniform3f(u.u_waterDeep, ...CONFIG.waterDeep)

    // 4 walls: (axis, sign)
    const walls = [
      [0, -1], [0, +1], // left, right (axis=0: x fixed, vary z)
      [1, -1], [1, +1], // back, front (axis=1: z fixed, vary x)
    ]
    for (const [axis, sign] of walls) {
      gl.uniform1i(u.u_axis, axis)
      gl.uniform1f(u.u_wallSign, sign)
      drawMesh(gl, meshes.wall)
    }
  }

  function renderSurface() {
    const u = prog.surface.uniforms
    gl.useProgram(prog.surface.program)
    gl.uniformMatrix4fv(u.u_mvp, false, state.matrices.mvp)
    bindHeightTex(0)
    gl.uniform1i(u.u_height, 0)
    gl.uniform2f(u.u_simTexelSize,
      state.heightField.read.texelSize[0], state.heightField.read.texelSize[1])
    gl.uniform3f(u.u_boxSize, state.box.w, state.box.h, state.box.d)
    gl.uniform1f(u.u_waterLevel, CONFIG.waterLevel)
    gl.uniform1f(u.u_heightScale, CONFIG.heightScale)
    gl.uniform3f(u.u_viewDir, ...state.matrices.viewDir)
    gl.uniform3f(u.u_lightDir, ...CONFIG.lightDir)
    gl.uniform3f(u.u_waterShallow, ...CONFIG.waterShallow)
    gl.uniform3f(u.u_waterDeep, ...CONFIG.waterDeep)
    gl.uniform3f(u.u_skyColor, ...CONFIG.skyColor)

    // Text etching: mask + tunables. Bound on TEXTURE1 so it doesn't collide
    // with the height field on TEXTURE0.
    gl.activeTexture(gl.TEXTURE1)
    gl.bindTexture(gl.TEXTURE_2D, state.textTex.tex)
    gl.uniform1i(u.u_textTex, 1)
    gl.uniform2f(u.u_textTexelSize,
      state.textTex.texelSize[0], state.textTex.texelSize[1])
    gl.uniform1f(u.u_textBumpAmount, CONFIG.textBumpAmount)
    gl.uniform3f(u.u_textEtchColor, ...CONFIG.textEtchColor)
    gl.uniform3f(u.u_textGlowColor, ...CONFIG.textGlowColor)
    gl.uniform1f(u.u_textGlowStrength, CONFIG.textGlowStrength)
    gl.uniform1f(u.u_surfaceAlpha, CONFIG.surfaceAlpha)

    drawMesh(gl, meshes.surface)
  }

  function renderGlass() {
    const u = prog.glass.uniforms
    gl.useProgram(prog.glass.program)
    gl.uniformMatrix4fv(u.u_mvp, false, state.matrices.mvp)
    gl.uniform3f(u.u_viewDir, ...state.matrices.viewDir)
    gl.uniform3f(u.u_glassTint, ...CONFIG.glassTint)
    gl.uniform1f(u.u_boxHeight, state.box.h)
    for (const m of meshes.glassPanes) drawMesh(gl, m)
  }

  function render() {
    gl.bindFramebuffer(gl.FRAMEBUFFER, null)
    gl.viewport(0, 0, canvas.width, canvas.height)
    gl.clearColor(0, 0, 0, 0)
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT)

    // Opaque floor with depth write — other layers depth-test but don't write.
    gl.enable(gl.DEPTH_TEST)
    gl.depthMask(true)
    gl.disable(gl.BLEND)
    renderFloor()

    // Transparent water + glass, premultiplied alpha, depth-test only.
    gl.depthMask(false)
    gl.enable(gl.BLEND)
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA)

    renderSides()
    renderSurface()
    renderGlass()
  }

  // ────────────── interaction ──────────────

  function queueTap(x, y) {
    state.pendingSplats.push({
      kind: 'height', x, y,
      amount: CONFIG.tapDip, radius: CONFIG.tapRadius,
    })
    state.energy = Math.min(CONFIG.energyMax, state.energy + CONFIG.energyPerTap)
  }

  function queueHoverPerturbation(x, y, dx, dy) {
    // Hover drags dent the surface slightly + impart velocity in drag direction.
    const speed = Math.hypot(dx, dy)
    if (speed < 0.001) return
    state.pendingSplats.push({
      kind: 'height', x, y,
      amount: -CONFIG.hoverStrength * Math.min(speed * 8, 1.0),
      radius: CONFIG.hoverRadius,
    })
    state.pendingSplats.push({
      kind: 'velocity', x, y,
      vx: dx * 8, vy: dy * 8,
      radius: CONFIG.hoverRadius,
    })
  }

  // ────────────── frame loop ──────────────

  function frame() {
    if (!state.active) { state.rafId = 0; return }

    const now = performance.now()
    let dt = (now - state.lastTime) / 1000
    dt = Math.min(dt, 1 / 30)
    state.lastTime = now

    drainSplats()

    const subDt = dt / CONFIG.simStepsPerFrame
    for (let i = 0; i < CONFIG.simStepsPerFrame; i++) simStep(subDt)

    // Decay the audio energy estimate and push it to the hum voice. Normalize
    // against energyMax so audio receives a [0, 1] level regardless of cap.
    state.energy *= Math.exp(-dt / CONFIG.energyDecayTau)
    if (audio) {
      detectPeaksAndPlay(now)
      audio.setEnergy(state.energy / CONFIG.energyMax)
    }

    render()

    state.rafId = requestAnimationFrame(frame)
  }

  function start() {
    if (state.rafId) return
    state.lastTime = performance.now()
    state.rafId = requestAnimationFrame(frame)
  }
  function stop() {
    if (state.rafId) cancelAnimationFrame(state.rafId)
    state.rafId = 0
  }
  function setActive(a) { state.active = a; if (a) start(); else stop() }

  // Pointer API — coords are uv in [0,1], y is GL-up (already flipped by caller).
  function pointerMove(x, y) {
    const p = state.pointer
    const dx = x - p.x, dy = y - p.y
    p.prevX = p.x; p.prevY = p.y
    p.x = x; p.y = y
    if (!p.active) return
    // Map button-uv (0..1) into sim-uv — identical since we splat in the square sim space
    // and the sim grid matches the box aspect.
    queueHoverPerturbation(x, y, dx, dy)
  }
  function pointerEnter(x, y) {
    state.pointer.active = true
    state.pointer.x = state.pointer.prevX = x
    state.pointer.y = state.pointer.prevY = y
  }
  function pointerLeave() {
    state.pointer.active = false
    state.pointer.pressed = false
  }
  function pointerPress(x, y) {
    state.pointer.pressed = true
    queueTap(x, y)
    // Note: bloop comes from peak detection in the frame loop, not from here —
    // a tap is just one source of peaks alongside wave collisions.
    const release = () => {
      state.pointer.pressed = false
      window.removeEventListener('pointerup', release)
      window.removeEventListener('pointercancel', release)
    }
    window.addEventListener('pointerup', release)
    window.addEventListener('pointercancel', release)
  }

  start()

  return {
    resize, setActive, setLabel,
    pointerMove, pointerEnter, pointerLeave, pointerPress,
    dispose() {
      stop()
      if (audio) audio.dispose()
      if (state.audioRead) disposeFBO(gl, state.audioRead.fbo)
      if (state.heightField) disposeDoubleFBO(gl, state.heightField)
      if (state.velocityField) disposeDoubleFBO(gl, state.velocityField)
      disposeMesh(gl, meshes.tri)
      disposeMesh(gl, meshes.surface)
      disposeMesh(gl, meshes.wall)
      for (const m of meshes.glassPanes) disposeMesh(gl, m)
      if (meshes.floor) disposeMesh(gl, meshes.floor)
      disposeTextTexture(gl, state.textTex)
      for (const p of Object.values(prog)) disposeProgram(gl, p)
    },
  }
}
