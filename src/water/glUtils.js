// Shader compile + program link + uniform location caching.
// Framebuffer helpers for simulation passes.

export function compile(gl, type, src) {
  const s = gl.createShader(type)
  gl.shaderSource(s, src)
  gl.compileShader(s)
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(s)
    gl.deleteShader(s)
    throw new Error('Shader compile failed:\n' + log + '\n---\n' + src)
  }
  return s
}

export function makeProgram(gl, vertSrc, fragSrc) {
  const v = compile(gl, gl.VERTEX_SHADER, vertSrc)
  const f = compile(gl, gl.FRAGMENT_SHADER, fragSrc)
  const program = gl.createProgram()
  gl.attachShader(program, v)
  gl.attachShader(program, f)
  gl.linkProgram(program)
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(program)
    gl.deleteProgram(program)
    throw new Error('Program link failed:\n' + log)
  }
  gl.deleteShader(v)
  gl.deleteShader(f)
  const uniforms = {}
  const n = gl.getProgramParameter(program, gl.ACTIVE_UNIFORMS)
  for (let i = 0; i < n; i++) {
    const info = gl.getActiveUniform(program, i)
    uniforms[info.name] = gl.getUniformLocation(program, info.name)
  }
  return { program, uniforms }
}

export function disposeProgram(gl, p) {
  gl.deleteProgram(p.program)
}

// Single-target FBO, float render target. Returns { tex, fbo, w, h, texelSize }.
export function createFBO(gl, w, h, internalFormat, format, type, filter) {
  const tex = gl.createTexture()
  gl.bindTexture(gl.TEXTURE_2D, tex)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)
  gl.texImage2D(gl.TEXTURE_2D, 0, internalFormat, w, h, 0, format, type, null)
  const fbo = gl.createFramebuffer()
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo)
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0)
  gl.viewport(0, 0, w, h)
  gl.clearColor(0, 0, 0, 0)
  gl.clear(gl.COLOR_BUFFER_BIT)
  return { tex, fbo, w, h, texelSize: [1 / w, 1 / h] }
}

// Ping-pong pair for simulation state. Swap after each write.
export function createDoubleFBO(gl, w, h, internalFormat, format, type, filter) {
  let a = createFBO(gl, w, h, internalFormat, format, type, filter)
  let b = createFBO(gl, w, h, internalFormat, format, type, filter)
  return {
    get read() { return a },
    get write() { return b },
    swap() { const t = a; a = b; b = t },
    w, h,
  }
}

export function disposeFBO(gl, f) {
  gl.deleteTexture(f.tex)
  gl.deleteFramebuffer(f.fbo)
}

export function disposeDoubleFBO(gl, d) {
  disposeFBO(gl, d.read)
  disposeFBO(gl, d.write)
}
