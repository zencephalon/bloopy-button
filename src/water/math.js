// Minimal 4x4 matrix + vec3 utilities. Column-major (OpenGL convention).
// m[col * 4 + row]

export function mat4Identity() {
  const m = new Float32Array(16)
  m[0] = m[5] = m[10] = m[15] = 1
  return m
}

export function mat4Multiply(a, b) {
  const out = new Float32Array(16)
  for (let col = 0; col < 4; col++) {
    for (let row = 0; row < 4; row++) {
      let s = 0
      for (let k = 0; k < 4; k++) s += a[k * 4 + row] * b[col * 4 + k]
      out[col * 4 + row] = s
    }
  }
  return out
}

export function mat4Ortho(l, r, b, t, n, f) {
  const m = new Float32Array(16)
  m[0] = 2 / (r - l)
  m[5] = 2 / (t - b)
  m[10] = -2 / (f - n)
  m[12] = -(r + l) / (r - l)
  m[13] = -(t + b) / (t - b)
  m[14] = -(f + n) / (f - n)
  m[15] = 1
  return m
}

// Standard GL perspective. Looks down -Z; near/far are positive distances.
export function mat4Perspective(fovY, aspect, near, far) {
  const f = 1 / Math.tan(fovY / 2)
  const nf = 1 / (near - far)
  const m = new Float32Array(16)
  m[0] = f / aspect
  m[5] = f
  m[10] = (far + near) * nf
  m[11] = -1
  m[14] = 2 * far * near * nf
  return m
}

// Rotation around X axis. Positive angle rotates +Y toward +Z.
export function mat4RotX(a) {
  const c = Math.cos(a), s = Math.sin(a)
  const m = mat4Identity()
  m[5] = c;  m[6] = s
  m[9] = -s; m[10] = c
  return m
}

// Rotation around Y axis. Positive angle rotates +Z toward +X.
export function mat4RotY(a) {
  const c = Math.cos(a), s = Math.sin(a)
  const m = mat4Identity()
  m[0] = c;  m[2] = -s
  m[8] = s;  m[10] = c
  return m
}

export function mat4Translate(x, y, z) {
  const m = mat4Identity()
  m[12] = x; m[13] = y; m[14] = z
  return m
}

// Transform vec3 by mat4 (treats as point, w=1, then drops w).
export function vec3TransformMat4(v, m) {
  const x = v[0], y = v[1], z = v[2]
  return [
    m[0] * x + m[4] * y + m[8] * z + m[12],
    m[1] * x + m[5] * y + m[9] * z + m[13],
    m[2] * x + m[6] * y + m[10] * z + m[14],
  ]
}

// Transform direction (ignores translation).
export function vec3TransformMat4Dir(v, m) {
  const x = v[0], y = v[1], z = v[2]
  return [
    m[0] * x + m[4] * y + m[8] * z,
    m[1] * x + m[5] * y + m[9] * z,
    m[2] * x + m[6] * y + m[10] * z,
  ]
}

export function vec3Normalize(v) {
  const len = Math.hypot(v[0], v[1], v[2]) || 1
  return [v[0] / len, v[1] / len, v[2] / len]
}
