// Mesh builders. All meshes return { buffer (interleaved), indices, vertexCount, attribStride, attribs }.
// We lay out a single VBO per mesh; the attributes array tells the VAO how to interpret it.

// Full-screen triangle (for sim passes). Clip space.
export function makeFullscreenTriangle() {
  return {
    buffer: new Float32Array([-1, -1, 3, -1, -1, 3]),
    indices: null,
    vertexCount: 3,
    stride: 2 * 4,
    attribs: [{ location: 0, size: 2, offset: 0 }], // a_pos
  }
}

// Subdivided plane for the water surface. Attribute: (localX, localZ) in [-0.5, 0.5].
// Each cell → 2 triangles.
export function makeSurfaceMesh(N) {
  const verts = new Float32Array(N * N * 2)
  let p = 0
  for (let z = 0; z < N; z++) {
    for (let x = 0; x < N; x++) {
      verts[p++] = x / (N - 1) - 0.5
      verts[p++] = z / (N - 1) - 0.5
    }
  }
  const indices = new Uint16Array((N - 1) * (N - 1) * 6)
  let i = 0
  for (let z = 0; z < N - 1; z++) {
    for (let x = 0; x < N - 1; x++) {
      const a = z * N + x
      const b = a + 1
      const c = a + N
      const d = c + 1
      indices[i++] = a; indices[i++] = c; indices[i++] = b
      indices[i++] = b; indices[i++] = c; indices[i++] = d
    }
  }
  return {
    buffer: verts,
    indices,
    vertexCount: indices.length,
    stride: 2 * 4,
    attribs: [{ location: 0, size: 2, offset: 0 }], // a_local
  }
}

// Tessellated wall mesh. One wall = strip of N_t quads along the free axis.
// Attribute a_data = (t ∈ [-0.5, 0.5], edge ∈ {0, 1}).
// edge=0 is bottom (y=0), edge=1 is top (y follows heightfield).
// The axis, wall sign, and mapping to heightfield UV happen in the vertex shader via uniforms.
export function makeWallMesh(Nt) {
  const verts = new Float32Array((Nt + 1) * 2 * 2)
  let p = 0
  for (let i = 0; i <= Nt; i++) {
    const t = i / Nt - 0.5
    verts[p++] = t; verts[p++] = 0   // bottom
    verts[p++] = t; verts[p++] = 1   // top
  }
  const indices = new Uint16Array(Nt * 6)
  let k = 0
  for (let i = 0; i < Nt; i++) {
    const bl = i * 2
    const tl = bl + 1
    const br = bl + 2
    const tr = bl + 3
    indices[k++] = bl; indices[k++] = br; indices[k++] = tl
    indices[k++] = tl; indices[k++] = br; indices[k++] = tr
  }
  return {
    buffer: verts,
    indices,
    vertexCount: indices.length,
    stride: 2 * 4,
    attribs: [{ location: 0, size: 2, offset: 0 }], // a_data
  }
}

// A single flat quad with position + normal. Used per glass wall and for the floor.
// Given 4 corners (p0..p3, ccw from lower-left) and a normal.
export function makeQuad(p0, p1, p2, p3, normal) {
  const buf = new Float32Array(6 * (3 + 3)) // 6 verts × (pos3 + nrm3)
  const tri = [p0, p1, p2, p0, p2, p3]
  let p = 0
  for (const v of tri) {
    buf[p++] = v[0]; buf[p++] = v[1]; buf[p++] = v[2]
    buf[p++] = normal[0]; buf[p++] = normal[1]; buf[p++] = normal[2]
  }
  return {
    buffer: buf,
    indices: null,
    vertexCount: 6,
    stride: 6 * 4,
    attribs: [
      { location: 0, size: 3, offset: 0 },      // a_pos
      { location: 1, size: 3, offset: 3 * 4 },  // a_normal
    ],
  }
}

export function uploadMesh(gl, mesh) {
  const vao = gl.createVertexArray()
  gl.bindVertexArray(vao)
  const vbo = gl.createBuffer()
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo)
  gl.bufferData(gl.ARRAY_BUFFER, mesh.buffer, gl.STATIC_DRAW)
  for (const a of mesh.attribs) {
    gl.enableVertexAttribArray(a.location)
    gl.vertexAttribPointer(a.location, a.size, gl.FLOAT, false, mesh.stride, a.offset)
  }
  let ibo = null
  if (mesh.indices) {
    ibo = gl.createBuffer()
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo)
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.indices, gl.STATIC_DRAW)
  }
  gl.bindVertexArray(null)
  return { vao, vbo, ibo, vertexCount: mesh.vertexCount, indexed: !!mesh.indices }
}

export function drawMesh(gl, uploaded) {
  gl.bindVertexArray(uploaded.vao)
  if (uploaded.indexed) {
    gl.drawElements(gl.TRIANGLES, uploaded.vertexCount, gl.UNSIGNED_SHORT, 0)
  } else {
    gl.drawArrays(gl.TRIANGLES, 0, uploaded.vertexCount)
  }
}

export function disposeMesh(gl, uploaded) {
  gl.deleteBuffer(uploaded.vbo)
  if (uploaded.ibo) gl.deleteBuffer(uploaded.ibo)
  gl.deleteVertexArray(uploaded.vao)
}
