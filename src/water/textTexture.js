// Canvas2D-backed text texture. The surface shader samples this as an etching
// mask: alpha > 0 where a letter covers the fragment, zero elsewhere. A small
// gradient around letter edges is used to perturb the water-surface normal for
// the debossed look.
//
// Regenerated on resize (aspect changes) and on label changes.

export function createTextTexture(gl, label, opts) {
  const { pixelWidth, pixelHeight, fontFamily, fontWeight, letterSpacingEm, heightFraction } = opts
  const canvas = document.createElement('canvas')
  canvas.width = Math.max(1, pixelWidth)
  canvas.height = Math.max(1, pixelHeight)
  const ctx = canvas.getContext('2d')
  drawLabel(ctx, label, { fontFamily, fontWeight, letterSpacingEm, heightFraction })

  const tex = gl.createTexture()
  gl.bindTexture(gl.TEXTURE_2D, tex)
  // Canvas y=0 is top. Keeping FLIP_Y=false means GL-UV (u,0) samples the top
  // row of the canvas. The surface shader's v_local.y=0 is the BACK of the box,
  // which renders at the top of the screen — so letter tops end up at the top
  // of the screen when read by the viewer. No flip needed.
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false)
  gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false)
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, canvas)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)
  gl.generateMipmap(gl.TEXTURE_2D)

  return {
    tex,
    w: canvas.width,
    h: canvas.height,
    texelSize: [1 / canvas.width, 1 / canvas.height],
  }
}

// 1×1 fully-transparent placeholder. Kept bound when there's no label so the
// surface shader can sample unconditionally without branching.
export function createEmptyTextTexture(gl) {
  const tex = gl.createTexture()
  gl.bindTexture(gl.TEXTURE_2D, tex)
  gl.texImage2D(
    gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE,
    new Uint8Array([0, 0, 0, 0]),
  )
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)
  return { tex, w: 1, h: 1, texelSize: [1, 1] }
}

export function disposeTextTexture(gl, t) {
  if (t && t.tex) gl.deleteTexture(t.tex)
}

function drawLabel(ctx, label, { fontFamily, fontWeight, letterSpacingEm, heightFraction }) {
  const W = ctx.canvas.width
  const H = ctx.canvas.height
  ctx.clearRect(0, 0, W, H)
  const fontSize = Math.max(8, Math.round(H * heightFraction))
  ctx.font = `${fontWeight} ${fontSize}px ${fontFamily}`
  ctx.fillStyle = 'white'
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  // letterSpacing is supported in modern Chromium/WebKit; a no-op in older Firefox.
  if ('letterSpacing' in ctx) ctx.letterSpacing = `${fontSize * letterSpacingEm}px`
  ctx.fillText(label, W / 2, H / 2)
}
