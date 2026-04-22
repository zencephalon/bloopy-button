import { useEffect, useRef } from 'react'
import { createWaterButton } from './water/waterButton.js'
import './JuicyButton.css'

export function JuicyButton({ children, onClick, ...rest }) {
  const buttonRef = useRef(null)
  const canvasRef = useRef(null)
  const simRef = useRef(null)
  const label = typeof children === 'string' ? children : String(children ?? '')

  useEffect(() => {
    const canvas = canvasRef.current
    const button = buttonRef.current
    if (!canvas || !button) return

    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    const fontFamily = getComputedStyle(button).fontFamily
    const sim = createWaterButton(canvas, { reducedMotion, label, fontFamily })
    if (!sim) return // WebGL2 unsupported → CSS fallback
    simRef.current = sim

    const resize = () => {
      const rect = button.getBoundingClientRect()
      const dpr = Math.min(window.devicePixelRatio || 1, 2)
      sim.resize(rect.width, rect.height, dpr)
    }
    resize()

    const ro = new ResizeObserver(resize)
    ro.observe(button)

    const io = new IntersectionObserver(
      ([entry]) => sim.setActive(entry.isIntersecting),
      { threshold: 0 },
    )
    io.observe(button)

    // Top-down UV. The sim's surface uv.y=0 is the BACK of the box; uv.y=1 is the
    // FRONT. With the camera tilted down, the box front renders near the bottom
    // of the button, so bottom-of-button (clientY near height) → front → uv.y=1.
    const uvFromEvent = (e) => {
      const rect = button.getBoundingClientRect()
      return [
        (e.clientX - rect.left) / rect.width,
        (e.clientY - rect.top) / rect.height,
      ]
    }

    const onMove = (e) => { const [x, y] = uvFromEvent(e); sim.pointerMove(x, y) }
    const onEnter = (e) => { const [x, y] = uvFromEvent(e); sim.pointerEnter(x, y) }
    const onLeave = () => sim.pointerLeave()
    const onDown = (e) => { const [x, y] = uvFromEvent(e); sim.pointerPress(x, y) }

    button.addEventListener('pointermove', onMove)
    button.addEventListener('pointerenter', onEnter)
    button.addEventListener('pointerleave', onLeave)
    button.addEventListener('pointerdown', onDown)

    return () => {
      ro.disconnect()
      io.disconnect()
      button.removeEventListener('pointermove', onMove)
      button.removeEventListener('pointerenter', onEnter)
      button.removeEventListener('pointerleave', onLeave)
      button.removeEventListener('pointerdown', onDown)
      sim.dispose()
      simRef.current = null
    }
  }, [])

  // Update the etched label when children change without rebuilding the sim.
  useEffect(() => {
    const sim = simRef.current
    const button = buttonRef.current
    if (!sim || !button) return
    sim.setLabel(label, getComputedStyle(button).fontFamily)
  }, [label])

  return (
    <button
      ref={buttonRef}
      className="juicy-button"
      onClick={onClick}
      {...rest}
    >
      <canvas ref={canvasRef} aria-hidden="true" />
      <span className="juicy-label">{children}</span>
    </button>
  )
}
