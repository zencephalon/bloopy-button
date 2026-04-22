// Synthesized audio for the water button. No samples — every sound is math.
//
// The sim already knows where and when things happen; audio here is just a
// second view of those same events, parameterized from their coordinates and
// intensity instead of playing back a frozen WAV.
//
// Two voices:
//   tap(uvX, uvY)    — a low sine bloop + short filtered-noise transient.
//                      Pans with uvX; biases pitch with uvY so the front of
//                      the box (nearer) feels bigger.
//   setEnergy(level) — ambient water bed: lowpass-filtered noise (the body of
//                      moving fluid) plus stochastic Minnaert-style "gurgles"
//                      whose spawn rate scales with energy. Quiet at rest,
//                      swells after a splash, fades as the waves decay.
//
// AudioContext is created lazily on the first tap (a guaranteed user gesture),
// so nothing runs until the user actually interacts.

const MASTER_GAIN = 0.22
const TAP_PITCH_HZ = 160            // deep bloop, flat pitch — no sweep
const TAP_PITCH_JITTER = 0.15       // ±15% random detune per tap
const TAP_UV_Y_BIAS = 0.22          // uvY=1 (front) lowers pitch, uvY=0 raises
const TAP_DECAY_S = 0.38
const TAP_NOISE_DECAY_S = 0.05
const HUM_CUTOFF_MIN = 150          // cutoff when energy = 0 (inaudible anyway)
const HUM_CUTOFF_MAX = 1200         // cutoff when energy = 1 — water "opens up"
const HUM_GAIN_SCALE = 0.20         // max contribution to the mix
const HUM_Q = 1.4                   // a touch of resonance in the lowpass for character
const HUM_SMOOTH_S = 0.18           // water-like response time for hum modulation
// Stochastic bubble events ("gurgles") spawned per frame with probability
// proportional to energy. Bandpass-filtered noise bursts rather than sines —
// real bubble pops are mostly broadband content with a soft tonal center, not
// a clean tone. Lower frequency range too: tiny chirps were too musical.
const GURGLE_RATE_AT_FULL = 0.07    // per-frame probability at energy=1 (~4/sec @ 60fps)
const GURGLE_FREQ_MIN = 180         // bandpass center, low end
const GURGLE_FREQ_MAX = 800         // bandpass center, high end
const GURGLE_Q = 8                  // narrow-ish — pitched but still noisy
const GURGLE_DECAY_MIN = 0.04
const GURGLE_DECAY_MAX = 0.10
const GURGLE_GAIN = 0.18            // higher than sine version: noise reads softer per dB

export function createWaterAudio({ reducedMotion = false } = {}) {
  if (reducedMotion) return null
  const AC = window.AudioContext || window.webkitAudioContext
  if (!AC) return null

  let ctx = null
  let master = null
  let noiseBuffer = null
  let humNode = null

  function ensure() {
    if (ctx) {
      if (ctx.state === 'suspended') ctx.resume().catch(() => {})
      return true
    }
    try {
      ctx = new AC()
      master = ctx.createGain()
      master.gain.value = MASTER_GAIN
      master.connect(ctx.destination)
      if (ctx.state === 'suspended') ctx.resume().catch(() => {})
      return true
    } catch {
      ctx = null
      return false
    }
  }

  // A running context is the gate for actually making sound — needed because
  // setEnergy fires every frame and may arrive before the first tap has
  // unlocked the AudioContext.
  function running() {
    return ctx && ctx.state === 'running' && master
  }

  function getNoiseBuffer() {
    if (noiseBuffer) return noiseBuffer
    const len = ctx.sampleRate * 1.5
    noiseBuffer = ctx.createBuffer(1, len, ctx.sampleRate)
    const d = noiseBuffer.getChannelData(0)
    for (let i = 0; i < len; i++) d[i] = Math.random() * 2 - 1
    return noiseBuffer
  }

  function makePanner(uvX) {
    const p = ctx.createStereoPanner()
    p.pan.value = Math.max(-1, Math.min(1, (uvX - 0.5) * 1.6))
    return p
  }

  function tap(uvX = 0.5, uvY = 0.5) {
    if (!ensure() || !running()) return
    const t = ctx.currentTime
    const jitter = 1 + (Math.random() * 2 - 1) * TAP_PITCH_JITTER
    const yBias = 1 - (uvY - 0.5) * TAP_UV_Y_BIAS    // front=lower, back=higher
    const f0 = TAP_PITCH_HZ * jitter * yBias

    // Flat-pitch sine — a clean low bloop. Character comes from the envelope
    // and the noise transient on top, not from a pitch sweep.
    const osc = ctx.createOscillator()
    osc.type = 'sine'
    osc.frequency.value = f0

    const oscGain = ctx.createGain()
    oscGain.gain.setValueAtTime(0, t)
    oscGain.gain.linearRampToValueAtTime(0.9, t + 0.004)
    oscGain.gain.exponentialRampToValueAtTime(0.0001, t + TAP_DECAY_S)

    // Short band-limited noise at onset — the surface "break" that rides on top.
    // Pushed up to ~4× the fundamental so the bass below stays clean; without
    // this the whole thing would sound muffled on small speakers.
    const noise = ctx.createBufferSource()
    noise.buffer = getNoiseBuffer()
    const noiseFilter = ctx.createBiquadFilter()
    noiseFilter.type = 'bandpass'
    noiseFilter.frequency.value = f0 * 4
    noiseFilter.Q.value = 2
    const noiseGain = ctx.createGain()
    noiseGain.gain.setValueAtTime(0.18, t)
    noiseGain.gain.exponentialRampToValueAtTime(0.0001, t + TAP_NOISE_DECAY_S)

    const pan = makePanner(uvX)
    osc.connect(oscGain).connect(pan)
    noise.connect(noiseFilter).connect(noiseGain).connect(pan)
    pan.connect(master)

    osc.start(t);   osc.stop(t + TAP_DECAY_S + 0.05)
    noise.start(t); noise.stop(t + TAP_NOISE_DECAY_S + 0.02)
  }

  // Called every frame with a [0, 1] level derived from recent sim activity.
  // Drives a persistent lowpass-noise bed — both gain and cutoff track energy,
  // so more waves = louder AND brighter water. Also spawns stochastic bubble
  // events ("gurgles") with energy-proportional rate so the bed has actual
  // moments instead of being a featureless drone.
  function setEnergy(level) {
    if (!running()) return
    if (!humNode) {
      const src = ctx.createBufferSource()
      src.buffer = getNoiseBuffer()
      src.loop = true
      const filter = ctx.createBiquadFilter()
      filter.type = 'lowpass'
      filter.Q.value = HUM_Q
      filter.frequency.value = HUM_CUTOFF_MIN
      const gain = ctx.createGain()
      gain.gain.value = 0
      src.connect(filter).connect(gain).connect(master)
      src.start()
      humNode = { src, filter, gain }
    }
    const e = Math.max(0, Math.min(1, level))
    const now = ctx.currentTime
    const cutoff = HUM_CUTOFF_MIN + (HUM_CUTOFF_MAX - HUM_CUTOFF_MIN) * e
    humNode.filter.frequency.setTargetAtTime(cutoff, now, HUM_SMOOTH_S)
    humNode.gain.gain.setTargetAtTime(e * HUM_GAIN_SCALE, now, HUM_SMOOTH_S)

    if (Math.random() < e * GURGLE_RATE_AT_FULL) gurgle()
  }

  // One small bubble — bandpass-filtered noise burst. The bandpass center
  // gives it a perceptual "pitch" without the clean-tone chirpiness of a sine.
  // Center frequency, decay, and pan all randomized per spawn.
  function gurgle() {
    if (!running()) return
    const t = ctx.currentTime
    const f = GURGLE_FREQ_MIN + Math.random() * (GURGLE_FREQ_MAX - GURGLE_FREQ_MIN)
    const decay = GURGLE_DECAY_MIN + Math.random() * (GURGLE_DECAY_MAX - GURGLE_DECAY_MIN)

    const src = ctx.createBufferSource()
    src.buffer = getNoiseBuffer()

    const filter = ctx.createBiquadFilter()
    filter.type = 'bandpass'
    filter.frequency.value = f
    filter.Q.value = GURGLE_Q

    const g = ctx.createGain()
    g.gain.setValueAtTime(0, t)
    g.gain.linearRampToValueAtTime(GURGLE_GAIN, t + 0.003)
    g.gain.exponentialRampToValueAtTime(0.0001, t + decay)

    const pan = ctx.createStereoPanner()
    pan.pan.value = (Math.random() - 0.5) * 1.4

    src.connect(filter).connect(g).connect(pan).connect(master)
    src.start(t)
    src.stop(t + decay + 0.05)
    src.onended = () => {
      try { src.disconnect(); filter.disconnect(); g.disconnect(); pan.disconnect() } catch {}
    }
  }

  function dispose() {
    if (humNode) {
      try { humNode.src.stop() } catch {}
      try {
        humNode.src.disconnect(); humNode.filter.disconnect(); humNode.gain.disconnect()
      } catch {}
      humNode = null
    }
    if (ctx) {
      try { ctx.close() } catch {}
      ctx = null
      master = null
    }
  }

  return { tap, setEnergy, dispose }
}
