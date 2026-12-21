import {$, COLOR, Recording, Photo} from './run.js'

const still = matchMedia('(prefers-reduced-motion: reduce)').matches
const source = new Recording('data/')
const run = await (await source.get('run.json')).json()
const frames = run.frames
const pad = i => String(i).padStart(4, '0')

/* Run a job once its element is near the screen. */
const near = (el, job) => new IntersectionObserver((seen, watch) => {
  if (seen.some(s => s.isIntersecting)) { watch.disconnect(); job() }
}, {rootMargin: '700px'}).observe(el)

/* ---------- Opening: the rover's own view, with the landmarks it follows ---------- */
{
  const first = 290, count = 72, shots = [], c = $('hero'), x = c.getContext('2d')
  let at = 0, clock = 0, last, visible = true
  const load = async i => {
    const [photo, marks] = await Promise.all([
      source.get(`hero/${pad(i)}.webp`).then(r => r.blob()).then(createImageBitmap), source.marks(i)])
    return {photo, flow: marks[3]}
  }
  const draw = (fade = 1) => {
    const shot = shots[at], w = c.clientWidth, h = c.clientHeight, dpr = Math.min(devicePixelRatio, 2)
    if (!shot || !w) return
    if (c.width !== Math.round(w*dpr) || c.height !== Math.round(h*dpr)) { c.width = Math.round(w*dpr); c.height = Math.round(h*dpr) }
    x.setTransform(dpr, 0, 0, dpr, 0, 0)
    x.fillStyle = '#161616'; x.fillRect(0, 0, w, h)
    // Horizon sits just below the words. The photo's sky continues the page's.
    const side = Math.max(w, h*.75), left = (w-side)/2, top = Math.max(h*.58-side*.285, h-side), k = side/1024
    x.globalAlpha = fade
    x.drawImage(shot.photo, left, top, side, side)
    x.strokeStyle = COLOR.est; x.lineWidth = Math.max(1.4, w/900); x.lineCap = 'round'
    const f = shot.flow
    x.beginPath()
    for (let i = 0; i < f.length; i += 4) {
      if (f[i+3] < 330) continue
      x.moveTo(left+f[i]*k, top+f[i+1]*k); x.lineTo(left+f[i+2]*k, top+f[i+3]*k)
    }
    x.stroke()
    x.globalAlpha = 1
  }
  new ResizeObserver(() => draw()).observe(c)
  new IntersectionObserver(s => { visible = s[s.length-1].isIntersecting }).observe(c)
  shots.push(await load(first))
  draw()
  if (!still) {
    const tick = now => {
      const dt = Math.min(.1, (now-(last ?? now))/1000)
      last = now
      if (visible && shots.length > 12) {
        clock += dt*9
        if (clock >= 1) {
          clock %= 1
          // Wait at the end of what has arrived, then start over.
          if (at < shots.length-1) at++
          else if (shots.length === count) at = 0
          draw(shots.length === count ? Math.min(1, (at+1)/5, (count-at)/5) : 1)
        }
      }
      requestAnimationFrame(tick)
    }
    requestAnimationFrame(tick)
    ;(async () => {
      // Two at a time, so the photos further down never wait behind these.
      for (let i = first+1; i < first+count; i += 2) {
        const batch = Array.from({length: Math.min(2, first+count-i)}, (_, j) => load(i+j))
        shots.push(...await Promise.all(batch))
      }
    })().catch(() => {}) // the opening still works as a still photo
  }
}

/* ---------- The 3D map, building itself while it is on screen ---------- */
near($('scene'), async () => {
  try {
    const [{World}] = await Promise.all([import('./world.js'), source.open(), document.fonts.load('600 60px Schola')])
    const world = new World($('scene'), {frames, map: source.map, embed: true})
    let i = -1, clock = 0, last, playing = !still, visible = false, busy = false
    const show = async n => {
      i = n
      const f = frames[i]
      world.show(i)
      $('error').textContent = f.err.toFixed(2)
      $('distance').textContent = f.d.toFixed(0)
      busy = true
      try {
        const {left} = await source.frame(i)
        if (n === i) world.photoFrom(left)
        for (let k = 1; k <= 6; k++) if (i+k < frames.length) source.frame(i+k).catch(() => {})
      } catch {} finally { busy = false } // the map still moves if one photo is missing
    }
    const button = () => { $('tour').textContent = playing ? 'Pause' : 'Play' }
    $('tour').addEventListener('click', () => { playing = !playing; button() })
    $('views').addEventListener('click', e => { if (e.target.dataset.view) world.setView(e.target.dataset.view) })
    new IntersectionObserver(s => { visible = s.at(-1).isIntersecting }).observe($('scene'))
    button()
    await show(still ? 640 : 40)
    $('loading').classList.add('done')
    const tick = now => {
      const dt = Math.min(.1, (now-(last ?? now))/1000)
      last = now
      if (visible) {
        if (playing) clock += dt*14
        if (clock >= 1 && !busy) { show(i+1 < frames.length ? i+1 : 40); clock = 0 }
        world.draw(dt)
      }
      requestAnimationFrame(tick)
    }
    requestAnimationFrame(tick)
  } catch (e) { $('loading').textContent = 'The map could not be loaded. '+e.message; throw e }
})

/* ---------- The first three steps ---------- */
const say = id => text => { $(id).textContent = text }
async function photo(id, frame, options) {
  const p = new Photo($(id), {room: w => w*.7, ...options})
  p.show(await source.frame(frame), frames[frame])
  return p
}
near($('look'), () => photo('look', 200, {mode: 'features', say: say('look-say')}))
near($('eyes2'), () => photo('eyes2', 480, {mode: 'stereo', say: say('eyes-say')}))
near($('step'), async () => {
  const [p, before] = await Promise.all([photo('step', 300, {mode: 'flow', say: say('step-say')}), source.frame(299)])
  $('blink').addEventListener('click', () => {
    p.before = p.before ? null : before.left
    $('blink').textContent = p.before ? 'Show the photo after' : 'Show the photo before'
    $('blink').setAttribute('aria-pressed', !!p.before)
    p.draw()
  })
})

/* ---------- The path, to scale, from above and from the side ---------- */
{
  const c = $('map'), slider = $('drive')
  // Along the drive, across it, and height, all in metres.
  const est = frames.map(f => [-f.p[2], f.p[0], f.p[1]]), ref = frames.map(f => [-f.truth[2], f.truth[0], f.truth[1]])
  const all = [...est, ...ref], range = k => [Math.min(...all.map(p => p[k])), Math.max(...all.map(p => p[k]))]
  const [a0, a1] = range(0), bands = [['Seen from above', 1, 1], ['Seen from the side', 2, -1]]
  const draw = () => {
    const w = c.clientWidth, i = +slider.value, dpr = Math.min(devicePixelRatio, 2)
    if (!w) return
    const edge = 22, k = (w-2*edge)/(a1-a0), sizes = bands.map(([, j]) => { const [l, u] = range(j); return Math.max(70, (u-l)*k) })
    const h = sizes[0]+sizes[1]+170
    c.style.height = h+'px'; c.width = w*dpr; c.height = h*dpr
    const x = c.getContext('2d')
    x.scale(dpr, dpr); x.font = '16px Schola'; x.lineJoin = 'round'
    let y0 = 56
    bands.forEach(([name, j, sign], b) => {
      const [l, u] = range(j), X = p => edge+(p[0]-a0)*k, mid = y0+sizes[b]/2, Y = p => mid+sign*(p[j]-(l+u)/2)*k
      x.fillStyle = COLOR.dust; x.fillText(name, edge, y0-26)
      for (const [path, color, width] of [[ref, COLOR.ref, 5], [est, COLOR.est, 2]]) {
        x.globalAlpha = .28; x.strokeStyle = color; x.lineWidth = width
        for (const end of [frames.length-1, i]) {
          x.beginPath()
          for (let n = 0; n <= end; n++) x[n ? 'lineTo' : 'moveTo'](X(path[n]), Y(path[n]))
          x.stroke(); x.globalAlpha = 1
        }
      }
      x.fillStyle = COLOR.ref; x.beginPath(); x.arc(X(ref[i]), Y(ref[i]), 6, 0, 7); x.fill()
      x.fillStyle = COLOR.est; x.beginPath(); x.arc(X(est[i]), Y(est[i]), 6, 0, 7); x.fill()
      y0 += sizes[b]+66
    })
    // Key and scale
    x.fillStyle = COLOR.sun
    let u = edge
    for (const [name, color] of [["Rover's estimate", COLOR.est], ['True path', COLOR.ref]]) {
      x.fillStyle = color; x.fillRect(u, h-24, 20, 4)
      x.fillStyle = COLOR.sun; x.fillText(name, u+28, h-16); u += 52+x.measureText(name).width
    }
    if (w > 480) {
      x.textAlign = 'right'; x.fillText('50 m', w-edge-50*k-10, h-16); x.textAlign = 'left'
      x.fillRect(w-edge-50*k, h-22, 50*k, 2)
    }
    const f = frames[i], up = Math.abs(f.p[1]-f.truth[1])
    $('map-say').textContent = `After ${f.d.toFixed(0)} m, the estimate is ${f.err.toFixed(2)} m from the truth`+
      (i === frames.length-1 ? `. Most of that is height: ${up.toFixed(1)} m.` : '.')
    slider.setAttribute('aria-valuetext', `${f.d.toFixed(0)} metres driven`)
  }
  slider.addEventListener('input', draw)
  new ResizeObserver(draw).observe(c.parentElement)
  document.fonts.load('16px Schola').then(draw)
}
