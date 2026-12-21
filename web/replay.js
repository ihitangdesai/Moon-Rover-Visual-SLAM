import {$, comma, Recording, Photo} from './run.js'
import {World} from './world.js'
import {Timeline} from './timeline.js'

/* ---------- Wiring ---------- */
const params = new URLSearchParams(location.search)
let source, world, photo, timeline, current = -1, playing = false, clock = 0, speed = 1, busy = false

function numbers(i) {
  const f = source.run.frames[i], c = f.counts
  $('error').textContent = f.err.toFixed(2)
  $('distance').textContent = f.d.toFixed(0)
  $('move').textContent = i ? (f.move*100).toFixed(1)+' cm' : 'Start'
  $('move-error').textContent = i ? (f.moveErr*1000).toFixed(1)+' mm' : '0'
  $('turn').textContent = i ? f.turn.toFixed(3)+'°' : 'Start'
  $('turn-error').textContent = i ? f.turnErr.toFixed(3)+'°' : '0'
  const rows = [['Landmarks spotted', c[0]], ['Seen by both cameras', c[2]], ['Seen again since last photo', c[3]], ['Used to measure movement', c[5]]]
  $('funnel').replaceChildren(...rows.flatMap(([name, n]) => {
    const t = document.createElement('dt'), d = document.createElement('dd'), bar = document.createElement('i')
    t.textContent = name
    bar.style.width = `calc((100% - 62px)*${n/26000})`
    d.append(bar, i || n ? comma(n) : 'none yet')
    return [t, d]
  }))
}

async function show(i) {
  i = Math.max(0, Math.min(source.run.frames.length-1, i))
  if (i === current) return
  current = i
  $('seek').value = i
  $('seek').setAttribute('aria-valuetext', `Frame ${i}, ${source.run.frames[i].d.toFixed(0)} metres`)
  world.show(i); timeline.show(i); numbers(i)
  busy = true
  try {
    const data = await source.frame(i)
    if (i !== current) return
    photo.show(data, source.run.frames[i])
    world.photoFrom(data.left)
    for (let k = 1; k <= 8; k++) if (i+k < source.run.frames.length) source.frame(i+k).catch(() => {})
  } catch (e) {
    $('caption').textContent = 'This frame could not be loaded. '+e.message
  } finally { if (i === current) busy = false }
}

function play(on) {
  if (on && current === source.run.frames.length-1) show(0)
  playing = on
  $('play').setAttribute('aria-label', on ? 'Pause' : 'Play')
  $('play-icon').setAttribute('d', on ? 'M6 4h4v16H6zM14 4h4v16h-4z' : 'M7 4l13 8-13 8z')
}

function loop(now) {
  const dt = Math.min(.1, (now-(loop.last ?? now))/1000)
  loop.last = now
  if (playing) {
    clock += dt*12*speed
    if (clock >= 1 && !busy) {
      show(current+Math.floor(clock))
      clock %= 1
      if (current === source.run.frames.length-1) play(false)
    }
  }
  world.draw(dt)
  requestAnimationFrame(loop)
}

try {
  await document.fonts.load('600 60px Schola')
  source = await new Recording(params.get('run') ?? 'data/').open()
  world = new World($('scene'), {frames: source.run.frames, map: source.map})
  photo = new Photo($('photo'), {
    onPick: xyz => world.highlight(xyz), say: text => { $('caption').textContent = text },
    room: w => innerWidth > 900 ? $('eyes').clientHeight-385 : w})
  timeline = new Timeline(source.run.frames, [117, 130])
  $('points').textContent = comma(source.run.map.count)
  if (params.has('mode')) setMode(params.get('mode'))
  if (params.has('view')) world.setView(params.get('view'))
  await show(Number(params.get('frame') ?? 640))
  $('loading').classList.add('done')
  requestAnimationFrame(loop)
} catch (e) {
  $('loading').textContent = 'The run could not be loaded. '+e.message
  throw e
}

function setMode(m) {
  document.querySelectorAll('#modes button').forEach(b => b.setAttribute('aria-pressed', b.dataset.mode === m))
  photo.setMode ? (photo.data ? photo.setMode(m) : photo.mode = m) : 0
}
$('modes').addEventListener('click', e => { if (e.target.dataset.mode) setMode(e.target.dataset.mode) })
$('views').addEventListener('click', e => { if (e.target.dataset.view) world.setView(e.target.dataset.view) })
$('play').addEventListener('click', () => play(!playing))
$('seek').addEventListener('input', e => { play(false); show(+e.target.value) })
$('speed').addEventListener('click', () => { speed = {1: 2, 2: 4, 4: .25, .25: 1}[speed]; $('speed').textContent = speed+'x' })
$('about-open').addEventListener('click', () => $('about').showModal())
addEventListener('keydown', e => {
  if ($('about').open || e.target.closest('button') && e.key === ' ') return
  const step = {ArrowRight: 1, ArrowLeft: -1}[e.key]
  if (e.key === ' ') { e.preventDefault(); play(!playing) }
  else if (step) { e.preventDefault(); play(false); show(current+step*(e.shiftKey ? 10 : 1)) }
})
