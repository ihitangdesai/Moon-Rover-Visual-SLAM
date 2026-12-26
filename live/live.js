/* Watches the pipeline while it runs. Reads /live/ on this computer only. */
import {$, comma, Recording, Photo} from './run.js'
import {World} from './world.js'
import {Timeline} from './timeline.js'

const params = new URLSearchParams(location.search)
const wait = ms => new Promise(r => setTimeout(r, ms))
const json = async url => {
  const r = await fetch(url, {cache: 'no-store'})
  if (!r.ok) throw new Error(`${r.status} from ${url.split('?')[0]}`)
  return r.json()
}
await document.fonts.load('600 60px Schola')
const world = new World($('scene'), {})
if (params.has('view')) world.setView(params.get('view'))
const frames = world.frames, timeline = new Timeline(frames)
const pair = new Photo($('pair'), {mode: 'stereo', onPick: p => world.highlight(p), say: t => { $('caption').textContent = pair.hover < 0 ? 'Point at a match to see how far away it is.' : t }})
const flow = new Photo($('flow'), {mode: 'flow', least: .32, room: () => $('eyes').clientHeight-pair.canvas.clientHeight-$('numbers').offsetHeight-110})
let clouds = [], fixes = 0, loops = []
let id = null, meta = null, source = null, current = -1, newest = true, chosen = params.get('run'), state = ''

function open(next) {
  id = next; meta = null; current = -1; newest = true; state = ''; clouds = []; fixes = 0; loops = []
  source = new Recording(`live/${id}/`)
  $('runs').value = id
}

function facts(rows) {
  $('facts').replaceChildren(...rows.flatMap(([name, value]) => {
    const t = document.createElement('dt'), d = document.createElement('dd')
    t.textContent = name; d.textContent = value
    return [t, d]
  }))
}

async function show(i) {
  if (i === current || !frames[i]) return
  current = i
  const f = frames[i], c = f.counts, off = (v, digits, unit, k = 1) => v == null ? 'unknown' : (v*k).toFixed(digits)+unit
  $('seek').value = i
  $('seek').setAttribute('aria-valuetext', `Frame ${f.id}`)
  world.show(i); timeline.show(i)
  const near = f.err < 1
  $('error').textContent = f.err == null ? '?' : near ? (f.err*100).toFixed(1) : f.err.toFixed(2)
  $('unit').textContent = f.err == null ? 'error unknown' : near ? 'cm off' : 'm off'
  $('distance').textContent = f.d.toFixed(f.d < 10 ? 1 : 0)
  const tracked = f.state === 'TRACKING'
  $('move').textContent = tracked ? (f.move*100).toFixed(1)+' cm' : f.state === 'LOST' ? 'Lost' : 'Start'
  $('turn').textContent = tracked ? f.turn.toFixed(3)+'°' : f.state === 'LOST' ? 'Lost' : 'Start'
  $('move-error').textContent = tracked ? off(f.moveErr, 1, ' mm', 1000) : ''
  $('turn-error').textContent = tracked ? off(f.turnErr, 3, '°') : ''
  $('heading-error').textContent = off(f.errDeg, 3, '°')
  $('stereo-count').textContent = comma(c[2])
  $('flow-count').textContent = `${comma(c[3])} found, ${comma(c[5])} agree`
  const s = f.stages
  facts([
    ['Features, L and R', `${comma(c[0])}, ${comma(c[1])}`],
    ['Time', `${f.latency.toFixed(2)} s`],
    ...(s.patches == null ? [] : [['Following the ground', `${s.patches.toFixed(2)} s`]]),
    ...(s.features == null ? [] : [['Finding features', `${s.features.toFixed(2)} s`]]),
    ...(s.matching == null ? [] : [['Matching', `${s.matching.toFixed(2)} s`], ['Working out motion', `${(s.motion ?? 0).toFixed(2)} s`]]),
    ...(s.loops == null ? [] : [['Looking for old places', `${s.loops.toFixed(2)} s`]]),
    ['Pixel error', f.residual == null ? 'none' : f.residual.toFixed(2)+' px'],
    ...(f.reason ? [['Why it was lost', f.reason]] : [])])
  try {
    const from = source, data = await source.frame(i)
    if (i !== current || from !== source) return
    pair.show(data, f); flow.show(data, f)
    world.photoFrom(data.left)
  } catch (e) { $('caption').textContent = 'This frame could not be loaded. '+e.message }
}

async function points(from, k) {
  const b = await (await from.get(`map/${String(k).padStart(4, '0')}.bin`)).arrayBuffer(), n = b.byteLength/13
  return [new Float32Array(b, 0, n*3), new Uint8Array(b, n*12)]
}

function describe(answer) {
  const {first, last, name} = meta, at = frames.at(-1), total = last-first+1
  $('title').textContent = name.replace('_', ' ')
  document.title = `${frames.length}/${total} ${name}`
  const recent = frames.slice(-10), pace = recent.reduce((a, f) => a+f.latency, 0)/Math.max(1, recent.length)
  const words = {running: `Running: ${frames.length} of ${total} frames, ${pace.toFixed(1)} s each`,
    finished: `Finished: ${frames.length} frames`, stopped: `Stopped early, after ${frames.length} of ${total} frames`}[answer.state]
  $('status').textContent = words+(loops.length ? `, ${loops.length} loop${loops.length > 1 ? 's' : ''} closed` : '')+(answer.lost == null ? '' : `. Lost track at frame ${first+answer.lost}, so its position after that is unknown`)
  if (at) $('loading').classList.add('done')
}

async function update() {
  const {sessions} = await json('live/list')
  const options = sessions.map(s => [s.id, `${s.name.replace('_', ' ')}, ${s.first} to ${s.last}, ${new Date(s.started*1000).toLocaleString([], {dateStyle: 'medium', timeStyle: 'short'})}`])
  if (JSON.stringify(options) !== update.seen) {
    update.seen = JSON.stringify(options)
    $('runs').replaceChildren(...options.map(([value, text]) => new Option(text, value)))
    if (id) $('runs').value = id
  }
  if (!sessions.length) { $('status').textContent = 'No runs yet'; return }
  // A new run takes over the screen, unless the person picked an older one to look at.
  const target = chosen ?? (sessions.find(s => s.state === 'running') ?? (id ? null : sessions[0]))?.id
  if (target && target !== id) open(target)
  if (state === 'finished' || state === 'stopped') return

  const from = source, ask = start => json(`live/status?id=${encodeURIComponent(id)}&from=${start}`)
  let answer = await ask(meta ? frames.length : 0)
  const moved = meta && answer.fixes !== fixes, old = current
  // A closed loop moves the path already shown, so everything is placed again. The points themselves are kept.
  if (moved) { answer = await ask(0); if (from !== source) return; world.clear({focal: meta.focal, size: meta.size}) }
  fixes = answer.fixes; loops = answer.loops
  if (!meta) {
    meta = answer.meta
    world.clear({focal: meta.focal, size: meta.size})
    pair.size = flow.size = meta.size
  }
  for (let k = 0; k < answer.rows.length; k += 16) {
    const rows = answer.rows.slice(k, k+16), start = frames.length
    const got = await Promise.all(rows.map((_, j) => clouds[start+j] ?? points(from, start+j)))
    if (from !== source) return
    rows.forEach((row, j) => { clouds[start+j] = got[j]; world.append(row, ...got[j]) })
    if (answer.rows.length > 16) $('status').textContent = `Loading ${frames.length} of ${answer.rows.length} frames`
  }
  if (answer.rows.length) {
    world.grown(loops)
    $('seek').max = frames.length-1
    const go = newest ? frames.length-1 : moved ? old : current
    current = -1
    await show(go)
  }
  state = answer.state
  describe(answer)
}

function hold(on) { newest = on; $('now').setAttribute('aria-pressed', on) }
$('runs').addEventListener('change', e => { chosen = e.target.value })
$('views').addEventListener('click', e => { if (e.target.dataset.view) world.setView(e.target.dataset.view) })
$('seek').addEventListener('input', e => { hold(+e.target.value === frames.length-1); show(+e.target.value) })
$('now').addEventListener('click', () => { hold(true); chosen = null; show(frames.length-1) })
addEventListener('keydown', e => {
  const step = {ArrowRight: 1, ArrowLeft: -1}[e.key]
  if (!step || e.target.closest('select')) return
  e.preventDefault()
  const i = Math.max(0, Math.min(frames.length-1, current+step*(e.shiftKey ? 10 : 1)))
  hold(i === frames.length-1); show(i)
})

let last
requestAnimationFrame(function tick(now) {
  world.draw(Math.min(.1, (now-(last ?? now))/1000))
  last = now
  requestAnimationFrame(tick)
})
for (;;) {
  try { await update() } catch (e) { $('status').textContent = 'Cannot reach the local server. Trying again. '+e.message }
  await wait(500)
}
