/* Shared by the story and the replay: recorded frames and the photo overlay. */
export const $ = id => document.getElementById(id)
export const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim()
export const COLOR = {est: css('--est'), ref: css('--ref'), gap: css('--gap'), sun: css('--sun'), dust: css('--dust'), line: css('--line')}
export const comma = n => n.toLocaleString('en-US')

/* Where frames come from. A live source will offer the same three calls. */
export class Recording {
  constructor(base) { this.base = base; this.cache = new Map() }
  async open() {
    this.run = await (await this.get('run.json')).json()
    const {count, low, span, ends} = this.run.map
    const raw = await (await this.get('map.bin')).arrayBuffer()
    const q = new Uint16Array(raw, 0, count*3), position = new Float32Array(count*3)
    for (let i = 0; i < q.length; i++) position[i] = q[i]/65535*span+low[i%3]
    this.map = {position, shade: new Uint8Array(raw, count*6), ends}
    return this
  }
  async get(path) {
    const r = await fetch(this.base+path)
    if (!r.ok) throw new Error(`${path}: ${r.status}`)
    return r
  }
  async marks(i) {
    // Left features, right features, stereo matches with 3D points, motion streaks.
    const b = await (await this.get(`frames/${String(i).padStart(4, '0')}.bin`)).arrayBuffer()
    const n = new Uint32Array(b, 0, 4), out = []
    let at = 16
    for (const [k, width] of [[0, 2], [1, 2], [2, 7], [3, 4]]) {
      out.push(new Float32Array(b, at, n[k]*width))
      at += n[k]*width*4
    }
    return out
  }
  frame(i) {
    if (!this.cache.has(i)) {
      const id = String(i).padStart(4, '0')
      const image = async side => createImageBitmap(await (await this.get(`images/${side}${id}.webp`)).blob())
      const job = Promise.all([image('L'), image('R'), this.marks(i)])
        .then(([left, right, [fl, fr, stereo, flow]]) => ({left, right, fl, fr, stereo, flow}))
      job.catch(() => this.cache.delete(i))
      this.cache.set(i, job)
      if (this.cache.size > 60) this.cache.delete(this.cache.keys().next().value)
    }
    return this.cache.get(i)
  }
}

/* ---------- Camera view ---------- */
export class Photo {
  constructor(canvas, {mode = 'stereo', onPick = () => {}, say = () => {}, room = w => w*.75, least = .48, size = [1024, 1024]} = {}) {
    Object.assign(this, {canvas, mode, onPick, say, room, least, size})
    this.before = null // an earlier photo to show in its place
    this.hover = -1
    new ResizeObserver(() => this.draw()).observe(canvas.parentElement)
    canvas.addEventListener('pointermove', e => this.point(e))
    canvas.addEventListener('pointerdown', e => this.point(e))
    canvas.addEventListener('pointerleave', () => this.choose(-1))
  }
  show(data, info) { this.data = data; this.info = info; this.hover = -1; this.draw(); this.explain() }
  setMode(m) { this.mode = m; this.hover = -1; this.onPick(null); this.draw(); this.explain() }
  layout() {
    const w = this.canvas.clientWidth, pair = this.mode === 'stereo'
    // One photo is cropped to leave room for the numbers, mostly from the empty sky.
    const side = pair ? (w-4)/2 : w
    const tall = side*this.size[1]/this.size[0], h = pair ? tall : Math.min(tall, w*.75, Math.max(w*this.least, this.room(w)))
    return {w, h, side, tall, pair, k: side/this.size[0], top: pair ? 0 : -(tall-h)*.8}
  }
  draw() {
    if (!this.data) return
    const {w, h, side, tall, pair, k, top} = this.layout(), dpr = Math.min(devicePixelRatio, 2), c = this.canvas
    if (!w) return
    c.style.height = h+'px'
    c.width = w*dpr; c.height = h*dpr
    const x = c.getContext('2d'), d = this.data
    x.scale(dpr, dpr)
    x.imageSmoothingQuality = 'high'
    x.drawImage(this.before ?? d.left, 0, top, side, tall)
    if (pair) x.drawImage(d.right, side+4, 0, side, tall)
    x.fillStyle = pair ? 'rgba(0,0,0,.28)' : 'rgba(0,0,0,.12)'
    x.fillRect(0, 0, w, h)
    this.crosses(x, 0, top, side, tall)
    if (pair) this.crosses(x, side+4, 0, side, tall)
    if (this.mode === 'features') {
      x.fillStyle = COLOR.est
      for (let i = 0; i < d.fl.length; i += 2) { x.beginPath(); x.arc(d.fl[i]*k, d.fl[i+1]*k+top, 1.5, 0, 7); x.fill() }
    } else if (this.mode === 'flow') {
      x.lineWidth = 1.6; x.lineCap = 'round'; x.strokeStyle = COLOR.est; x.fillStyle = COLOR.est
      for (let i = 0; i < d.flow.length; i += 4) {
        const [a, b, u, v] = d.flow.subarray(i, i+4)
        if (!this.before) { x.beginPath(); x.moveTo(a*k, b*k+top); x.lineTo(u*k, v*k+top); x.stroke() }
        x.beginPath(); x.arc((this.before ? a : u)*k, (this.before ? b : v)*k+top, 2, 0, 7); x.fill()
      }
    } else {
      const s = d.stereo
      const line = i => { x.beginPath(); x.moveTo(s[i]*k, s[i+1]*k); x.lineTo(side+4+s[i+2]*k, s[i+3]*k); x.stroke() }
      const dots = (i, r) => { for (const [u, v] of [[s[i]*k, s[i+1]*k], [side+4+s[i+2]*k, s[i+3]*k]]) { x.beginPath(); x.arc(u, v, r, 0, 7); x.fill() } }
      x.lineWidth = .8; x.strokeStyle = COLOR.est; x.globalAlpha = this.hover < 0 ? .5 : .12
      for (let i = 0; i < s.length; i += 7*6) line(i)
      x.globalAlpha = this.hover < 0 ? 1 : .45; x.fillStyle = COLOR.est
      for (let i = 0; i < s.length; i += 7) dots(i, 1.7)
      x.globalAlpha = 1
      if (this.hover >= 0) { x.strokeStyle = x.fillStyle = COLOR.sun; x.lineWidth = 2; line(this.hover); dots(this.hover, 5) }
    }
  }
  crosses(x, left, top, side, tall) {
    // Measuring crosses, after the glass plates in the Apollo surface cameras.
    x.save(); x.strokeStyle = 'rgba(242,238,230,.62)'; x.lineWidth = 1
    for (let r = 1; r <= 5; r++) for (let c = 1; c <= 5; c++) {
      const u = left+side*c/6, v = top+tall*r/6, a = c === 3 && r === 3 ? 8 : 4
      x.beginPath(); x.moveTo(u-a, v); x.lineTo(u+a, v); x.moveTo(u, v-a); x.lineTo(u, v+a); x.stroke()
    }
    x.restore()
  }
  point(e) {
    if (this.mode !== 'stereo' || !this.data) return
    const {side, k} = this.layout(), s = this.data.stereo, right = e.offsetX > side
    const u = (e.offsetX-(right ? side+4 : 0))/k, v = e.offsetY/k
    let best = -1, near = 60*60
    for (let i = 0; i < s.length; i += 7) {
      const d = (s[i+(right ? 2 : 0)]-u)**2+(s[i+(right ? 3 : 1)]-v)**2
      if (d < near) { near = d; best = i }
    }
    this.choose(best)
  }
  choose(i) {
    if (i === this.hover) return
    this.hover = i
    this.onPick(i < 0 ? null : Array.from(this.data.stereo.subarray(i+4, i+7)))
    this.draw(); this.explain()
  }
  explain() {
    const c = this.info.counts
    if (this.mode === 'features') this.say(`The rover spotted ${comma(c[0])} landmarks in this photo. Only some of them are drawn.`)
    else if (this.mode === 'flow') this.say(c[3]
      ? 'Each streak is one landmark, from where it was to where it is now. Together they show how far the rover moved and turned.'
      : 'This is the first photo, so there is nothing earlier to compare it with.')
    else if (this.hover < 0) this.say('The same spots seen by both cameras. Point at one to measure how far away it is.')
    else {
      const s = this.data.stereo.subarray(this.hover, this.hover+7)
      this.say(`This spot shifts ${(s[0]-s[2]).toFixed(0)} pixels between the two cameras, so it is ${s[6].toFixed(1)} m ahead.`)
    }
  }
}
