import * as THREE from 'three'
import {OrbitControls} from './vendor/OrbitControls.js'

const $ = id => document.getElementById(id)
const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim()
const COLOR = {est: css('--est'), ref: css('--ref'), gap: css('--gap'), sun: css('--sun'), dust: css('--dust'), line: css('--line')}
const comma = n => n.toLocaleString('en-US')
const still = matchMedia('(prefers-reduced-motion: reduce)').matches

/* Where frames come from. A live source will offer the same three calls. */
class Recording {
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
  frame(i) {
    if (!this.cache.has(i)) {
      const id = String(i).padStart(4, '0')
      const image = async side => createImageBitmap(await (await this.get(`images/${side}${id}.webp`)).blob())
      const marks = async () => {
        const b = await (await this.get(`frames/${id}.bin`)).arrayBuffer()
        const n = new Uint32Array(b, 0, 4), out = []
        let at = 16
        for (const [k, width] of [[0, 2], [1, 2], [2, 7], [3, 4]]) {
          out.push(new Float32Array(b, at, n[k]*width))
          at += n[k]*width*4
        }
        return out
      }
      const job = Promise.all([image('L'), image('R'), marks()])
        .then(([left, right, [fl, fr, stereo, flow]]) => ({left, right, fl, fr, stereo, flow}))
      job.catch(() => this.cache.delete(i))
      this.cache.set(i, job)
      if (this.cache.size > 60) this.cache.delete(this.cache.keys().next().value)
    }
    return this.cache.get(i)
  }
}

/* ---------- 3D map ---------- */
class World {
  constructor(canvas, {run, map}) {
    this.frames = run.frames
    this.ends = map.ends
    this.renderer = new THREE.WebGLRenderer({canvas, antialias: true})
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2))
    this.scene = new THREE.Scene()
    this.scene.background = new THREE.Color(css('--sky'))
    this.camera = new THREE.PerspectiveCamera(48, 1, .1, 900)
    this.controls = new OrbitControls(this.camera, canvas)
    this.controls.enableDamping = !still
    this.controls.maxDistance = 420
    this.controls.addEventListener('start', () => { if (this.view !== 'free') this.setView('free') })

    const g = this.points = new THREE.BufferGeometry()
    g.setAttribute('position', new THREE.BufferAttribute(map.position, 3))
    g.setAttribute('shade', new THREE.BufferAttribute(map.shade, 1, true))
    this.dots = new THREE.ShaderMaterial({
      uniforms: {height: {value: 800}, near: {value: 14}, least: {value: 1.3}},
      vertexShader: `attribute float shade;uniform float height,near,least;varying float s;
        void main(){vec4 p=modelViewMatrix*vec4(position,1.);gl_Position=projectionMatrix*p;
        s=(pow(shade,1.5)*1.1+.01)*exp(min(0.,(p.z+near)*.011));gl_PointSize=clamp(.05*height/-p.z,least,9.);}`,
      fragmentShader: `varying float s;void main(){vec2 c=gl_PointCoord-.5;if(dot(c,c)>.25)discard;
        gl_FragColor=vec4(vec3(1.,.972,.925)*s,1.);
        #include <colorspace_fragment>
        }`})
    const cloud = new THREE.Points(g, this.dots)
    cloud.frustumCulled = false
    this.scene.add(cloud)

    // Thin paths up close, wide ones once the camera is far away.
    const est = this.frames.map(f => f.p), ref = this.frames.map(f => f.truth)
    this.thin = [this.ribbon(COLOR.ref, ref, .03), this.ribbon(COLOR.est, est, .035)]
    this.wide = [this.ribbon(COLOR.ref, ref, .28), this.ribbon(COLOR.est, est, .28)]
    this.gap = new THREE.Mesh(new THREE.CylinderGeometry(.04, .04, 1, 8), new THREE.MeshBasicMaterial({color: COLOR.gap, depthTest: false}))
    this.end = new THREE.Mesh(new THREE.SphereGeometry(.12, 20, 14), new THREE.MeshBasicMaterial({color: COLOR.ref, depthTest: false}))
    this.pick = new THREE.Mesh(new THREE.SphereGeometry(1, 16, 12), new THREE.MeshBasicMaterial({color: COLOR.sun, depthTest: false}))
    this.ray = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
      new THREE.LineBasicMaterial({color: COLOR.sun, depthTest: false}))
    this.pick.visible = this.ray.visible = false
    this.gap.renderOrder = this.end.renderOrder = 2; this.pick.renderOrder = this.ray.renderOrder = 5
    this.scene.add(this.gap, this.end, this.pick, this.ray)
    this.addRover()
    this.addDistances()
    this.eye = new THREE.Vector3(); this.aim = new THREE.Vector3()
    this.setView('follow')
    new ResizeObserver(() => this.resize()).observe(canvas.parentElement)
    this.resize()
  }
  ribbon(color, points, radius) {
    // Paths sit at wheel height so the camera does not ride inside them.
    const curve = new THREE.CatmullRomCurve3(points.filter((_, i) => i%3 === 0 || i === points.length-1)
      .map(p => new THREE.Vector3(p[0], p[1]-.9, p[2])))
    const n = points.length-1
    // One ring per frame, placed at that frame's own position.
    const g = new THREE.TubeGeometry(curve, n, radius, 6)
    const pos = g.attributes.position, c = new THREE.Vector3()
    for (let i = 0; i <= n; i++) {
      curve.getPointAt(i/n, c)
      for (let k = 0; k <= 6; k++) {
        const j = i*7+k
        pos.setXYZ(j, pos.getX(j)-c.x+points[i][0], pos.getY(j)-c.y+points[i][1]-.9, pos.getZ(j)-c.z+points[i][2])
      }
    }
    const mesh = new THREE.Mesh(g, new THREE.MeshBasicMaterial({color, depthTest: false}))
    mesh.renderOrder = 1
    mesh.frustumCulled = false
    this.scene.add(mesh)
    return mesh
  }
  addRover() {
    // The current photo hangs in front of the camera, at the true field of view.
    const d = 1.5, h = d*512/610.17784
    this.rover = new THREE.Group()
    this.photo = new THREE.CanvasTexture(Object.assign(document.createElement('canvas'), {width: 640, height: 640}))
    this.photo.colorSpace = THREE.SRGBColorSpace
    const plane = new THREE.Mesh(new THREE.PlaneGeometry(2*h, 2*h),
      new THREE.MeshBasicMaterial({map: this.photo, side: THREE.DoubleSide}))
    plane.position.z = d
    plane.rotation.x = Math.PI // optical axes: y down, z forward
    const c = [[-h, -h], [h, -h], [h, h], [-h, h]], lines = []
    c.forEach((a, i) => { const b = c[(i+1)%4]; lines.push(0, 0, 0, a[0], a[1], d, a[0], a[1], d, b[0], b[1], d) })
    const g = new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute(lines, 3))
    this.rover.add(plane, new THREE.LineSegments(g, new THREE.LineBasicMaterial({color: COLOR.est})))
    this.rover.traverse(o => { o.renderOrder = 3 })
    this.scene.add(this.rover)
  }
  addDistances() {
    this.signs = []
    for (let m = 50; m <= 250; m += 50) {
      const i = this.frames.findIndex(f => f.d >= m), c = document.createElement('canvas')
      c.width = 256; c.height = 96
      const x = c.getContext('2d')
      x.font = '600 60px Archivo'; x.textAlign = 'center'; x.textBaseline = 'middle'
      x.lineWidth = 12; x.strokeStyle = '#000'; x.strokeText(m+' m', 128, 48)
      x.fillStyle = COLOR.sun; x.fillText(m+' m', 128, 48)
      const s = new THREE.Sprite(new THREE.SpriteMaterial({map: new THREE.CanvasTexture(c), depthTest: false, sizeAttenuation: false}))
      s.scale.set(.1, .0375, 1)
      const p = this.frames[i].p
      s.position.set(p[0]+1.4, p[1]+.4, p[2])
      s.userData.at = i
      this.scene.add(s); this.signs.push(s)
    }
  }
  resize() {
    const {clientWidth: w, clientHeight: h} = this.renderer.domElement.parentElement
    this.renderer.setSize(w, h, false)
    this.camera.aspect = w/h
    this.camera.updateProjectionMatrix()
    this.dots.uniforms.height.value = h*this.renderer.getPixelRatio()/(2*Math.tan(this.camera.fov*Math.PI/360))
    this.snap = true
  }
  setView(name) {
    // Seen from above, the drive runs left to right across the screen.
    this.camera.up.set(...(name === 'above' ? [-1, 0, 0] : [0, 1, 0]))
    this.snap = name === 'above' || this.view === 'above'
    this.view = name
    document.querySelectorAll('#views button').forEach(b => b.setAttribute('aria-pressed', b.dataset.view === name))
  }
  show(i) {
    this.i = i
    const f = this.frames[i]
    this.points.setDrawRange(0, this.ends[i])
    for (const m of [...this.thin, ...this.wide]) m.geometry.setDrawRange(0, i*36)
    this.rover.position.set(...f.p)
    this.rover.quaternion.set(...f.q)
    const a = new THREE.Vector3(f.p[0], f.p[1]-.9, f.p[2]), b = new THREE.Vector3(f.truth[0], f.truth[1]-.9, f.truth[2])
    const length = a.distanceTo(b)
    this.gap.visible = length > .02
    if (this.gap.visible) {
      this.gap.position.lerpVectors(a, b, .5)
      this.gap.scale.y = length
      this.gap.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), b.clone().sub(a).normalize())
    }
    this.end.position.copy(b)
    this.signs.forEach(s => { s.visible = s.userData.at <= i })
    this.highlight(null)
  }
  photoFrom(image) {
    this.photo.image.getContext('2d').drawImage(image, 0, 0, 640, 640)
    this.photo.needsUpdate = true
  }
  highlight(xyz) {
    this.pick.visible = this.ray.visible = !!xyz
    if (!xyz) return
    const p = this.rover.localToWorld(new THREE.Vector3(...xyz))
    this.pick.position.copy(p)
    this.pick.scale.setScalar(Math.max(.05, .012*this.camera.position.distanceTo(p)))
    this.ray.geometry.setFromPoints([this.rover.position, p])
    this.ray.geometry.computeBoundingSphere()
  }
  goal() {
    const f = this.frames, p = new THREE.Vector3(...f[this.i].p)
    if (this.view === 'above') {
      const box = new THREE.Box3()
      for (let k = 0; k <= this.i; k += 10) box.expandByPoint(new THREE.Vector3(...f[k].p))
      box.expandByPoint(p)
      const c = box.getCenter(new THREE.Vector3()), s = box.getSize(new THREE.Vector3())
      const high = Math.max(26, 1.3*Math.max(s.z/this.camera.aspect, s.x))
      return [new THREE.Vector3(c.x, c.y+high, c.z), c]
    }
    // Chase from behind along the recent direction of travel.
    const a = f[Math.max(0, this.i-45)].p, b = f[Math.min(f.length-1, this.i+45)].p
    const dir = new THREE.Vector3(b[0]-a[0], 0, b[2]-a[2]).normalize()
    const side = new THREE.Vector3(-dir.z, 0, dir.x)
    return [p.clone().addScaledVector(dir, -9.5).addScaledVector(side, 4.6).add(new THREE.Vector3(0, 3.6, 0)),
      p.clone().addScaledVector(dir, 7).add(new THREE.Vector3(0, -.9, 0))]
  }
  draw(dt) {
    if (this.view !== 'free') {
      const [eye, aim] = this.goal(), k = still || this.snap ? 1 : 1-Math.exp(-dt*2.6)
      this.snap = false
      this.eye.lerp(eye, k); this.aim.lerp(aim, k)
      this.camera.position.copy(this.eye)
      this.controls.target.copy(this.aim)
      this.camera.lookAt(this.aim)
    } else {
      this.controls.update()
      this.eye.copy(this.camera.position); this.aim.copy(this.controls.target)
    }
    const away = this.camera.position.distanceTo(this.controls.target), far = away > 45
    this.thin.forEach(m => { m.visible = !far }); this.wide.forEach(m => { m.visible = far })
    this.dots.uniforms.near.value = Math.max(14, away*1.1)
    this.dots.uniforms.least.value = far ? 1.8 : 1.3
    this.gap.scale.x = this.gap.scale.z = far ? 7 : 1
    this.end.scale.setScalar(far ? 7 : 1)
    this.renderer.render(this.scene, this.camera)
  }
}

/* ---------- Camera view ---------- */
class Photo {
  constructor(canvas, onPick) {
    this.canvas = canvas
    this.mode = 'stereo'
    this.onPick = onPick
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
    const side = pair ? (w-4)/2 : w, room = innerWidth > 900 ? $('eyes').clientHeight-385 : w
    const h = pair ? side : Math.min(w*.75, Math.max(w*.48, room))
    return {w, h, side, pair, k: side/1024, top: pair ? 0 : -(side-h)*.8}
  }
  draw() {
    if (!this.data) return
    const {w, h, side, pair, k, top} = this.layout(), dpr = Math.min(devicePixelRatio, 2), c = this.canvas
    if (!w) return
    c.style.height = h+'px'
    c.width = w*dpr; c.height = h*dpr
    const x = c.getContext('2d'), d = this.data
    x.scale(dpr, dpr)
    x.imageSmoothingQuality = 'high'
    x.drawImage(d.left, 0, top, side, side)
    if (pair) x.drawImage(d.right, side+4, 0, side, side)
    x.fillStyle = pair ? 'rgba(0,0,0,.28)' : 'rgba(0,0,0,.12)'
    x.fillRect(0, 0, w, h)
    this.crosses(x, 0, top, side)
    if (pair) this.crosses(x, side+4, 0, side)
    if (this.mode === 'features') {
      x.fillStyle = COLOR.est
      for (let i = 0; i < d.fl.length; i += 2) { x.beginPath(); x.arc(d.fl[i]*k, d.fl[i+1]*k+top, 1.5, 0, 7); x.fill() }
    } else if (this.mode === 'flow') {
      x.lineWidth = 1.6; x.lineCap = 'round'; x.strokeStyle = COLOR.est; x.fillStyle = COLOR.est
      for (let i = 0; i < d.flow.length; i += 4) {
        const [a, b, u, v] = d.flow.subarray(i, i+4)
        x.beginPath(); x.moveTo(a*k, b*k+top); x.lineTo(u*k, v*k+top); x.stroke()
        x.beginPath(); x.arc(u*k, v*k+top, 2, 0, 7); x.fill()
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
  crosses(x, left, top, side) {
    // Measuring crosses, after the glass plates in the Apollo surface cameras.
    x.save(); x.strokeStyle = 'rgba(242,238,230,.62)'; x.lineWidth = 1
    for (let r = 1; r <= 5; r++) for (let c = 1; c <= 5; c++) {
      const u = left+side*c/6, v = top+side*r/6, a = c === 3 && r === 3 ? 8 : 4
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
    if (this.mode === 'features') $('caption').textContent = `${comma(c[0])} features found in the left camera: rocks, craters and shadow edges it can recognise again.`
    else if (this.mode === 'flow') $('caption').textContent = c[3]
      ? 'How the ground moved between two frames. These streaks reveal how far the rover travelled and turned.'
      : 'The first frame has no earlier frame to compare with.'
    else if (this.hover < 0) $('caption').textContent = 'The same points seen by both cameras. Hover over one to measure its distance and find it on the map.'
    else {
      const s = this.data.stereo.subarray(this.hover, this.hover+7)
      $('caption').textContent = `Shifted ${(s[0]-s[2]).toFixed(1)} pixels between the cameras, so it is ${s[6].toFixed(2)} m ahead.`
    }
  }
}

/* ---------- Timeline ---------- */
class Timeline {
  constructor(frames) {
    this.frames = frames
    this.i = 0
    this.max = Math.max(...frames.map(f => f.err))
    new ResizeObserver(() => this.draw()).observe($('track'))
    $('track').addEventListener('pointermove', e => {
      const r = $('track').getBoundingClientRect(), i = Math.round(Math.min(1, Math.max(0, (e.clientX-r.left)/r.width))*(frames.length-1))
      const f = frames[i], tip = $('tip')
      tip.hidden = false
      tip.textContent = `Frame ${i}: ${f.err.toFixed(2)} m off after ${f.d.toFixed(0)} m`
      const half = tip.offsetWidth/2
      tip.style.left = Math.min(r.width-half, Math.max(half, i/(frames.length-1)*r.width))+'px'
    })
    $('track').addEventListener('pointerleave', () => { $('tip').hidden = true })
  }
  show(i) { this.i = i; this.draw() }
  draw() {
    const c = $('chart'), w = c.clientWidth, h = c.clientHeight, dpr = Math.min(devicePixelRatio, 2), n = this.frames.length-1
    if (!w) return
    c.width = w*dpr; c.height = h*dpr
    const x = c.getContext('2d'), X = i => i/n*w, base = h-20, Y = e => base-e/this.max*(base-20)
    x.scale(dpr, dpr)
    x.font = '13px Archivo'; x.fillStyle = COLOR.dust; x.textBaseline = 'alphabetic'
    x.textAlign = 'left'; x.fillText('Position error', 0, 13)
    x.textAlign = 'right'; x.fillText(this.max.toFixed(2)+' m', w, 13)
    // The stretch where the estimate and truth disagree most.
    x.fillStyle = '#ffffff12'; x.fillRect(X(117), 20, X(130)-X(117), base-20)
    x.fillStyle = COLOR.dust; x.textAlign = 'left'; x.fillText('Rough stretch', X(130)+6, 34)
    const area = to => {
      x.beginPath(); x.moveTo(0, base)
      for (let i = 0; i <= to; i++) x.lineTo(X(i), Y(this.frames[i].err))
      x.lineTo(X(to), base); x.closePath()
    }
    area(n); x.fillStyle = '#ffffff14'; x.fill()
    area(this.i); x.fillStyle = COLOR.gap+'40'; x.fill()
    x.beginPath()
    for (let i = 0; i <= n; i++) x[i ? 'lineTo' : 'moveTo'](X(i), Y(this.frames[i].err))
    x.strokeStyle = COLOR.dust; x.lineWidth = 1; x.stroke()
    x.beginPath()
    for (let i = 0; i <= this.i; i++) x[i ? 'lineTo' : 'moveTo'](X(i), Y(this.frames[i].err))
    x.strokeStyle = COLOR.gap; x.lineWidth = 2; x.stroke()
    x.strokeStyle = COLOR.line; x.beginPath(); x.moveTo(0, base+.5); x.lineTo(w, base+.5); x.stroke()
    x.fillStyle = COLOR.dust
    for (let m = 0; m <= 250; m += 50) {
      const i = this.frames.findIndex(f => f.d >= m)
      x.textAlign = m ? 'center' : 'left'; x.fillText(m+' m', X(i), h-4)
    }
    x.fillStyle = COLOR.sun; x.fillRect(Math.min(w-2, Math.max(0, X(this.i)-1)), 18, 2, base-18)
    x.beginPath(); x.arc(Math.min(w-5, Math.max(5, X(this.i))), Y(this.frames[this.i].err), 5, 0, 7); x.fill()
  }
}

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
  const rows = [['Features, left camera', c[0]], ['Matched left to right', c[2]], ['Matched frame to frame', c[3]], ['Agree on the movement', c[5]]]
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
  await document.fonts.load('600 60px Archivo')
  source = await new Recording(params.get('run') ?? 'data/').open()
  world = new World($('scene'), source)
  photo = new Photo($('photo'), xyz => world.highlight(xyz))
  timeline = new Timeline(source.run.frames)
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
