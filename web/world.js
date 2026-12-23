/* The 3D map, shared by the front page, the replay and the live view. */
import * as THREE from 'three'
import {OrbitControls} from './vendor/OrbitControls.js'
import {css, COLOR} from './run.js'

const still = matchMedia('(prefers-reduced-motion: reduce)').matches

export class World {
  /* embed: part of a longer page, so scrolling moves the page and not the map. */
  constructor(canvas, {frames = [], map, embed = false, lens = {focal: 610.17784, size: [1024, 1024]}}) {
    this.frames = frames
    this.ends = map?.ends ?? []
    this.lens = lens
    this.i = 0
    this.renderer = new THREE.WebGLRenderer({canvas, antialias: true})
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2))
    this.scene = new THREE.Scene()
    this.scene.background = new THREE.Color(css('--sky'))
    this.camera = new THREE.PerspectiveCamera(48, 1, .1, 900)
    this.controls = new OrbitControls(this.camera, canvas)
    this.controls.enableDamping = !still
    this.controls.maxDistance = 420
    this.controls.addEventListener('start', () => { if (this.view !== 'free') this.setView('free') })

    if (embed) { this.controls.enableZoom = false; canvas.style.touchAction = 'pan-y' }

    const g = this.points = new THREE.BufferGeometry()
    this.room(map?.position ?? new Float32Array(3e6), map?.shade ?? new Uint8Array(1e6))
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

    this.addPaths()
    this.gap = new THREE.Mesh(new THREE.CylinderGeometry(.04, .04, 1, 8), new THREE.MeshBasicMaterial({color: COLOR.gap, depthTest: false}))
    this.end = new THREE.Mesh(new THREE.SphereGeometry(.12, 20, 14), new THREE.MeshBasicMaterial({color: COLOR.ref, depthTest: false}))
    this.pick = new THREE.Mesh(new THREE.SphereGeometry(1, 16, 12), new THREE.MeshBasicMaterial({color: COLOR.sun, depthTest: false}))
    this.ray = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
      new THREE.LineBasicMaterial({color: COLOR.sun, depthTest: false}))
    this.pick.visible = this.ray.visible = false
    this.gap.renderOrder = this.end.renderOrder = 2; this.pick.renderOrder = this.ray.renderOrder = 5
    this.scene.add(this.gap, this.end, this.pick, this.ray)
    this.addRover()
    this.signs = []
    this.addDistances()
    this.eye = new THREE.Vector3(); this.aim = new THREE.Vector3()
    this.setView('follow')
    new ResizeObserver(() => this.resize()).observe(canvas.parentElement)
    this.resize()
  }
  room(position, shade) {
    this.points.setAttribute('position', new THREE.BufferAttribute(position, 3))
    this.points.setAttribute('shade', new THREE.BufferAttribute(shade, 1, true))
  }
  addPaths() {
    for (const m of [...this.thin ?? [], ...this.wide ?? []]) { this.scene.remove(m); m.geometry.dispose(); m.material.dispose() }
    // Thin paths up close, wide ones once the camera is far away.
    const est = this.frames.map(f => f.p), ref = this.frames.every(f => f.truth) ? this.frames.map(f => f.truth) : []
    const both = (a, b) => [this.ribbon(COLOR.ref, ref, a), this.ribbon(COLOR.est, est, b)].filter(Boolean)
    this.thin = both(.03, .035)
    this.wide = both(.28, .28)
  }
  /* Live runs grow one frame at a time. Points arrive in that frame's own camera axes. */
  append(frame, xyz, shade) {
    const at = this.ends.at(-1) ?? 0, end = at+shade.length, q = new THREE.Quaternion(...frame.q), v = new THREE.Vector3()
    let {position, shade: tone} = this.points.attributes
    if (end > tone.count) {
      const p = new Float32Array(Math.max(tone.count*2, end)*3), c = new Uint8Array(p.length/3)
      p.set(position.array); c.set(tone.array)
      this.points.dispose() // the old, smaller copy on the graphics card
      this.room(p, c)
      ;({position, shade: tone} = this.points.attributes)
    }
    for (let i = 0; i < shade.length; i++) {
      v.fromArray(xyz, i*3).applyQuaternion(q)
      position.setXYZ(at+i, v.x+frame.p[0], v.y+frame.p[1], v.z+frame.p[2])
    }
    tone.array.set(shade, at)
    position.addUpdateRange(at*3, shade.length*3); tone.addUpdateRange(at, shade.length)
    position.needsUpdate = tone.needsUpdate = true
    this.frames.push(frame)
    this.ends.push(end)
  }
  /* After a batch of appends. */
  grown(loops = []) { this.addPaths(); this.addDistances(); this.addLoops(loops) }
  /* Lines between two visits to one place, as pairs of frame numbers (newer, older). */
  addLoops(pairs) {
    if (this.loops) { this.scene.remove(this.loops); this.loops.geometry.dispose(); this.loops.material.dispose(); this.loops = null }
    this.loopEnds = pairs.map(([a]) => a).sort((a, b) => a-b)
    if (!pairs.length) return
    const at = i => { const p = this.frames[i].p; return new THREE.Vector3(p[0], p[1]-.9, p[2]) }
    const g = new THREE.BufferGeometry().setFromPoints([...pairs].sort((a, b) => a[0]-b[0]).flatMap(([a, b]) => [at(a), at(b)]))
    this.loops = new THREE.LineSegments(g, new THREE.LineBasicMaterial({color: COLOR.sun, depthTest: false}))
    this.loops.renderOrder = 4
    this.loops.frustumCulled = false
    this.scene.add(this.loops)
  }
  clear(lens) {
    this.frames.length = this.ends.length = this.i = 0
    this.points.setDrawRange(0, 0)
    this.signs.forEach(s => this.scene.remove(s))
    this.signs.length = 0
    this.addPaths()
    this.addLoops([])
    this.scene.remove(this.rover)
    this.lens = lens
    this.addRover()
    this.gap.visible = this.end.visible = this.rover.visible = false
    this.snap = true
  }
  ribbon(color, points, radius) {
    const far = points.some(p => Math.hypot(p[0]-points[0][0], p[1]-points[0][1], p[2]-points[0][2]) > .05)
    if (!far) return null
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
    const d = 1.5, w = d*this.lens.size[0]/2/this.lens.focal, h = d*this.lens.size[1]/2/this.lens.focal
    this.rover = new THREE.Group()
    this.photo = new THREE.CanvasTexture(Object.assign(document.createElement('canvas'), {width: 640, height: 640}))
    this.photo.colorSpace = THREE.SRGBColorSpace
    const plane = new THREE.Mesh(new THREE.PlaneGeometry(2*w, 2*h),
      new THREE.MeshBasicMaterial({map: this.photo, side: THREE.DoubleSide}))
    plane.position.z = d
    plane.rotation.x = Math.PI // optical axes: y down, z forward
    const c = [[-w, -h], [w, -h], [w, h], [-w, h]], lines = []
    c.forEach((a, i) => { const b = c[(i+1)%4]; lines.push(0, 0, 0, a[0], a[1], d, a[0], a[1], d, b[0], b[1], d) })
    const g = new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute(lines, 3))
    this.rover.add(plane, new THREE.LineSegments(g, new THREE.LineBasicMaterial({color: COLOR.est})))
    this.rover.traverse(o => { o.renderOrder = 3 })
    this.scene.add(this.rover)
  }
  addDistances() {
    for (let m = 50*(this.signs.length+1); m <= (this.frames.at(-1)?.d ?? 0); m += 50) {
      const i = this.frames.findIndex(f => f.d >= m), c = document.createElement('canvas')
      c.width = 256; c.height = 96
      const x = c.getContext('2d')
      x.font = '600 60px Schola'; x.textAlign = 'center'; x.textBaseline = 'middle'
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
    if (this.loops) this.loops.geometry.setDrawRange(0, 2*this.loopEnds.filter(k => k <= i).length)
    this.rover.visible = true
    this.rover.position.set(...f.p)
    this.rover.quaternion.set(...f.q)
    const a = new THREE.Vector3(f.p[0], f.p[1]-.9, f.p[2]), t = f.truth ?? f.p, b = new THREE.Vector3(t[0], t[1]-.9, t[2])
    const length = a.distanceTo(b)
    this.gap.visible = length > .02
    if (this.gap.visible) {
      this.gap.position.lerpVectors(a, b, .5)
      this.gap.scale.y = length
      this.gap.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), b.clone().sub(a).normalize())
    }
    this.end.position.copy(b)
    this.end.visible = !!f.truth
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
    if (!this.frames.length) return this.renderer.render(this.scene, this.camera)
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

