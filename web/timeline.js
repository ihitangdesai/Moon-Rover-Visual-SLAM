/* Position error along the drive. */
import {$, COLOR} from './run.js'

export class Timeline {
  constructor(frames, rough) {
    this.rough = rough
    this.frames = frames
    this.i = 0
    new ResizeObserver(() => this.draw()).observe($('track'))
    $('track').addEventListener('pointermove', e => {
      const r = $('track').getBoundingClientRect(), i = Math.round(Math.min(1, Math.max(0, (e.clientX-r.left)/r.width))*(frames.length-1))
      const f = frames[i], tip = $('tip')
      if (!f) return
      tip.hidden = false
      tip.textContent = `Frame ${f.id ?? i}: ${f.err == null ? 'error unknown' : f.err.toFixed(2)+' m off'} after ${f.d.toFixed(0)} m`
      const half = tip.offsetWidth/2
      tip.style.left = Math.min(r.width-half, Math.max(half, i/Math.max(1, frames.length-1)*r.width))+'px'
    })
    $('track').addEventListener('pointerleave', () => { $('tip').hidden = true })
  }
  show(i) { this.i = i; this.draw() }
  draw() {
    const c = $('chart'), w = c.clientWidth, h = c.clientHeight, dpr = Math.min(devicePixelRatio, 2), n = this.frames.length-1
    if (!w || n < 0) return
    this.max = Math.max(.01, ...this.frames.map(f => f.err ?? 0))
    c.width = w*dpr; c.height = h*dpr
    const x = c.getContext('2d'), X = i => i/Math.max(1, n)*w, base = h-20, Y = e => base-e/this.max*(base-20)
    x.scale(dpr, dpr)
    x.font = '13px Schola'; x.fillStyle = COLOR.dust; x.textBaseline = 'alphabetic'
    x.textAlign = 'left'; x.fillText('Position error', 0, 13)
    x.textAlign = 'right'; x.fillText(this.max.toFixed(2)+' m', w, 13)
    // Where the dataset's path disagrees with its own photos. See ROTATION_DRIFT_REPORT.md.
    if (this.rough) {
      const [a, b] = this.rough
      x.fillStyle = '#ffffff12'; x.fillRect(X(a), 20, X(b)-X(a), base-20)
      x.fillStyle = COLOR.dust; x.textAlign = 'left'; x.fillText('Reference unreliable', X(b)+6, 34)
    }
    const area = to => {
      x.beginPath(); x.moveTo(0, base)
      for (let i = 0; i <= to; i++) x.lineTo(X(i), Y(this.frames[i].err ?? 0))
      x.lineTo(X(to), base); x.closePath()
    }
    area(n); x.fillStyle = '#ffffff14'; x.fill()
    area(this.i); x.fillStyle = COLOR.gap+'40'; x.fill()
    x.beginPath()
    for (let i = 0; i <= n; i++) x[i ? 'lineTo' : 'moveTo'](X(i), Y(this.frames[i].err ?? 0))
    x.strokeStyle = COLOR.dust; x.lineWidth = 1; x.stroke()
    x.beginPath()
    for (let i = 0; i <= this.i; i++) x[i ? 'lineTo' : 'moveTo'](X(i), Y(this.frames[i].err ?? 0))
    x.strokeStyle = COLOR.gap; x.lineWidth = 2; x.stroke()
    x.strokeStyle = COLOR.line; x.beginPath(); x.moveTo(0, base+.5); x.lineTo(w, base+.5); x.stroke()
    x.fillStyle = COLOR.dust
    const total = this.frames[n].d, gap = [1, 2, 5, 10, 20, 50, 100, 200, 500].find(g => total/g <= 6) ?? 1000
    for (let m = 0; m <= total; m += gap) {
      const i = this.frames.findIndex(f => f.d >= m)
      x.textAlign = !m ? 'left' : X(i) > w-20 ? 'right' : 'center'; x.fillText(m+' m', X(i), h-4)
    }
    x.fillStyle = COLOR.sun; x.fillRect(Math.min(w-2, Math.max(0, X(this.i)-1)), 18, 2, base-18)
    x.beginPath(); x.arc(Math.min(w-5, Math.max(5, X(this.i))), Y(this.frames[this.i].err ?? 0), 5, 0, 7); x.fill()
  }
}
