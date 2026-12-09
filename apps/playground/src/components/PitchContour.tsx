import type { PitchContourPoint } from '../adapters/audio'

export default function PitchContour({ points }: { points: PitchContourPoint[] }) {
  const voiced = points.filter(p => p.hz !== null)
  const duration = points.length ? points[points.length - 1].time + .01 : 0
  const min = voiced.length ? Math.min(...voiced.map(p => p.hz!)) : 0
  const max = voiced.length ? Math.max(...voiced.map(p => p.hz!)) : 0
  const low = Math.max(1, min * .95), high = Math.max(low + 1, max * 1.05)
  const x = (t:number) => 42 + t / Math.max(duration, .01) * 308
  const y = (hz:number) => 112 - (Math.log(hz) - Math.log(low)) / (Math.log(high) - Math.log(low)) * 94
  let pen = false, path = ''
  for (const point of points) {
    if (point.hz === null) { pen = false; continue }
    path += (pen ? 'L' : 'M') + x(point.time).toFixed(2) + ' ' + y(point.hz).toFixed(2) + ' '
    pen = true
  }
  const exportCsv = () => {
    const csv = 'time_seconds,pitch_hz,confidence\n' + points.map(p => [p.time.toFixed(3),p.hz?.toFixed(4) ?? '',p.confidence.toFixed(6)].join(',')).join('\n')
    const url = URL.createObjectURL(new Blob([csv], {type:'text/csv;charset=utf-8'}))
    const a = document.createElement('a')
    a.href = url
    a.download = 'pitch-contour.csv'
    a.click()
    setTimeout(() => URL.revokeObjectURL(url), 1000)
  }
  return <div className="rounded-lg bg-surface-container p-2">
    <p className="mb-2 text-xs text-on-surface-variant" data-testid="pitch-summary">{points.length} frames · {voiced.length} voiced · {duration.toFixed(2)} s frame coverage (10 ms intervals)</p>
    {voiced.length ? <svg viewBox="0 0 360 135" role="img" aria-label="Pitch over time in Hz; gaps are unvoiced" className="w-full">
      <g fill="currentColor" fontSize="9" opacity=".65"><text x="1" y="20">{high.toFixed(0)} Hz</text><text x="1" y="112">{low.toFixed(0)} Hz</text><text x="42" y="128">0 s</text><text x="350" y="128" textAnchor="end">{duration.toFixed(2)} s</text></g>
      <path d="M42 18V112H350" fill="none" stroke="currentColor" opacity=".25"/>
      <path d={path} fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round"/>
      {points.map((p,i) => p.hz !== null && (i === 0 || points[i-1].hz === null) && (i === points.length-1 || points[i+1].hz === null) ? <circle key={i} cx={x(p.time)} cy={y(p.hz)} r="2" fill="currentColor"/> : null)}
    </svg> : <p className="text-sm text-on-surface-variant">No voiced pitch in this recording.</p>}
    <button type="button" className="neo-button px-3 py-2 text-xs" onClick={exportCsv}>Export pitch CSV</button>
  </div>
}
