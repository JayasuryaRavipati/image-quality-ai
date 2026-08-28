import { scoreColor } from '../lib/format'

export function ScoreGauge({ score, uncertainty }: { score: number; uncertainty?: number }) {
  const pct = Math.max(0, Math.min(100, score))
  return (
    <div role="img" aria-label={`Quality score ${Math.round(score)} out of 100`}>
      <div className="score-value">
        <span data-testid="score-value">{Math.round(score)}</span>
        <small>/ 100{uncertainty !== undefined && uncertainty > 0 ? ` · ± ${uncertainty.toFixed(1)}` : ''}</small>
      </div>
      <div className="score-bar">
        <i style={{ width: `${pct}%`, background: scoreColor(score) }} />
        <u style={{ left: '40%' }} /><u style={{ left: '70%' }} />
      </div>
      <div className="score-caption">Quality score · bands at 40 / 70</div>
    </div>
  )
}
