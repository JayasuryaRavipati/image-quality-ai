import type { Statistic } from '../types'
import { formatNumber } from '../lib/format'

export function StatsGrid({ stats }: { stats: Statistic[] }) {
  return (
    <div className="table-wrap">
      <table className="tbl">
        <thead>
          <tr><th>Statistic</th><th className="r">Value</th><th>Unit</th><th>Clean range (p5–p95)</th><th>Status</th></tr>
        </thead>
        <tbody>
          {stats.map((s) => {
            const out = s.clean_range ? s.value < s.clean_range[0] || s.value > s.clean_range[1] : false
            return (
              <tr key={s.key}>
                <td>{s.label}</td>
                <td className="r num">{formatNumber(s.value)}</td>
                <td className="muted">{s.unit || '–'}</td>
                <td className="num muted">{s.clean_range ? `${formatNumber(s.clean_range[0])} – ${formatNumber(s.clean_range[1])}` : '–'}</td>
                <td>{s.clean_range ? (out ? <span className="text-warn" style={{ fontWeight: 600 }}>Out of range</span> : <span className="muted">Normal</span>) : '–'}</td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}
