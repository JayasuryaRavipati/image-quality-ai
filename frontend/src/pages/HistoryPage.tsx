import { useCallback, useEffect, useState } from 'react'
import { Link, useNavigate, useSearchParams } from 'react-router-dom'
import { api, ApiError, absoluteUrl } from '../api/client'
import type { AnalysisPage, QualityLabel } from '../types'
import { ISSUE_LABELS } from '../types'
import { EmptyState, ErrorAlert, LabelTag } from '../components/ui'
import { PageHeader } from '../components/PageHeader'
import { formatDate } from '../lib/format'

const PAGE = 25

export function HistoryPage() {
  const [params, setParams] = useSearchParams()
  const navigate = useNavigate()
  const label = (params.get('label') ?? '') as QualityLabel | ''
  const issue = params.get('issue') ?? ''
  const offset = Number(params.get('offset') ?? 0)
  const [page, setPage] = useState<AnalysisPage | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  const load = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      setPage(await api.list({ limit: PAGE, offset, label, issue }))
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Failed to load history')
    } finally {
      setLoading(false)
    }
  }, [offset, label, issue])

  useEffect(() => { void load() }, [load])

  const update = (patch: Record<string, string>) => {
    const next = new URLSearchParams(params)
    Object.entries(patch).forEach(([k, v]) => (v ? next.set(k, v) : next.delete(k)))
    if (!('offset' in patch)) next.delete('offset')
    setParams(next)
  }

  return (
    <>
      <PageHeader title="History" subtitle="Every analysis is stored with its score, issues, statistics and heatmaps." actions={<Link to="/" className="btn btn-primary">New analysis</Link>} />
      <div className="toolbar">
        <select className="select" value={label} onChange={(e) => update({ label: e.target.value })} aria-label="Filter by label">
          <option value="">All labels</option>
          <option value="ACCEPTABLE">Acceptable</option>
          <option value="DEGRADED">Degraded</option>
          <option value="DEFECTIVE">Potentially defective</option>
        </select>
        <select className="select" value={issue} onChange={(e) => update({ issue: e.target.value })} aria-label="Filter by issue">
          <option value="">All issues</option>
          {Object.entries(ISSUE_LABELS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
        </select>
        {page && <span className="count">{page.total} record{page.total === 1 ? '' : 's'}</span>}
      </div>

      {error && <div><ErrorAlert title="Could not load history" message={error} onRetry={load} /></div>}
      {loading && !error && (
        <div className="stack" style={{ gap: 12 }}>{Array.from({ length: 6 }).map((_, i) => <div key={i} className="skeleton" />)}</div>
      )}
      {!loading && !error && page && page.items.length === 0 && (
        <EmptyState title="No analyses found">
          <p>{label || issue ? 'Nothing matches the current filters.' : 'Upload an image to create the first record.'}</p>
        </EmptyState>
      )}
      {!loading && !error && page && page.items.length > 0 && (
        <>
          <div className="table-wrap">
            <table className="tbl">
              <thead>
                <tr><th></th><th>File</th><th>Analysed</th><th>Dimensions</th><th className="r">Score</th><th>Label</th><th>Issues</th><th></th></tr>
              </thead>
              <tbody>
                {page.items.map((a) => (
                  <tr key={a.id} className="clickable" onClick={() => navigate(`/analyses/${a.id}`)}>
                    <td style={{ width: 52 }}><img className="thumb" src={absoluteUrl(a.preview_url)} alt="" loading="lazy" /></td>
                    <td style={{ fontWeight: 500, maxWidth: 260, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }} title={a.filename}>{a.filename}</td>
                    <td className="muted" style={{ whiteSpace: 'nowrap' }}>{formatDate(a.created_at)}</td>
                    <td className="num muted">{a.width} × {a.height}</td>
                    <td className="r num" style={{ fontWeight: 600 }}>{Math.round(a.quality_score)}</td>
                    <td><LabelTag label={a.quality_label} /></td>
                    <td>{a.issue_types.length ? a.issue_types.map((t) => ISSUE_LABELS[t]).join(', ') : <span className="muted">none</span>}</td>
                    <td className="r"><Link to={`/analyses/${a.id}`} onClick={(e) => e.stopPropagation()}>Open</Link></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="pager">
            <span>{offset + 1}–{Math.min(offset + PAGE, page.total)} of {page.total}</span>
            <span className="spacer" />
            <button className="btn btn-sm" disabled={offset === 0} onClick={() => update({ offset: String(Math.max(0, offset - PAGE)) })}>Previous</button>
            <button className="btn btn-sm" disabled={offset + PAGE >= page.total} onClick={() => update({ offset: String(offset + PAGE) })}>Next</button>
          </div>
        </>
      )}
    </>
  )
}
