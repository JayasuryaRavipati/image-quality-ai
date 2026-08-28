import { useCallback, useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { api, ApiError, absoluteUrl } from '../api/client'
import type { AnalysisResult, AnalysisSummary } from '../types'
import { Dropzone } from '../components/Dropzone'
import { PageHeader } from '../components/PageHeader'
import { ResultPanel } from '../components/ResultPanel'
import { ErrorAlert, LabelTag, LoadingPanel, Panel, Spinner } from '../components/ui'
import { formatBytes, formatDate } from '../lib/format'

type Status = 'pending' | 'running' | 'done' | 'error'
interface Queued { id: string; file: File; preview: string; status: Status; result?: AnalysisResult; error?: string }

let counter = 0

function statusText(q: Queued) {
  if (q.status === 'running') return <><Spinner /> Analysing</>
  if (q.status === 'done') return 'Done'
  if (q.status === 'error') return 'Failed'
  return 'Queued'
}

export function AnalyzePage() {
  const [queue, setQueue] = useState<Queued[]>([])
  const [selected, setSelected] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [globalError, setGlobalError] = useState<string | null>(null)
  const [recent, setRecent] = useState<AnalysisSummary[] | null>(null)

  useEffect(() => () => queue.forEach((q) => URL.revokeObjectURL(q.preview)), []) // eslint-disable-line react-hooks/exhaustive-deps

  const doneCount = queue.filter((q) => q.status === 'done').length
  useEffect(() => {
    let alive = true
    api.list({ limit: 5 }).then((p) => alive && setRecent(p.items)).catch(() => alive && setRecent([]))
    return () => { alive = false }
  }, [doneCount])

  const addFiles = useCallback((files: File[]) => {
    setGlobalError(null)
    setQueue((prev) => {
      const room = Math.max(0, 12 - prev.length)
      const next = files.slice(0, room).map((file) => ({
        id: `f${++counter}`, file, preview: URL.createObjectURL(file), status: 'pending' as Status,
      }))
      if (files.length > room) setGlobalError(`Only ${room} more file${room === 1 ? '' : 's'} can be added (12 per batch).`)
      const merged = [...prev, ...next]
      if (!selected && merged.length) setSelected(merged[0].id)
      return merged
    })
  }, [selected])

  const remove = (id: string) => {
    setQueue((prev) => {
      const item = prev.find((q) => q.id === id)
      if (item) URL.revokeObjectURL(item.preview)
      const rest = prev.filter((q) => q.id !== id)
      if (selected === id) setSelected(rest[0]?.id ?? null)
      return rest
    })
  }

  const clear = () => { queue.forEach((q) => URL.revokeObjectURL(q.preview)); setQueue([]); setSelected(null); setGlobalError(null) }

  const run = async () => {
    const pending = queue.filter((q) => q.status === 'pending' || q.status === 'error')
    if (!pending.length) return
    setBusy(true)
    setGlobalError(null)
    for (const item of pending) {
      setQueue((prev) => prev.map((q) => (q.id === item.id ? { ...q, status: 'running', error: undefined } : q)))
      setSelected(item.id)
      try {
        const result = await api.analyze(item.file)
        setQueue((prev) => prev.map((q) => (q.id === item.id ? { ...q, status: 'done', result } : q)))
      } catch (err) {
        const message = err instanceof ApiError ? err.message : 'Unexpected error'
        setQueue((prev) => prev.map((q) => (q.id === item.id ? { ...q, status: 'error', error: message } : q)))
        if (err instanceof ApiError && (err.status === 0 || err.status === 503)) { setGlobalError(message); break }
      }
    }
    setBusy(false)
  }

  const current = useMemo(() => queue.find((q) => q.id === selected) ?? null, [queue, selected])
  const pendingCount = queue.filter((q) => q.status === 'pending' || q.status === 'error').length

  return (
    <>
      <PageHeader
        title="Analyse"
        subtitle="Score the technical quality of one or more images: blur, exposure, noise, contrast, corruption and visual defects, each with severity, confidence and supporting statistics."
      />
      <div className="grid-2">
        <div className="stack">
          <Panel title="Upload">
            <Dropzone onFiles={addFiles} disabled={busy} />
            {globalError && <div style={{ marginTop: 10 }}><ErrorAlert title="Upload" message={globalError} /></div>}
            {queue.length > 0 && (
              <div className="table-wrap" style={{ marginTop: 16 }}>
                <table className="tbl" data-testid="file-list">
                  <thead><tr><th></th><th>File</th><th>Status</th><th className="r">Score</th><th></th></tr></thead>
                  <tbody>
                    {queue.map((q) => (
                      <tr key={q.id} className={`clickable${q.id === selected ? ' selected' : ''}`} onClick={() => setSelected(q.id)}>
                        <td style={{ width: 48 }}><img className="thumb" src={q.preview} alt="" /></td>
                        <td>
                          <div className="ellipsis" style={{ fontWeight: 500 }}>{q.file.name}</div>
                          <div className={`sub${q.status === 'error' ? ' text-bad' : ''}`}>
                            {q.status === 'error' ? q.error : formatBytes(q.file.size)}
                            {q.result ? `, ${q.result.quality_label.toLowerCase()}` : ''}
                          </div>
                        </td>
                        <td style={{ whiteSpace: 'nowrap' }}><span className={`status ${q.status}`}>{statusText(q)}</span></td>
                        <td className="r num" style={{ fontWeight: 600 }}>{q.result ? Math.round(q.result.quality_score) : ''}</td>
                        <td className="r">{!busy && <button className="btn btn-link" aria-label={`Remove ${q.file.name}`} onClick={(e) => { e.stopPropagation(); remove(q.id) }}>Remove</button>}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <div className="queue-actions">
                  <span className="muted">{queue.length} file{queue.length === 1 ? '' : 's'}{doneCount ? `, ${doneCount} analysed` : ''}</span>
                  <span className="spacer" />
                  <button className="btn" onClick={clear} disabled={busy}>Clear</button>
                  <button className="btn btn-primary" onClick={run} disabled={busy || pendingCount === 0} data-testid="analyze-btn">
                    {busy ? <><Spinner /> Analysing</> : pendingCount > 1 ? `Analyse ${pendingCount} files` : pendingCount === 1 ? 'Analyse' : 'All analysed'}
                  </button>
                </div>
              </div>
            )}
          </Panel>
          {recent && recent.length > 0 && (
            <Panel title="Recent analyses" actions={<Link to="/history" className="btn btn-link">View all</Link>}>
              <div className="table-wrap">
                <table className="tbl">
                  <tbody>
                    {recent.map((a) => (
                      <tr key={a.id}>
                        <td style={{ width: 48 }}><img className="thumb" src={absoluteUrl(a.preview_url)} alt="" loading="lazy" /></td>
                        <td>
                          <Link to={`/analyses/${a.id}`} className="ellipsis" style={{ display: 'block', fontWeight: 500, color: 'inherit', maxWidth: 170 }}>{a.filename}</Link>
                          <div className="sub">{formatDate(a.created_at)}</div>
                        </td>
                        <td className="r num" style={{ fontWeight: 600 }}>{Math.round(a.quality_score)}</td>
                        <td className="r" style={{ whiteSpace: 'nowrap' }}><LabelTag label={a.quality_label} /></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Panel>
          )}
        </div>
        <div>
          {!current && (
            <div className="howto">
              <h3>How it works</h3>
              <ol>
                <li><b>Upload</b> one image or a batch of up to 12.</li>
                <li><b>Analyse.</b> 74 image statistics are computed and a calibrated model scores the image and each issue type.</li>
                <li><b>Review</b> the verdict, the evidence behind each issue, heatmaps and the statistics against clean-image ranges.</li>
              </ol>
              <p className="muted">Every analysis is stored and can be reopened from History.</p>
            </div>
          )}
          {current && current.status === 'pending' && (
            <Panel title="Preview">
              <div className="viewer"><img className="base" src={current.preview} alt={current.file.name} /></div>
              <p className="muted" style={{ marginTop: 10 }}>Ready to analyse <b>{current.file.name}</b>.</p>
            </Panel>
          )}
          {current && current.status === 'running' && <Panel><LoadingPanel title={`Analysing ${current.file.name}`} /></Panel>}
          {current && current.status === 'error' && <ErrorAlert title="Analysis failed" message={current.error ?? 'Unknown error'} onRetry={busy ? undefined : run} />}
          {current && current.status === 'done' && current.result && <ResultPanel result={current.result} localPreview={current.preview} />}
        </div>
      </div>
    </>
  )
}
