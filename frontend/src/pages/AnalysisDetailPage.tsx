import { useCallback, useEffect, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { api, ApiError, absoluteUrl } from '../api/client'
import type { AnalysisResult } from '../types'
import { ResultPanel } from '../components/ResultPanel'
import { ErrorAlert, LoadingPanel, Panel } from '../components/ui'
import { PageHeader } from '../components/PageHeader'

export function AnalysisDetailPage() {
  const { id = '' } = useParams()
  const navigate = useNavigate()
  const [result, setResult] = useState<AnalysisResult | null>(null)
  const [error, setError] = useState<ApiError | null>(null)
  const [deleting, setDeleting] = useState(false)

  const load = useCallback(async () => {
    setError(null)
    setResult(null)
    try {
      setResult(await api.get(id))
    } catch (err) {
      setError(err instanceof ApiError ? err : new ApiError(0, 'Failed to load analysis'))
    }
  }, [id])

  useEffect(() => { void load() }, [load])

  const remove = async () => {
    if (!window.confirm('Delete this analysis record and its stored image?')) return
    setDeleting(true)
    try {
      await api.remove(id)
      navigate('/history')
    } catch (err) {
      setError(err instanceof ApiError ? err : new ApiError(0, 'Delete failed'))
      setDeleting(false)
    }
  }

  return (
    <div className="stack">
      <PageHeader
        title={result ? result.image.filename : 'Analysis'}
        subtitle={<><Link to="/history">History</Link> / record <span className="mono">{id}</span></>}
        actions={result && (
          <>
            <a className="btn" href={absoluteUrl(result.image_url)} target="_blank" rel="noreferrer">Download original</a>
            <button className="btn btn-danger" onClick={remove} disabled={deleting}>{deleting ? 'Deleting…' : 'Delete record'}</button>
          </>
        )}
      />
      {error && (
        <ErrorAlert title={error.status === 404 ? 'Analysis not found' : 'Could not load analysis'} message={error.message} onRetry={error.status === 404 ? undefined : load} />
      )}
      {!error && !result && <Panel><LoadingPanel title="Loading analysis…" /></Panel>}
      {result && <ResultPanel result={result} showOpenLink={false} />}
    </div>
  )
}
