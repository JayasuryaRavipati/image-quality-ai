import { useEffect, useState } from 'react'
import { NavLink, Route, Routes, Link } from 'react-router-dom'
import { api } from './api/client'
import type { Health } from './types'
import { AnalyzePage } from './pages/AnalyzePage'
import { HistoryPage } from './pages/HistoryPage'
import { AnalysisDetailPage } from './pages/AnalysisDetailPage'
import { ModelPage } from './pages/ModelPage'

function useHealth() {
  const [health, setHealth] = useState<Health | null | 'error'>(null)
  useEffect(() => {
    let alive = true
    const tick = () => api.health().then((h) => alive && setHealth(h)).catch(() => alive && setHealth('error'))
    tick()
    const id = setInterval(tick, 30000)
    return () => { alive = false; clearInterval(id) }
  }, [])
  return health
}

function Icon({ d }: { d: string }) {
  return <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={d} /></svg>
}

export default function App() {
  const health = useHealth()
  const ok = health && health !== 'error' && health.status === 'ok'
  const statusText = health === null ? 'Connecting…' : health === 'error' ? 'API unreachable' : ok ? 'API online' : 'API degraded'

  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="sidebar-brand">
          <Link to="/"><span className="mark">IQ</span>ImageQA</Link>
          <span className="sub">Image quality inspection</span>
        </div>
        <nav aria-label="Main">
          <NavLink to="/" end><Icon d="M12 16V4m0 0l-4 4m4-4l4 4M4 16v2a2 2 0 002 2h12a2 2 0 002-2v-2" />Analyse</NavLink>
          <NavLink to="/history"><Icon d="M3 5h18M3 12h18M3 19h18" />History</NavLink>
          <NavLink to="/model"><Icon d="M4 19V5m0 14h16M8 15l3-4 3 2 4-6" />Model</NavLink>
        </nav>
        <div className="sidebar-status">
          <div className="row"><span className={`dot ${health === null ? '' : ok ? 'ok' : 'bad'}`} />{statusText}</div>
          {health && health !== 'error' && <div className="row-sub">Model v{health.model_version} · {health.analyses_count ?? 0} records</div>}
          <a href="/docs" target="_blank" rel="noreferrer" className="row-sub">API documentation</a>
        </div>
      </aside>
      <div className="content">
        <main className="main">
          <Routes>
            <Route path="/" element={<AnalyzePage />} />
            <Route path="/history" element={<HistoryPage />} />
            <Route path="/analyses/:id" element={<AnalysisDetailPage />} />
            <Route path="/model" element={<ModelPage />} />
            <Route path="*" element={<div className="placeholder">Page not found. <Link to="/">Go to analysis</Link></div>} />
          </Routes>
        </main>
      </div>
    </div>
  )
}
