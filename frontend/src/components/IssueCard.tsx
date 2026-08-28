import { useState } from 'react'
import type { Issue } from '../types'
import { ISSUE_LABELS } from '../types'
import { SeverityText } from './ui'
import { formatNumber } from '../lib/format'
import { featureLabel } from '../lib/features'

export function IssueRow({ issue, candidate = false }: { issue: Issue; candidate?: boolean }) {
  const [open, setOpen] = useState(false)
  const conf = Math.round(issue.confidence * 100)
  return (
    <>
      <tr data-testid="issue-card">
        <td>
          <div style={{ fontWeight: 600 }}>{ISSUE_LABELS[issue.type]}</div>
          <div className="sub">{issue.description}</div>
        </td>
        <td>
          {candidate ? <span className="muted">Below threshold</span> : (
            <div className="meter" title={`Estimated degradation strength ${Math.round(issue.severity_score * 100)} / 100`}>
              <div className="bar"><i className={`sev-bar ${issue.severity}`} style={{ width: `${Math.round(issue.severity_score * 100)}%` }} /></div>
              <b><SeverityText severity={issue.severity} /></b>
            </div>
          )}
        </td>
        <td>
          <div className="meter" title={`Calibrated probability that this issue is present. Ensemble spread ± ${Math.round(issue.uncertainty * 100)}%`}>
            <div className="bar"><i style={{ width: `${conf}%` }} /></div>
            <b>{conf}%</b>
            {issue.uncertainty > 0.02 && <small>±{Math.round(issue.uncertainty * 100)}</small>}
          </div>
        </td>
        <td className="r">
          {issue.evidence.length > 0 && (
            <button className="btn btn-link" onClick={() => setOpen((o) => !o)} aria-expanded={open}>{open ? 'Hide' : 'Why?'}</button>
          )}
        </td>
      </tr>
      {open && (
        <tr className="expand">
          <td colSpan={4}>
            <div className="muted" style={{ marginBottom: 6 }}>Top contributing statistics for this image, compared with the range measured on clean training images (5th–95th percentile).</div>
            <table className="evidence">
              <tbody>
                {issue.evidence.map((e) => (
                  <tr key={e.feature}>
                    <td>{featureLabel(e.feature)}</td>
                    <td className="mono">{formatNumber(e.value)}</td>
                    <td><span className={`rel ${e.relation}`}>{e.relation}</span> clean range {formatNumber(e.clean_range[0])} – {formatNumber(e.clean_range[1])}</td>
                    <td className="muted">{e.hint}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </td>
        </tr>
      )}
    </>
  )
}

export function IssueTable({ issues, candidate = false }: { issues: Issue[]; candidate?: boolean }) {
  return (
    <div className="table-wrap">
      <table className="tbl">
        <thead>
          <tr><th style={{ width: '40%' }}>Issue</th><th>Severity</th><th>Confidence</th><th className="r"></th></tr>
        </thead>
        <tbody>
          {issues.map((i) => <IssueRow key={i.type} issue={i} candidate={candidate} />)}
        </tbody>
      </table>
    </div>
  )
}
