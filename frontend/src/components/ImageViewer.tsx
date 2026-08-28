import { useState } from 'react'
import type { IssueType } from '../types'
import { ISSUE_LABELS } from '../types'

interface Props {
  src: string
  alt: string
  heatmaps?: IssueType[]
  heatmapUrl?: (issue: IssueType) => string
  initialIssue?: IssueType | null
}

export function ImageViewer({ src, alt, heatmaps = [], heatmapUrl, initialIssue = null }: Props) {
  const [active, setActive] = useState<IssueType | null>(initialIssue)
  const overlay = active && heatmapUrl && heatmaps.includes(active) ? heatmapUrl(active) : null
  return (
    <div>
      <div className="viewer">
        <img className="base" src={src} alt={alt} />
        {overlay && <img className="overlay" src={overlay} alt={`${ISSUE_LABELS[active!]} heatmap`} />}
      </div>
      {heatmaps.length > 0 && (
        <div className="viewer-tools" role="group" aria-label="Localisation heatmaps">
          <span>Heatmap overlay</span>
          <div className="segmented">
            <button type="button" className={active === null ? 'active' : ''} onClick={() => setActive(null)}>Off</button>
            {heatmaps.map((h) => (
              <button key={h} type="button" className={active === h ? 'active' : ''} onClick={() => setActive(h)}>{ISSUE_LABELS[h]}</button>
            ))}
          </div>
          <span className="legend">low <i /> high</span>
        </div>
      )}
    </div>
  )
}
