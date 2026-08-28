import { Link } from 'react-router-dom'
import type { AnalysisResult, IssueType } from '../types'
import { absoluteUrl } from '../api/client'
import { ScoreGauge } from './ScoreGauge'
import { IssueTable } from './IssueCard'
import { StatsGrid } from './StatsGrid'
import { ImageViewer } from './ImageViewer'
import { LabelTag, Panel } from './ui'
import { formatBytes, formatDate } from '../lib/format'

const LABEL_BLURB: Record<AnalysisResult['quality_label'], string> = {
  ACCEPTABLE: 'No significant quality problems were detected. The image is suitable for use.',
  DEGRADED: 'The image is usable but its quality is noticeably reduced by the issues listed below.',
  DEFECTIVE: 'The image is likely unusable: severe degradation or a defect was detected.',
}

interface Props {
  result: AnalysisResult
  showImage?: boolean
  localPreview?: string
  showOpenLink?: boolean
}

export function ResultPanel({ result, showImage = true, localPreview, showOpenLink = true }: Props) {
  const heatmapUrl = (issue: IssueType) => absoluteUrl(result.heatmap_url_template.replace('{issue}', issue))
  const topIssue = result.issues[0]?.type ?? null
  return (
    <div className="stack" data-testid="result-panel">
      <Panel title="Assessment" actions={showOpenLink ? <Link to={`/analyses/${result.id}`} className="btn btn-sm">Open record</Link> : undefined}>
        <div className="summary-grid">
          <ScoreGauge score={result.quality_score} uncertainty={result.score_uncertainty} />
          <div className="verdict">
            <LabelTag label={result.quality_label} />
            <p>{LABEL_BLURB[result.quality_label]}</p>
            {result.warnings.length > 0 && <p className="text-warn" style={{ marginTop: 8, fontWeight: 500 }}>{result.warnings.join(' ')}</p>}
          </div>
        </div>
        <dl className="meta-row">
          <div><dt>File</dt><dd className="ellipsis">{result.image.filename}</dd></div>
          <div><dt>Dimensions</dt><dd>{result.image.width} × {result.image.height} px, {result.image.format}</dd></div>
          <div><dt>Size</dt><dd>{formatBytes(result.image.size_bytes)}</dd></div>
          <div><dt>Analysed</dt><dd>{formatDate(result.created_at)}</dd></div>
          <div><dt>Processing</dt><dd>{result.processing_ms} ms, model v{result.model_version}</dd></div>
          <div><dt>Record</dt><dd className="mono" title={result.id}>{result.id.slice(0, 12)}</dd></div>
        </dl>
      </Panel>

      {showImage && (
        <Panel title="Image">
          <ImageViewer
            key={result.id}
            src={localPreview ?? absoluteUrl(result.preview_url)}
            alt={result.image.filename}
            heatmaps={result.heatmaps}
            heatmapUrl={heatmapUrl}
            initialIssue={topIssue && result.heatmaps.includes(topIssue) ? topIssue : null}
          />
        </Panel>
      )}

      <Panel title={`Detected issues (${result.issues.length})`}>
        {result.issues.length === 0 ? (
          <p className="muted">No issue crossed its calibrated detection threshold.</p>
        ) : (
          <IssueTable issues={result.issues} />
        )}
        {result.candidates.length > 0 && (
          <>
            <div className="subhead">Possible issues, below detection threshold</div>
            <IssueTable issues={result.candidates} candidate />
          </>
        )}
      </Panel>

      <Panel title="Image statistics">
        <StatsGrid stats={result.statistics} />
        <div className="note">Clean range is the 5th to 95th percentile of the statistic on clean training images. Out-of-range values are the interpretable basis for the decision above.</div>
      </Panel>
    </div>
  )
}
