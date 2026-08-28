import { render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { describe, expect, it } from 'vitest'
import { ScoreGauge } from '../components/ScoreGauge'
import { IssueTable } from '../components/IssueCard'
import { ResultPanel } from '../components/ResultPanel'
import type { AnalysisResult } from '../types'

const result: AnalysisResult = {
  id: 'abc', created_at: '2026-01-01T00:00:00Z', quality_score: 42.4, quality_label: 'DEGRADED', score_uncertainty: 1.2,
  issues: [{ type: 'blur', severity: 'medium', confidence: 0.91, uncertainty: 0.03, severity_score: 0.5, description: 'soft', evidence: [
    { feature: 'laplacian_var', value: 12, clean_range: [100, 900], clean_median: 400, relation: 'below', importance: 0.2, hint: 'lower means softer edges' },
  ] }],
  candidates: [], statistics: [{ key: 'brightness_mean', label: 'Mean brightness', value: 120, unit: '', clean_range: [60, 180] }],
  image: { filename: 'x.jpg', content_type: 'image/jpeg', size_bytes: 1234, width: 100, height: 50, format: 'JPEG' },
  heatmaps: ['blur'], model_version: '1.0.0', processing_ms: 55, warnings: [], image_url: '/api/v1/analyses/abc/image',
  preview_url: '/api/v1/analyses/abc/preview', heatmap_url_template: '/api/v1/analyses/abc/heatmap/{issue}',
}

describe('ScoreGauge', () => {
  it('renders the rounded score', () => {
    render(<ScoreGauge score={81.6} />)
    expect(screen.getByTestId('score-value')).toHaveTextContent('82')
  })
})

describe('IssueTable', () => {
  it('shows type, severity, confidence and evidence on demand', async () => {
    render(<IssueTable issues={result.issues} />)
    expect(screen.getByText('Blur')).toBeInTheDocument()
    expect(screen.getByText('medium', { selector: '.sev' })).toBeInTheDocument()
    expect(screen.getByTitle(/Calibrated probability/)).toHaveTextContent('91%')
    screen.getByRole('button', { name: 'Why?' }).click()
    expect(await screen.findByText(/Laplacian variance/)).toBeInTheDocument()
  })
})

describe('ResultPanel', () => {
  it('renders label, issues, statistics and heatmap controls', () => {
    render(<MemoryRouter><ResultPanel result={result} /></MemoryRouter>)
    expect(screen.getByText('Degraded', { selector: '.tag' })).toBeInTheDocument()
    expect(screen.getAllByTestId('issue-card')).toHaveLength(1)
    expect(screen.getByText('Mean brightness')).toBeInTheDocument()
    expect(screen.getByRole('group', { name: /heatmaps/i })).toBeInTheDocument()
  })
})
