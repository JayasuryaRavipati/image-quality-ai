export type QualityLabel = 'ACCEPTABLE' | 'DEGRADED' | 'DEFECTIVE'
export type Severity = 'low' | 'medium' | 'high'
export type IssueType =
  | 'blur'
  | 'underexposure'
  | 'overexposure'
  | 'noise'
  | 'low_contrast'
  | 'corruption'
  | 'visual_defect'

export interface Evidence {
  feature: string
  value: number
  clean_range: [number, number]
  clean_median: number
  relation: 'below' | 'above' | 'within'
  importance: number
  hint: string
}

export interface Issue {
  type: IssueType
  severity: Severity
  confidence: number
  uncertainty: number
  severity_score: number
  description: string
  evidence: Evidence[]
}

export interface Statistic {
  key: string
  label: string
  value: number
  unit: string
  clean_range: [number, number] | null
}

export interface ImageInfo {
  filename: string
  content_type: string
  size_bytes: number
  width: number
  height: number
  format: string
}

export interface AnalysisResult {
  id: string
  created_at: string
  quality_score: number
  quality_label: QualityLabel
  score_uncertainty: number
  issues: Issue[]
  candidates: Issue[]
  statistics: Statistic[]
  image: ImageInfo
  heatmaps: IssueType[]
  model_version: string
  processing_ms: number
  warnings: string[]
  image_url: string
  preview_url: string
  heatmap_url_template: string
}

export interface AnalysisSummary {
  id: string
  created_at: string
  filename: string
  width: number
  height: number
  quality_score: number
  quality_label: QualityLabel
  issue_types: IssueType[]
  model_version: string
  preview_url: string
}

export interface AnalysisPage {
  items: AnalysisSummary[]
  total: number
  limit: number
  offset: number
}

export interface BatchItem {
  filename: string
  ok: boolean
  result: AnalysisResult | null
  error: string | null
}

export interface BatchResponse {
  items: BatchItem[]
  succeeded: number
  failed: number
}

export interface Health {
  status: string
  model_loaded: boolean
  model_version: string | null
  database: string
  uptime_seconds: number
  analyses_count: number | null
}

export interface IssueMetrics {
  n_positive: number
  n_negative: number
  precision: number
  recall: number
  f1: number
  roc_auc: number | null
  average_precision: number | null
  brier: number
  ece: number
  recall_by_severity: Record<string, { n: number; recall: number }>
  severity_mae: number | null
  severity_bucket_accuracy: number | null
  confusion: number[][]
}

export interface SplitMetrics {
  n_samples: number
  macro_f1: number
  macro_roc_auc: number
  exact_match_ratio: number
  score_mae: number
  score_rmse: number
  score_pearson_r: number
  label_accuracy: number
  per_issue: Record<string, IssueMetrics>
  label_confusion: { labels: string[]; matrix: number[][] }
}

export interface ModelInfo {
  version: string
  trained_at: string
  issue_types: IssueType[]
  n_features: number
  thresholds: Record<string, number>
  metrics: Record<string, SplitMetrics>
  feature_importance: Record<string, Record<string, number>>
  training: {
    n_train: number
    n_test: number
    n_test_ood: number
    train_sources: string[]
    test_sources: string[]
    test_ood_sources: string[]
    positive_rate_train: Record<string, number>
    seed: number
  }
  score_bands: { acceptable_min: number; degraded_min: number }
  loaded_from: string
}

export const ISSUE_LABELS: Record<IssueType, string> = {
  blur: 'Blur',
  underexposure: 'Underexposure',
  overexposure: 'Overexposure',
  noise: 'Noise',
  low_contrast: 'Low contrast',
  corruption: 'Corruption',
  visual_defect: 'Visual defect',
}

export const LABEL_TEXT: Record<QualityLabel, string> = {
  ACCEPTABLE: 'Acceptable',
  DEGRADED: 'Degraded',
  DEFECTIVE: 'Potentially defective',
}
