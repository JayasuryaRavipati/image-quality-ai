import { useCallback, useEffect, useState } from 'react'
import { api, ApiError } from '../api/client'
import type { ModelInfo, SplitMetrics } from '../types'
import { ISSUE_LABELS, type IssueType } from '../types'
import { featureLabel } from '../lib/features'
import { ErrorAlert, LoadingPanel, Panel } from '../components/ui'
import { PageHeader } from '../components/PageHeader'

const SPLIT_TITLES: Record<string, string> = {
  test: 'Held-out Kodak + USC-SIPI images (unseen)',
  test_ood: 'scikit-image photographs (unseen, different domain)',
}

function pct(v: number | null | undefined) { return v == null ? '–' : `${(v * 100).toFixed(1)}%` }
function num(v: number | null | undefined, d = 3) { return v == null ? '–' : v.toFixed(d) }

function ConfusionMatrix({ cm }: { cm: SplitMetrics['label_confusion'] }) {
  return (
    <div className="table-wrap">
      <table className="cm">
        <thead>
          <tr><th>truth \ predicted</th>{cm.labels.map((l) => <th key={l}>{l}</th>)}</tr>
        </thead>
        <tbody>
          {cm.matrix.map((row, i) => (
            <tr key={cm.labels[i]}>
              <th>{cm.labels[i]}</th>
              {row.map((v, j) => <td key={j} className={i === j ? 'diag' : ''}>{v}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function SplitSection({ name, m }: { name: string; m: SplitMetrics }) {
  return (
    <Panel title={`${SPLIT_TITLES[name] ?? name} · ${m.n_samples} samples`} flush>
      <div className="kpis">
        <div className="kpi"><div className="k">Macro F1</div><div className="v">{num(m.macro_f1)}</div></div>
        <div className="kpi"><div className="k">Macro ROC-AUC</div><div className="v">{num(m.macro_roc_auc)}</div></div>
        <div className="kpi"><div className="k">Score MAE</div><div className="v">{num(m.score_mae, 1)}</div></div>
        <div className="kpi"><div className="k">Label accuracy</div><div className="v">{pct(m.label_accuracy)}</div></div>
        <div className="kpi"><div className="k">Exact match (7 flags)</div><div className="v">{pct(m.exact_match_ratio)}</div></div>
      </div>
      <div className="table-wrap">
        <table className="tbl">
          <thead><tr><th>Issue</th><th className="r">n+</th><th className="r">Precision</th><th className="r">Recall</th><th className="r">F1</th><th className="r">ROC-AUC</th><th className="r">AP</th><th className="r">ECE</th><th>Recall low / med / high</th><th className="r">Severity MAE</th></tr></thead>
          <tbody>
            {Object.entries(m.per_issue).map(([k, v]) => (
              <tr key={k}>
                <td>{ISSUE_LABELS[k as IssueType] ?? k}</td>
                <td className="r num">{v.n_positive}</td>
                <td className="r num">{num(v.precision)}</td><td className="r num">{num(v.recall)}</td><td className="r num">{num(v.f1)}</td><td className="r num">{num(v.roc_auc)}</td><td className="r num">{num(v.average_precision)}</td><td className="r num">{num(v.ece)}</td>
                <td className="num">{['low', 'medium', 'high'].map((b) => v.recall_by_severity[b] ? num(v.recall_by_severity[b].recall, 2) : '–').join(' / ')}</td>
                <td className="r num">{num(v.severity_mae)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="subhead">Quality label confusion matrix</div>
      <ConfusionMatrix cm={m.label_confusion} />
    </Panel>
  )
}

export function ModelPage() {
  const [info, setInfo] = useState<ModelInfo | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [issue, setIssue] = useState<IssueType>('blur')

  const load = useCallback(async () => {
    setError(null)
    try { setInfo(await api.model()) } catch (err) { setError(err instanceof ApiError ? err.message : 'Failed to load model info') }
  }, [])
  useEffect(() => { void load() }, [load])

  if (error) return <ErrorAlert title="Model information unavailable" message={error} onRetry={load} />
  if (!info) return <Panel><LoadingPanel title="Loading model card…" /></Panel>

  const imp = Object.entries(info.feature_importance[issue] ?? {}).sort((a, b) => b[1] - a[1]).slice(0, 12)
  const maxImp = Math.max(1e-6, ...imp.map(([, v]) => v))

  return (
    <div className="stack">
      <PageHeader title="Model card" subtitle={`Hybrid model v${info.version}: ${info.n_features} engineered image statistics feed calibrated gradient-boosting classifiers (one per issue), severity regressors and a quality-score regressor. Evaluation uses images never seen during training.`} />
      <Panel title="Version and data">
        <div className="grid-2" style={{ gridTemplateColumns: '1fr 1fr' }}>
          <dl className="kv">
            <dt>Model version</dt><dd>{info.version}</dd>
            <dt>Trained at</dt><dd>{info.trained_at}</dd>
            <dt>Artifact</dt><dd className="mono">{info.loaded_from}</dd>
            <dt>Features</dt><dd>{info.n_features}</dd>
            <dt>Seed</dt><dd>{info.training.seed}</dd>
            <dt>Score bands</dt><dd>≥ {info.score_bands.acceptable_min} acceptable · ≥ {info.score_bands.degraded_min} degraded · below: potentially defective</dd>
          </dl>
          <dl className="kv">
            <dt>Training</dt><dd>{info.training.n_train} views of {info.training.train_sources.length} clean source images (Kodak + USC-SIPI)</dd>
            <dt>Held-out test</dt><dd>{info.training.n_test} views of {info.training.test_sources.length} unseen source images</dd>
            <dt>Out-of-domain</dt><dd>{info.training.n_test_ood} views of {info.training.test_ood_sources.length} scikit-image photographs</dd>
            <dt>Thresholds</dt><dd>{Object.entries(info.thresholds).map(([k, v]) => `${ISSUE_LABELS[k as IssueType]} ${v.toFixed(2)}`).join(' · ')}</dd>
          </dl>
        </div>
      </Panel>
      {Object.entries(info.metrics).map(([name, m]) => <SplitSection key={name} name={name} m={m} />)}
      <Panel title="Feature importance · permutation importance (ROC-AUC drop) on the held-out set" flush>
        <div className="segmented" style={{ marginBottom: 16 }}>
          {info.issue_types.map((t) => <button key={t} type="button" className={issue === t ? 'active' : ''} onClick={() => setIssue(t)}>{ISSUE_LABELS[t]}</button>)}
        </div>
        <div className="table-wrap">
          <table className="tbl">
            <thead><tr><th>Feature</th><th>Key</th><th style={{ width: '40%' }}>Importance</th><th className="r">Value</th></tr></thead>
            <tbody>
              {imp.map(([k, v]) => (
                <tr key={k}>
                  <td>{featureLabel(k)}</td>
                  <td className="mono muted">{k}</td>
                  <td><div className="imp-bar"><i style={{ width: `${Math.max(1, (v / maxImp) * 100)}%` }} /></div></td>
                  <td className="r num">{v.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>
    </div>
  )
}
