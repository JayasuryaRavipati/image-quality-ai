import type { ReactNode } from 'react'
import type { QualityLabel, Severity } from '../types'
import { LABEL_TEXT } from '../types'

export function Spinner({ size = 14 }: { size?: number }) {
  return <span className="spinner" style={{ width: size, height: size }} aria-hidden="true" />
}

export function LoadingPanel({ title }: { title: string }) {
  return <div className="loading" role="status" aria-live="polite"><Spinner size={20} /> {title}</div>
}

export function ErrorAlert({ title, message, onRetry, action }: { title?: string; message: string; onRetry?: () => void; action?: ReactNode }) {
  return (
    <div className="alert error" role="alert">
      <div className="body">
        <strong>{title ?? 'Something went wrong'}</strong>
        <p>{message}</p>
      </div>
      {onRetry && <button className="btn btn-sm" onClick={onRetry}>Retry</button>}
      {action}
    </div>
  )
}

export function EmptyState({ title, children }: { title: string; children?: ReactNode }) {
  return <div className="empty"><h3>{title}</h3>{children}</div>
}

export function LabelTag({ label }: { label: QualityLabel }) {
  return <span className={`tag ${label}`}>{LABEL_TEXT[label]}</span>
}

export function SeverityText({ severity }: { severity: Severity }) {
  return <span className={`sev ${severity}`}>{severity}</span>
}

export function Panel({ title, actions, children, flush = false, className = '' }: { title?: ReactNode; actions?: ReactNode; children: ReactNode; flush?: boolean; className?: string }) {
  return (
    <section className={`panel ${className}`}>
      {(title || actions) && (
        <div className="panel-head">
          {title && <h2>{title}</h2>}
          {actions && <div className="btn-row">{actions}</div>}
        </div>
      )}
      <div className={`panel-body${flush ? ' flush' : ''}`}>{children}</div>
    </section>
  )
}
