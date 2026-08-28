import type { AnalysisPage, AnalysisResult, BatchResponse, Health, ModelInfo, QualityLabel } from '../types'

export const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined)?.replace(/\/$/, '') ?? ''

export class ApiError extends Error {
  status: number
  code: string
  constructor(status: number, detail: string, code = 'error') {
    super(detail)
    this.status = status
    this.code = code
  }
}

async function parseError(res: Response): Promise<ApiError> {
  let detail = `${res.status} ${res.statusText}`
  let code = 'error'
  try {
    const body = await res.json()
    if (typeof body?.detail === 'string') detail = body.detail
    else if (Array.isArray(body?.detail)) detail = body.detail.map((d: { msg: string }) => d.msg).join('; ')
    if (typeof body?.code === 'string') code = body.code
  } catch {
    /* non-JSON error body */
  }
  return new ApiError(res.status, detail, code)
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response
  try {
    res = await fetch(`${API_BASE}${path}`, init)
  } catch {
    throw new ApiError(0, 'Cannot reach the analysis service. Check that the backend is running.', 'network')
  }
  if (!res.ok) throw await parseError(res)
  if (res.status === 204) return undefined as T
  return (await res.json()) as T
}

export function absoluteUrl(path: string): string {
  return `${API_BASE}${path}`
}

export const api = {
  health: () => request<Health>('/api/v1/health'),
  model: () => request<ModelInfo>('/api/v1/model'),
  analyze: (file: File) => {
    const form = new FormData()
    form.append('file', file, file.name)
    return request<AnalysisResult>('/api/v1/analyses', { method: 'POST', body: form })
  },
  analyzeBatch: (files: File[]) => {
    const form = new FormData()
    files.forEach((f) => form.append('files', f, f.name))
    return request<BatchResponse>('/api/v1/analyses/batch', { method: 'POST', body: form })
  },
  list: (params: { limit?: number; offset?: number; label?: QualityLabel | ''; issue?: string } = {}) => {
    const q = new URLSearchParams()
    if (params.limit) q.set('limit', String(params.limit))
    if (params.offset) q.set('offset', String(params.offset))
    if (params.label) q.set('label', params.label)
    if (params.issue) q.set('issue', params.issue)
    const qs = q.toString()
    return request<AnalysisPage>(`/api/v1/analyses${qs ? `?${qs}` : ''}`)
  },
  get: (id: string) => request<AnalysisResult>(`/api/v1/analyses/${id}`),
  remove: (id: string) => request<void>(`/api/v1/analyses/${id}`, { method: 'DELETE' }),
}
