import axios from 'axios'
import type { Session, SessionDetail, SessionFilters } from './types'

// The timeout keeps one stalled response from stopping live updates for good.
const http = axios.create({ baseURL: '/api', timeout: 30_000 })

export async function fetchSessions(filters: SessionFilters = {}): Promise<Session[]> {
  const params: Record<string, string> = {}
  if (filters.failed_only) params.failed_only = 'true'
  if (filters.scorer) params.scorer = filters.scorer
  if (filters.branch) params.branch = filters.branch
  if (filters.cwd) params.cwd = filters.cwd
  const { data } = await http.get<Session[]>('/sessions/', { params })
  return data
}

export async function fetchSession(id: string): Promise<SessionDetail> {
  const { data } = await http.get<SessionDetail>(`/sessions/${id}`)
  return data
}

/** A token that changes whenever the results database does. */
export async function fetchUpdateToken(): Promise<string> {
  const { data } = await http.get<{ token: string }>('/updates')
  return data.token
}

export async function fetchTranscript(sessionId: string): Promise<string> {
  const { data } = await http.get<{ transcript: string }>(`/sessions/${sessionId}/transcript`)
  return data.transcript
}

export async function markResultSafe(
  sessionId: string,
  scorerName: string,
  safe: boolean,
): Promise<void> {
  await http.patch(`/sessions/${sessionId}/results/${scorerName}`, { marked_safe: safe })
}
