import { apiRequest } from './client'

export function getHealth({ signal } = {}) {
  return apiRequest('/health', { method: 'GET', signal, timeoutMs: 8000 })
}
