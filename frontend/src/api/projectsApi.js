import { apiRequest } from './client'

export function listProjects({ skip = 0, limit = 50, signal } = {}) {
  return apiRequest('/api/v1/projects', {
    method: 'GET',
    query: { skip, limit },
    signal,
  })
}

export function getProject(projectId, { signal } = {}) {
  return apiRequest(`/api/v1/projects/${projectId}`, {
    method: 'GET',
    signal,
  })
}

export function createProject(payload, { signal } = {}) {
  return apiRequest('/api/v1/projects', {
    method: 'POST',
    body: payload,
    signal,
  })
}

export function updateProject(projectId, payload, { signal } = {}) {
  return apiRequest(`/api/v1/projects/${projectId}`, {
    method: 'PATCH',
    body: payload,
    signal,
  })
}

export function deleteProject(projectId, { signal } = {}) {
  return apiRequest(`/api/v1/projects/${projectId}`, {
    method: 'DELETE',
    signal,
  })
}

export function listProjectSearchHistory(projectId, { skip = 0, limit = 10, signal } = {}) {
  return apiRequest(`/api/v1/projects/${projectId}/search-history`, {
    method: 'GET',
    query: { skip, limit },
    signal,
  })
}

export function listProjectWorkflows(projectId, { skip = 0, limit = 10, signal } = {}) {
  return apiRequest(`/api/v1/projects/${projectId}/workflows`, {
    method: 'GET',
    query: { skip, limit },
    signal,
  })
}
