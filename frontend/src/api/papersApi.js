import { apiRequest } from './client'

/**
 * Collect academic papers from OpenAlex / Semantic Scholar and attach them
 * to the specified research project.
 *
 * Uses a 120s timeout because server-side paginated collection and
 * rate-limited retries across sources can exceed the default 20s timeout.
 *
 * @param {number|string} projectId
 * @param {{
 *   query?: string | null,
 *   sources?: Array<'openalex' | 'semantic_scholar'> | null,
 *   year_from?: number | null,
 *   year_to?: number | null,
 *   max_papers_per_source?: number | null,
 * }} payload
 * @param {{ signal?: AbortSignal }} [options]
 */
export async function collectProjectPapers(projectId, payload, { signal } = {}) {
  return apiRequest(`/api/v1/projects/${projectId}/collect`, {
    method: 'POST',
    body: payload,
    signal,
    timeoutMs: 120000,
  })
}

/**
 * Fetch papers associated with a research project.
 *
 * @param {number|string} projectId
 * @param {{ selectedOnly?: boolean, signal?: AbortSignal }} [options]
 */
export async function listProjectPapers(projectId, { selectedOnly = false, signal } = {}) {
  return apiRequest(`/api/v1/projects/${projectId}/papers`, {
    method: 'GET',
    query: {
      selected_only: selectedOnly,
    },
    signal,
  })
}

/**
 * Update a project's selection state or notes for a specific paper.
 *
 * @param {number|string} projectId
 * @param {number|string} paperId
 * @param {{ is_selected?: boolean, notes?: string | null }} payload
 * @param {{ signal?: AbortSignal }} [options]
 */
export async function updateProjectPaperSelection(
  projectId,
  paperId,
  payload,
  { signal } = {},
) {
  return apiRequest(`/api/v1/projects/${projectId}/papers/${paperId}`, {
    method: 'PATCH',
    body: payload,
    signal,
  })
}
