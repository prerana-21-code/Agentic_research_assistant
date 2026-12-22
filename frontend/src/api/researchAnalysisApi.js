import { apiRequest } from './client'

/**
 * Execute and persist a Version 1.0 RAG-powered direct research synthesis run.
 * Uses a 4-minute timeout to cover balanced retrieval and bounded LLM synthesis + repair.
 *
 * @param {number|string} projectId
 * @param {{
 *   research_goal: string,
 *   paper_ids?: number[] | null,
 *   include_abstract_fallback?: boolean,
 * }} payload
 * @param {{ signal?: AbortSignal }} [options]
 */
export async function startResearchAnalysis(projectId, payload, { signal } = {}) {
  const body = {
    research_goal: payload.research_goal,
    include_abstract_fallback: Boolean(payload.include_abstract_fallback),
  }

  if (Array.isArray(payload.paper_ids) && payload.paper_ids.length > 0) {
    body.paper_ids = payload.paper_ids
  }

  return apiRequest(`/api/v1/projects/${projectId}/research-analysis`, {
    method: 'POST',
    body,
    signal,
    timeoutMs: 240000,
  })
}

/**
 * Retrieve a persisted Version 1.0 research synthesis run by analysis ID.
 *
 * @param {number|string} analysisId
 * @param {{ signal?: AbortSignal }} [options]
 */
export async function getResearchAnalysis(analysisId, { signal } = {}) {
  return apiRequest(`/api/v1/research-analyses/${analysisId}`, {
    method: 'GET',
    signal,
    timeoutMs: 30000,
  })
}

/**
 * List persisted Version 1.0 research synthesis runs for a project (newest first).
 *
 * @param {number|string} projectId
 * @param {{ skip?: number, limit?: number, signal?: AbortSignal }} [options]
 */
export async function listProjectResearchAnalyses(
  projectId,
  { skip = 0, limit = 20, signal } = {},
) {
  return apiRequest(`/api/v1/projects/${projectId}/research-analyses`, {
    method: 'GET',
    query: { skip, limit },
    signal,
    timeoutMs: 30000,
  })
}

/**
 * Delete a persisted ResearchAnalysisRun database record only (preserves papers and PDFs).
 *
 * @param {number|string} analysisId
 * @param {{ signal?: AbortSignal }} [options]
 */
export async function deleteResearchAnalysis(analysisId, { signal } = {}) {
  return apiRequest(`/api/v1/research-analyses/${analysisId}`, {
    method: 'DELETE',
    signal,
    timeoutMs: 20000,
  })
}
