import { apiRequest } from './client'

/**
 * Ingest all selected papers for a research project (download, extract, clean, chunk).
 * Uses an extended 5-minute timeout for multi-PDF streaming and CPU extraction.
 *
 * @param {number|string} projectId
 * @param {{ forceRedownload?: boolean, forceReprocess?: boolean, signal?: AbortSignal }} [options]
 */
export async function ingestProjectPapers(
  projectId,
  { forceRedownload = false, forceReprocess = false, signal } = {},
) {
  return apiRequest(`/api/v1/projects/${projectId}/ingest`, {
    method: 'POST',
    body: {
      force_redownload: forceRedownload,
      force_reprocess: forceReprocess,
    },
    signal,
    timeoutMs: 300000,
  })
}

/**
 * Ingest a single selected paper for a research project.
 *
 * @param {number|string} projectId
 * @param {number|string} paperId
 * @param {{ forceRedownload?: boolean, forceReprocess?: boolean, signal?: AbortSignal }} [options]
 */
export async function ingestSingleProjectPaper(
  projectId,
  paperId,
  { forceRedownload = false, forceReprocess = false, signal } = {},
) {
  return apiRequest(`/api/v1/projects/${projectId}/papers/${paperId}/ingest`, {
    method: 'POST',
    body: {
      force_redownload: forceRedownload,
      force_reprocess: forceReprocess,
    },
    signal,
    timeoutMs: 180000,
  })
}

/**
 * Fetch document ingestion status for a single project paper.
 * Note: Backend returns HTTP 404 before ingestion has ever been initiated for that paper.
 *
 * @param {number|string} projectId
 * @param {number|string} paperId
 * @param {{ signal?: AbortSignal }} [options]
 */
export async function getProjectPaperDocument(projectId, paperId, { signal } = {}) {
  return apiRequest(`/api/v1/projects/${projectId}/papers/${paperId}/document`, {
    method: 'GET',
    signal,
    timeoutMs: 20000,
  })
}

/**
 * Prepare selected chunked papers for AI search/analysis.
 * Uses an extended 5-minute timeout because first-time model initialization can take longer.
 *
 * @param {number|string} projectId
 * @param {{ forceReindex?: boolean, signal?: AbortSignal }} [options]
 */
export async function indexProjectPapers(
  projectId,
  { forceReindex = false, signal } = {},
) {
  return apiRequest(`/api/v1/projects/${projectId}/index`, {
    method: 'POST',
    body: {
      force_reindex: forceReindex,
    },
    signal,
    timeoutMs: 300000,
  })
}

/**
 * Retrieve aggregate and per-paper preparation/indexing status for a project.
 *
 * @param {number|string} projectId
 * @param {{ signal?: AbortSignal }} [options]
 */
export async function getProjectIndexStatus(projectId, { signal } = {}) {
  return apiRequest(`/api/v1/projects/${projectId}/index-status`, {
    method: 'GET',
    signal,
    timeoutMs: 30000,
  })
}

/**
 * Execute and persist the multi-agent research workflow for a project.
 * Uses an extended 5-minute timeout to cover bounded LLM execution budgets.
 *
 * @param {number|string} projectId
 * @param {{
 *   research_goal: string,
 *   paper_ids?: number[] | null,
 *   include_abstract_fallback?: boolean,
 *   max_papers?: number | null,
 * }} payload
 * @param {{ signal?: AbortSignal }} [options]
 */
export async function executeProjectWorkflow(projectId, payload, { signal } = {}) {
  return apiRequest(`/api/v1/projects/${projectId}/workflows`, {
    method: 'POST',
    body: payload,
    signal,
    timeoutMs: 300000,
  })
}

/**
 * Retrieve a previously persisted workflow execution result by workflow ID.
 *
 * @param {number|string} workflowId
 * @param {{ signal?: AbortSignal }} [options]
 */
export async function getWorkflowRun(workflowId, { signal } = {}) {
  return apiRequest(`/api/v1/workflows/${workflowId}`, {
    method: 'GET',
    signal,
    timeoutMs: 30000,
  })
}
