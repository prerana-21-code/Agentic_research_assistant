export const ANALYSIS_MODE_DIRECT = 'direct'
export const ANALYSIS_MODE_MULTI_AGENT = 'workflow'

/**
 * Create a small lock that prevents duplicate analysis submissions while a run is active.
 */
export function createRunLock() {
  let locked = false
  return {
    isLocked: () => locked,
    tryAcquire: () => {
      if (locked) return false
      locked = true
      return true
    },
    release: () => {
      locked = false
    },
  }
}

/**
 * Build the navigation target for a successful multi-agent workflow response.
 * Uses the persisted workflow_id and project_id returned by the backend.
 *
 * @param {{ workflow_id?: number, project_id?: number } | null | undefined} workflowResponse
 * @param {{ projectId: number|string, selectedPapers?: Array<object> }} options
 */
export function resolveWorkflowNavigation(
  workflowResponse,
  { projectId, selectedPapers = [] } = {},
) {
  const workflowId = Number(workflowResponse?.workflow_id)
  if (!Number.isInteger(workflowId) || workflowId <= 0) {
    throw new Error('The workflow did not return a valid workflow ID.')
  }

  const responseProjectId = Number(workflowResponse?.project_id)
  const resolvedProjectId =
    Number.isInteger(responseProjectId) && responseProjectId > 0
      ? responseProjectId
      : Number(projectId)

  return {
    workflowId,
    projectId: resolvedProjectId,
    path: `/projects/${resolvedProjectId}/workflows/${workflowId}`,
    state: {
      workflowResponse,
      selectedPapersSnapshot: selectedPapers,
    },
  }
}
