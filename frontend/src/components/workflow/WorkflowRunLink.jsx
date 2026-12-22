import { Link } from 'react-router-dom'

export function WorkflowRunLink({ projectId, workflow, className = '', children }) {
  const workflowId = workflow?.id
  if (!workflowId) return null

  const responseProjectId = Number(workflow?.project_id)
  const resolvedProjectId =
    Number.isInteger(responseProjectId) && responseProjectId > 0
      ? responseProjectId
      : projectId
  const to = resolvedProjectId
    ? `/projects/${resolvedProjectId}/workflows/${workflowId}`
    : `/workflows/${workflowId}`

  return (
    <Link to={to} className={className}>
      {children}
    </Link>
  )
}
