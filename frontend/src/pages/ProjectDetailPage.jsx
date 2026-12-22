import { useEffect, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { Activity, ArrowLeft, ChevronRight, Edit3, Search, Trash2 } from 'lucide-react'
import {
  deleteProject,
  getProject,
  listProjectSearchHistory,
  listProjectWorkflows,
  updateProject,
} from '../api/projectsApi'
import { ConfirmDialog } from '../components/common/ConfirmDialog'
import { EmptyState, ErrorBanner, LoadingState, SuccessBanner } from '../components/common/StateViews'
import { StatusBadge } from '../components/common/StatusBadge'
import { ProjectFormModal } from '../components/projects/ProjectFormModal'
import { WorkflowRunLink } from '../components/workflow/WorkflowRunLink'
import { useApiQuery } from '../hooks/useApiQuery'
import { useAsyncMutation } from '../hooks/useAsyncMutation'
import { useProjectContext } from '../hooks/useProjectContext'
import { formatDateTime, formatSourcesList, formatYearRange } from '../utils/formatters'

export function ProjectDetailPage() {
  const { projectId } = useParams()
  const numericId = Number(projectId)
  const validId = Number.isInteger(numericId) && numericId > 0

  const navigate = useNavigate()
  const { setActiveProjectId, refreshProjects } = useProjectContext()

  const [editOpen, setEditOpen] = useState(false)
  const [deleteOpen, setDeleteOpen] = useState(false)
  const [successMsg, setSuccessMsg] = useState('')

  useEffect(() => {
    if (validId) {
      setActiveProjectId(numericId)
    }
  }, [validId, numericId, setActiveProjectId])

  const detailQuery = useApiQuery(
    (signal) => getProject(numericId, { signal }),
    [numericId],
    { enabled: validId },
  )
  const historyQuery = useApiQuery(
    (signal) => listProjectSearchHistory(numericId, { skip: 0, limit: 10, signal }),
    [numericId],
    { enabled: validId },
  )
  const workflowsQuery = useApiQuery(
    (signal) => listProjectWorkflows(numericId, { skip: 0, limit: 10, signal }),
    [numericId],
    { enabled: validId },
  )

  const updateMutation = useAsyncMutation((payload, signal) =>
    updateProject(numericId, payload, { signal }),
  )
  const deleteMutation = useAsyncMutation((signal) => deleteProject(numericId, { signal }))

  if (!validId) {
    return (
      <div className="space-y-4">
        <ErrorBanner error="Project ID must be a positive integer." title="Invalid Project ID" />
        <Link to="/projects" className="text-sm font-medium text-indigo-600 hover:underline">
          Back to Projects
        </Link>
      </div>
    )
  }

  const handleUpdate = async (payload) => {
    try {
      const updated = await updateMutation.mutate(payload)
      setEditOpen(false)
      setSuccessMsg(`Updated project "${updated.name}".`)
      detailQuery.refetch()
      refreshProjects()
    } catch {
      // Error surfaced inside modal.
    }
  }

  const handleDelete = async () => {
    try {
      await deleteMutation.mutate()
      refreshProjects()
      navigate('/projects', { replace: true })
    } catch {
      // Error surfaced on banner.
    }
  }

  const project = detailQuery.data

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <Link
          to="/projects"
          className="inline-flex items-center gap-1.5 text-sm font-medium text-slate-600 hover:text-slate-900"
        >
          <ArrowLeft className="h-4 w-4" aria-hidden="true" />
          Back to Projects
        </Link>

        {project ? (
          <div className="flex flex-wrap items-center gap-2">
            <Link
              to={`/projects/${project.id}/discover`}
              className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-1.5 text-sm font-medium text-white shadow-sm hover:bg-indigo-700"
            >
              <Search className="h-4 w-4" aria-hidden="true" />
              Discover Papers
            </Link>
            <button
              type="button"
              onClick={() => {
                updateMutation.resetError()
                setEditOpen(true)
              }}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-1.5 text-sm font-medium text-slate-700 hover:bg-slate-50"
            >
              <Edit3 className="h-4 w-4" aria-hidden="true" />
              Edit Project
            </button>
            <button
              type="button"
              onClick={() => {
                deleteMutation.resetError()
                setDeleteOpen(true)
              }}
              className="inline-flex items-center gap-1.5 rounded-lg border border-rose-200 bg-white px-3.5 py-1.5 text-sm font-medium text-rose-700 hover:bg-rose-50"
            >
              <Trash2 className="h-4 w-4" aria-hidden="true" />
              Delete
            </button>
          </div>
        ) : null}
      </div>

      {successMsg ? (
        <SuccessBanner message={successMsg} onDismiss={() => setSuccessMsg('')} />
      ) : null}

      {deleteMutation.error ? (
        <ErrorBanner error={deleteMutation.error} title="Unable to delete project" />
      ) : null}

      {detailQuery.loading ? (
        <LoadingState label="Loading project details..." rows={3} />
      ) : detailQuery.error ? (
        <ErrorBanner
          error={detailQuery.error}
          title="Could not load project"
          onRetry={detailQuery.refetch}
        />
      ) : project ? (
        <>
          <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
            <div className="flex flex-wrap items-start justify-between gap-4">
              <div>
                <div className="flex items-center gap-2">
                  <span className="text-xs font-semibold text-slate-400">#{project.id}</span>
                  <h1 className="text-2xl font-bold text-slate-900">{project.name}</h1>
                </div>
                <p className="mt-1 text-base font-medium text-indigo-700">
                  {project.research_topic}
                </p>
                {project.description ? (
                  <p className="mt-3 max-w-3xl text-sm text-slate-600">{project.description}</p>
                ) : null}
              </div>
              <StatusBadge label="Persisted in SQLite" variant="ok" />
            </div>

            <div className="mt-6 grid grid-cols-2 gap-4 border-t border-slate-100 pt-5 sm:grid-cols-4">
              <div>
                <p className="text-xs font-medium text-slate-500">Total Linked Papers</p>
                <p className="mt-1 text-xl font-bold text-slate-900">{project.total_papers}</p>
              </div>
              <div>
                <p className="text-xs font-medium text-slate-500">Selected Papers</p>
                <p className="mt-1 text-xl font-bold text-slate-900">{project.selected_papers}</p>
              </div>
              <div>
                <p className="text-xs font-medium text-slate-500">Search History Entries</p>
                <p className="mt-1 text-xl font-bold text-slate-900">
                  {project.search_history_count}
                </p>
              </div>
              <div>
                <p className="text-xs font-medium text-slate-500">Reports Metadata</p>
                <p className="mt-1 text-xl font-bold text-slate-900">{project.report_count}</p>
              </div>
            </div>

            <dl className="mt-5 grid grid-cols-1 gap-4 border-t border-slate-100 pt-5 text-sm sm:grid-cols-2 lg:grid-cols-4">
              <div>
                <dt className="text-xs font-medium text-slate-500">Subject Area</dt>
                <dd className="mt-0.5 font-medium text-slate-800">
                  {project.subject_area || 'Unspecified'}
                </dd>
              </div>
              <div>
                <dt className="text-xs font-medium text-slate-500">Year Range</dt>
                <dd className="mt-0.5 font-medium text-slate-800">
                  {formatYearRange(project.year_from, project.year_to)}
                </dd>
              </div>
              <div>
                <dt className="text-xs font-medium text-slate-500">Preferred Sources</dt>
                <dd className="mt-0.5 font-medium text-slate-800">
                  {formatSourcesList(project.preferred_sources)}
                </dd>
              </div>
              <div>
                <dt className="text-xs font-medium text-slate-500">Max Papers · Author</dt>
                <dd className="mt-0.5 font-medium text-slate-800">
                  {project.max_papers} · {project.author_name || 'No author set'}
                </dd>
              </div>
            </dl>
          </section>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
              <div className="flex items-center gap-2">
                <Search className="h-4 w-4 text-indigo-600" aria-hidden="true" />
                <h2 className="text-base font-semibold text-slate-900">Search History</h2>
              </div>
              <div className="mt-4">
                {historyQuery.loading ? (
                  <LoadingState label="Loading search history..." rows={2} />
                ) : historyQuery.error ? (
                  <ErrorBanner
                    error={historyQuery.error}
                    title="Failed to load search history"
                    onRetry={historyQuery.refetch}
                  />
                ) : !historyQuery.data || historyQuery.data.length === 0 ? (
                  <EmptyState
                    icon={Search}
                    title="No search history yet"
                    description="Collected search queries will appear here."
                  />
                ) : (
                  <ul className="divide-y divide-slate-200 text-sm">
                    {historyQuery.data.map((item) => (
                      <li key={item.id} className="flex items-center justify-between gap-3 py-2.5">
                        <div className="min-w-0">
                          <p className="truncate font-medium text-slate-900">{item.query}</p>
                          <p className="text-xs text-slate-500">
                            {item.source} · {formatDateTime(item.searched_at)}
                          </p>
                        </div>
                        <StatusBadge label={`${item.results_count} results`} />
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            </section>

            <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
              <div className="flex items-center gap-2">
                <Activity className="h-4 w-4 text-indigo-600" aria-hidden="true" />
                <h2 className="text-base font-semibold text-slate-900">Workflow Runs</h2>
              </div>
              <div className="mt-4">
                {workflowsQuery.loading ? (
                  <LoadingState label="Loading workflow runs..." rows={2} />
                ) : workflowsQuery.error ? (
                  <ErrorBanner
                    error={workflowsQuery.error}
                    title="Failed to load workflow runs"
                    onRetry={workflowsQuery.refetch}
                  />
                ) : !workflowsQuery.data || workflowsQuery.data.items.length === 0 ? (
                  <EmptyState
                    icon={Activity}
                    title="No workflow runs yet"
                    description="Multi-agent workflow executions for this project will appear here."
                  />
                ) : (
                  <ul className="divide-y divide-slate-200 text-sm">
                    {workflowsQuery.data.items.map((wf) => (
                      <li key={wf.id}>
                        <WorkflowRunLink
                          projectId={numericId}
                          workflow={wf}
                          className="flex items-center justify-between gap-3 rounded-xl px-2 py-2.5 transition-colors hover:bg-slate-50"
                        >
                          <div className="min-w-0">
                            <p className="truncate font-medium text-slate-900">{wf.query_focus}</p>
                            <p className="text-xs text-slate-500">
                              #{wf.id} · {wf.provider} ({wf.model}) · {formatDateTime(wf.created_at)}
                            </p>
                          </div>
                          <div className="flex shrink-0 items-center gap-2">
                            <StatusBadge label={wf.status} variant={wf.status} />
                            <ChevronRight
                              className="h-4 w-4 text-slate-400"
                              aria-hidden="true"
                            />
                          </div>
                        </WorkflowRunLink>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            </section>
          </div>
        </>
      ) : null}

      <ProjectFormModal
        open={editOpen}
        mode="edit"
        initialProject={project}
        loading={updateMutation.loading}
        error={updateMutation.error}
        onSubmit={handleUpdate}
        onClose={() => setEditOpen(false)}
      />

      <ConfirmDialog
        open={deleteOpen}
        title="Delete Research Project"
        message={
          project
            ? `Delete "${project.name}"? Project links, search history, report metadata, and workflow runs will be deleted while shared global Paper records remain untouched.`
            : ''
        }
        confirmLabel="Delete Project"
        loading={deleteMutation.loading}
        onConfirm={handleDelete}
        onCancel={() => setDeleteOpen(false)}
      />
    </div>
  )
}
