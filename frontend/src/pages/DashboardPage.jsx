import { useState } from 'react'
import { Link } from 'react-router-dom'
import {
  Activity,
  ArrowRight,
  BookOpen,
  CheckSquare,
  ChevronRight,
  FileText,
  FolderKanban,
  Plus,
  Search,
  Server,
} from 'lucide-react'
import {
  createProject,
  getProject,
  listProjectSearchHistory,
  listProjectWorkflows,
} from '../api/projectsApi'
import { EmptyState, ErrorBanner, LoadingState, SuccessBanner } from '../components/common/StateViews'
import { StatusBadge } from '../components/common/StatusBadge'
import { ProjectFormModal } from '../components/projects/ProjectFormModal'
import { WorkflowRunLink } from '../components/workflow/WorkflowRunLink'
import { useApiQuery } from '../hooks/useApiQuery'
import { useAsyncMutation } from '../hooks/useAsyncMutation'
import { useProjectContext } from '../hooks/useProjectContext'
import { formatDateTime, formatSourcesList, formatYearRange } from '../utils/formatters'

function StatCard({ label, value, icon: Icon, subtitle }) {
  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
      <div className="flex items-center justify-between">
        <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">{label}</p>
        <div className="rounded-lg bg-indigo-50 p-2 text-indigo-600">
          <Icon className="h-4 w-4" aria-hidden="true" />
        </div>
      </div>
      <p className="mt-2.5 text-2xl font-bold text-slate-900">{value}</p>
      {subtitle ? <p className="mt-1 text-xs text-slate-500">{subtitle}</p> : null}
    </div>
  )
}

export function DashboardPage() {
  const {
    health,
    healthLoading,
    healthError,
    refreshHealth,
    projects,
    totalProjects,
    projectsLoading,
    projectsError,
    refreshProjects,
    activeProjectId,
    setActiveProjectId,
  } = useProjectContext()

  const [createOpen, setCreateOpen] = useState(false)
  const [bannerMessage, setBannerMessage] = useState('')

  const projectDetailQuery = useApiQuery(
    (signal) => getProject(activeProjectId, { signal }),
    [activeProjectId],
    { enabled: Boolean(activeProjectId) },
  )

  const searchHistoryQuery = useApiQuery(
    (signal) => listProjectSearchHistory(activeProjectId, { skip: 0, limit: 5, signal }),
    [activeProjectId],
    { enabled: Boolean(activeProjectId) },
  )

  const workflowsQuery = useApiQuery(
    (signal) => listProjectWorkflows(activeProjectId, { skip: 0, limit: 5, signal }),
    [activeProjectId],
    { enabled: Boolean(activeProjectId) },
  )

  const createMutation = useAsyncMutation((payload, signal) => createProject(payload, { signal }))

  const handleCreateProject = async (payload) => {
    try {
      const created = await createMutation.mutate(payload)
      setCreateOpen(false)
      setActiveProjectId(created.id)
      refreshProjects()
      setBannerMessage(`Created project "${created.name}".`)
    } catch {
      // Error surfaced inside modal banner.
    }
  }

  const detail = projectDetailQuery.data
  const searches = searchHistoryQuery.data || []
  const workflows = workflowsQuery.data?.items || []

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Research Dashboard
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Monitor backend service health, manage research projects, and inspect recent activity.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <Link
            to="/projects"
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50"
          >
            All Projects
            <ArrowRight className="h-4 w-4" aria-hidden="true" />
          </Link>
          <button
            type="button"
            onClick={() => {
              createMutation.resetError()
              setCreateOpen(true)
            }}
            className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white shadow-sm hover:bg-indigo-700"
          >
            <Plus className="h-4 w-4" aria-hidden="true" />
            New Project
          </button>
        </div>
      </div>

      {bannerMessage ? (
        <SuccessBanner message={bannerMessage} onDismiss={() => setBannerMessage('')} />
      ) : null}

      {healthError ? (
        <ErrorBanner
          error={healthError}
          title="Backend health check failed"
          onRetry={refreshHealth}
        />
      ) : null}

      {projectsError ? (
        <ErrorBanner
          error={projectsError}
          title="Failed to load research projects"
          onRetry={refreshProjects}
        />
      ) : null}

      {/* Top Overview Cards */}
      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          label="Backend Service"
          value={healthLoading ? '...' : health ? health.status.toUpperCase() : 'Offline'}
          icon={Server}
          subtitle={
            health
              ? `${health.app_name} (v${health.version}, ${health.environment})`
              : 'Health endpoint unavailable'
          }
        />
        <StatCard
          label="Research Projects"
          value={projectsLoading ? '...' : totalProjects}
          icon={FolderKanban}
          subtitle="Persisted in SQLite database"
        />
        <StatCard
          label="Active Project Papers"
          value={
            !activeProjectId
              ? '—'
              : projectDetailQuery.loading
                ? '...'
                : detail
                  ? `${detail.selected_papers} / ${detail.total_papers}`
                  : '0 / 0'
          }
          icon={CheckSquare}
          subtitle="Selected vs total linked papers"
        />
        <StatCard
          label="Active Project Records"
          value={
            !activeProjectId
              ? '—'
              : projectDetailQuery.loading
                ? '...'
                : detail
                  ? `${detail.search_history_count} searches · ${detail.report_count} reports`
                  : '0 searches · 0 reports'
          }
          icon={FileText}
          subtitle={detail ? `Topic: ${detail.research_topic}` : 'Select or create a project'}
        />
      </section>

      {/* Active Project Summary & Recent Activity */}
      {projectsLoading ? (
        <LoadingState label="Loading project workspace..." rows={3} />
      ) : projects.length === 0 ? (
        <EmptyState
          title="No research projects yet"
          description="Create your first ResearchProject to configure a topic, preferred academic sources, and publication year range."
          action={
            <button
              type="button"
              onClick={() => {
                createMutation.resetError()
                setCreateOpen(true)
              }}
              className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-700"
            >
              <Plus className="h-4 w-4" aria-hidden="true" />
              Create First Project
            </button>
          }
        />
      ) : (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
          {/* Active Project Detail Snapshot */}
          <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm lg:col-span-1">
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-base font-semibold text-slate-900">Active Project</h2>
              {detail ? (
                <Link
                  to={`/projects/${detail.id}`}
                  className="text-xs font-semibold text-indigo-600 hover:text-indigo-700"
                >
                  Open details
                </Link>
              ) : null}
            </div>

            {projectDetailQuery.loading ? (
              <div className="mt-4">
                <LoadingState label="Fetching project counters..." rows={2} />
              </div>
            ) : projectDetailQuery.error ? (
              <div className="mt-4">
                <ErrorBanner
                  error={projectDetailQuery.error}
                  title="Could not load active project"
                  onRetry={projectDetailQuery.refetch}
                />
              </div>
            ) : detail ? (
              <dl className="mt-4 space-y-3 text-sm">
                <div>
                  <dt className="text-xs font-medium text-slate-500">Title</dt>
                  <dd className="font-semibold text-slate-900">{detail.name}</dd>
                </div>
                <div>
                  <dt className="text-xs font-medium text-slate-500">Research Topic</dt>
                  <dd className="text-slate-700">{detail.research_topic}</dd>
                </div>
                <div className="grid grid-cols-2 gap-3 pt-1">
                  <div>
                    <dt className="text-xs font-medium text-slate-500">Year Range</dt>
                    <dd className="text-slate-800">
                      {formatYearRange(detail.year_from, detail.year_to)}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-xs font-medium text-slate-500">Max Papers</dt>
                    <dd className="text-slate-800">{detail.max_papers}</dd>
                  </div>
                </div>
                <div>
                  <dt className="text-xs font-medium text-slate-500">Sources</dt>
                  <dd className="text-slate-800">
                    {formatSourcesList(detail.preferred_sources)}
                  </dd>
                </div>
                {detail.author_name ? (
                  <div>
                    <dt className="text-xs font-medium text-slate-500">Author Attribution</dt>
                    <dd className="text-slate-800">{detail.author_name}</dd>
                  </div>
                ) : null}
                <div>
                  <dt className="text-xs font-medium text-slate-500">Last Updated</dt>
                  <dd className="text-xs text-slate-600">{formatDateTime(detail.updated_at)}</dd>
                </div>
              </dl>
            ) : null}
          </section>

          {/* Recent Search & Workflow Activity */}
          <section className="space-y-6 lg:col-span-2">
            {/* Recent Workflow Runs */}
            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Activity className="h-4 w-4 text-indigo-600" aria-hidden="true" />
                  <h2 className="text-base font-semibold text-slate-900">
                    Recent Workflow Runs
                  </h2>
                </div>
                <span className="text-xs text-slate-500">
                  {workflowsQuery.data ? `${workflowsQuery.data.total} total` : ''}
                </span>
              </div>

              <div className="mt-4">
                {workflowsQuery.loading ? (
                  <LoadingState label="Loading recent workflow runs..." rows={2} />
                ) : workflowsQuery.error ? (
                  <ErrorBanner
                    error={workflowsQuery.error}
                    title="Unable to load workflow runs"
                    onRetry={workflowsQuery.refetch}
                  />
                ) : workflows.length === 0 ? (
                  <EmptyState
                    icon={Activity}
                    title="No workflow runs recorded for this project"
                    description="Persisted multi-agent literature-review executions will appear here once run."
                  />
                ) : (
                  <ul className="divide-y divide-slate-200">
                    {workflows.map((wf) => (
                      <li key={wf.id}>
                        <WorkflowRunLink
                          projectId={activeProjectId}
                          workflow={wf}
                          className="flex flex-wrap items-center justify-between gap-3 rounded-xl px-2 py-3 transition-colors hover:bg-slate-50"
                        >
                          <div className="min-w-0">
                            <p className="truncate text-sm font-medium text-slate-900">
                              {wf.query_focus}
                            </p>
                            <p className="mt-0.5 text-xs text-slate-500">
                              Run #{wf.id} · {wf.provider} ({wf.model}) · {wf.selected_paper_count}{' '}
                              paper(s) · {formatDateTime(wf.created_at)}
                            </p>
                          </div>
                          <div className="flex items-center gap-2">
                            {wf.is_mock ? <StatusBadge label="mock" variant="mock" /> : null}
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
            </div>

            {/* Recent Search History */}
            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Search className="h-4 w-4 text-indigo-600" aria-hidden="true" />
                  <h2 className="text-base font-semibold text-slate-900">
                    Recent Paper Search History
                  </h2>
                </div>
              </div>

              <div className="mt-4">
                {searchHistoryQuery.loading ? (
                  <LoadingState label="Loading search history..." rows={2} />
                ) : searchHistoryQuery.error ? (
                  <ErrorBanner
                    error={searchHistoryQuery.error}
                    title="Unable to load search history"
                    onRetry={searchHistoryQuery.refetch}
                  />
                ) : searches.length === 0 ? (
                  <EmptyState
                    icon={BookOpen}
                    title="No search queries recorded yet"
                    description="Project paper-collection searches recorded by the backend will appear here."
                  />
                ) : (
                  <ul className="divide-y divide-slate-200">
                    {searches.map((entry) => (
                      <li
                        key={entry.id}
                        className="flex flex-wrap items-center justify-between gap-3 py-2.5 text-sm"
                      >
                        <div className="min-w-0">
                          <p className="truncate font-medium text-slate-900">{entry.query}</p>
                          <p className="text-xs text-slate-500">
                            Source: {entry.source} · {formatDateTime(entry.searched_at)}
                          </p>
                        </div>
                        <StatusBadge label={`${entry.results_count} results`} variant="neutral" />
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            </div>
          </section>
        </div>
      )}

      <ProjectFormModal
        open={createOpen}
        mode="create"
        loading={createMutation.loading}
        error={createMutation.error}
        onSubmit={handleCreateProject}
        onClose={() => setCreateOpen(false)}
      />
    </div>
  )
}
