import { useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { Check, Edit3, Eye, Plus, Search, Trash2 } from 'lucide-react'
import { createProject, deleteProject, listProjects, updateProject } from '../api/projectsApi'
import { ConfirmDialog } from '../components/common/ConfirmDialog'
import { EmptyState, ErrorBanner, LoadingState, SuccessBanner } from '../components/common/StateViews'
import { StatusBadge } from '../components/common/StatusBadge'
import { ProjectFormModal } from '../components/projects/ProjectFormModal'
import { useApiQuery } from '../hooks/useApiQuery'
import { useAsyncMutation } from '../hooks/useAsyncMutation'
import { useProjectContext } from '../hooks/useProjectContext'
import { formatDateTime, formatSourcesList, formatYearRange } from '../utils/formatters'

const PAGE_SIZE = 12

export function ProjectsPage() {
  const { activeProjectId, setActiveProjectId, refreshProjects } = useProjectContext()

  const [skip, setSkip] = useState(0)
  const [filterText, setFilterText] = useState('')
  const [modalMode, setModalMode] = useState('create')
  const [modalOpen, setModalOpen] = useState(false)
  const [editingProject, setEditingProject] = useState(null)
  const [deletingProject, setDeletingProject] = useState(null)
  const [successMsg, setSuccessMsg] = useState('')

  const listQuery = useApiQuery(
    (signal) => listProjects({ skip, limit: PAGE_SIZE, signal }),
    [skip],
  )

  const createMutation = useAsyncMutation((payload, signal) => createProject(payload, { signal }))
  const updateMutation = useAsyncMutation((id, payload, signal) =>
    updateProject(id, payload, { signal }),
  )
  const deleteMutation = useAsyncMutation((id, signal) => deleteProject(id, { signal }))

  const projects = useMemo(() => listQuery.data?.items || [], [listQuery.data])
  const total = listQuery.data?.total ?? 0

  const filteredProjects = useMemo(() => {
    const q = filterText.trim().toLowerCase()
    if (!q) return projects
    return projects.filter(
      (p) =>
        p.name.toLowerCase().includes(q) ||
        p.research_topic.toLowerCase().includes(q) ||
        (p.subject_area || '').toLowerCase().includes(q) ||
        (p.author_name || '').toLowerCase().includes(q),
    )
  }, [projects, filterText])

  const openCreate = () => {
    createMutation.resetError()
    setEditingProject(null)
    setModalMode('create')
    setModalOpen(true)
  }

  const openEdit = (project) => {
    updateMutation.resetError()
    setEditingProject(project)
    setModalMode('edit')
    setModalOpen(true)
  }

  const handleSave = async (payload) => {
    try {
      if (modalMode === 'edit' && editingProject) {
        const updated = await updateMutation.mutate(editingProject.id, payload)
        setModalOpen(false)
        setSuccessMsg(`Updated project "${updated.name}".`)
      } else {
        const created = await createMutation.mutate(payload)
        setModalOpen(false)
        setSkip(0)
        setActiveProjectId(created.id)
        setSuccessMsg(`Created project "${created.name}".`)
      }
      listQuery.refetch()
      refreshProjects()
    } catch {
      // Mutation error displayed inside ProjectFormModal.
    }
  }

  const handleConfirmDelete = async () => {
    if (!deletingProject) return
    const target = deletingProject
    try {
      await deleteMutation.mutate(target.id)
      setDeletingProject(null)
      if (projects.length === 1 && skip > 0) {
        setSkip(Math.max(0, skip - PAGE_SIZE))
      } else {
        listQuery.refetch()
      }
      refreshProjects()
      setSuccessMsg(`Deleted project "${target.name}". Shared catalog papers remain preserved.`)
    } catch {
      // Error surfaced cleanly via deleteMutation.error banner.
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Research Projects
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Create, inspect, edit, and manage research project workspaces stored in SQLite.
          </p>
        </div>

        <button
          type="button"
          onClick={openCreate}
          className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white shadow-sm hover:bg-indigo-700"
        >
          <Plus className="h-4 w-4" aria-hidden="true" />
          New Project
        </button>
      </div>

      {successMsg ? (
        <SuccessBanner message={successMsg} onDismiss={() => setSuccessMsg('')} />
      ) : null}

      {deleteMutation.error ? (
        <ErrorBanner
          error={deleteMutation.error}
          title="Failed to delete project"
          onRetry={deleteMutation.resetError}
        />
      ) : null}

      {listQuery.error ? (
        <ErrorBanner
          error={listQuery.error}
          title="Unable to load projects"
          onRetry={listQuery.refetch}
        />
      ) : null}

      {/* Filter Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white px-4 py-3 shadow-sm">
        <div className="relative min-w-0 flex-1 sm:max-w-sm">
          <Search
            className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-400"
            aria-hidden="true"
          />
          <input
            type="search"
            value={filterText}
            onChange={(e) => setFilterText(e.target.value)}
            placeholder="Filter current page by name, topic, subject, author..."
            className="w-full rounded-lg border border-slate-300 py-1.5 pl-9 pr-3 text-sm text-slate-900 focus:border-indigo-500 focus:outline-none"
          />
        </div>
        <p className="text-xs font-medium text-slate-500">
          Showing {filteredProjects.length} of {total} total project(s)
        </p>
      </div>

      {listQuery.loading ? (
        <LoadingState label="Loading research projects..." rows={4} />
      ) : total === 0 ? (
        <EmptyState
          title="No projects found"
          description="Create a ResearchProject to begin organizing literature reviews."
          action={
            <button
              type="button"
              onClick={openCreate}
              className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-700"
            >
              <Plus className="h-4 w-4" aria-hidden="true" />
              Create Research Project
            </button>
          }
        />
      ) : filteredProjects.length === 0 ? (
        <EmptyState
          title="No matching projects on this page"
          description="Clear the filter query to view all loaded projects."
          action={
            <button
              type="button"
              onClick={() => setFilterText('')}
              className="rounded-lg border border-slate-300 bg-white px-3.5 py-1.5 text-sm font-medium text-slate-700 hover:bg-slate-50"
            >
              Clear Filter
            </button>
          }
        />
      ) : (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          {filteredProjects.map((project) => {
            const isActive = project.id === activeProjectId
            return (
              <article
                key={project.id}
                className={`flex flex-col justify-between rounded-2xl border bg-white p-5 shadow-sm transition-shadow hover:shadow-sm ${
                  isActive ? 'border-indigo-400 ring-1 ring-indigo-500/20' : 'border-slate-200'
                }`}
              >
                <div>
                  <div className="flex items-start justify-between gap-3">
                    <div className="min-w-0">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="text-xs font-semibold text-slate-400">#{project.id}</span>
                        <h2 className="truncate text-base font-semibold text-slate-900">
                          {project.name}
                        </h2>
                        {isActive ? <StatusBadge label="Active" variant="ok" /> : null}
                      </div>
                      <p className="mt-1 text-sm font-medium text-indigo-700">
                        {project.research_topic}
                      </p>
                    </div>
                  </div>

                  {project.description ? (
                    <p className="mt-2 line-clamp-2 text-sm text-slate-600">{project.description}</p>
                  ) : null}

                  <dl className="mt-4 grid grid-cols-2 gap-x-4 gap-y-2 border-t border-slate-100 pt-3 text-xs">
                    <div>
                      <dt className="text-slate-400">Subject Area</dt>
                      <dd className="font-medium text-slate-700">
                        {project.subject_area || 'Unspecified'}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-slate-400">Year Range</dt>
                      <dd className="font-medium text-slate-700">
                        {formatYearRange(project.year_from, project.year_to)}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-slate-400">Preferred Sources</dt>
                      <dd className="font-medium text-slate-700">
                        {formatSourcesList(project.preferred_sources)}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-slate-400">Max Papers</dt>
                      <dd className="font-medium text-slate-700">{project.max_papers}</dd>
                    </div>
                    {project.author_name ? (
                      <div className="col-span-2">
                        <dt className="text-slate-400">Report Author</dt>
                        <dd className="font-medium text-slate-700">{project.author_name}</dd>
                      </div>
                    ) : null}
                    <div className="col-span-2">
                      <dt className="text-slate-400">Updated</dt>
                      <dd className="text-slate-600">{formatDateTime(project.updated_at)}</dd>
                    </div>
                  </dl>
                </div>

                <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-3">
                  <div className="flex flex-wrap items-center gap-2">
                    <Link
                      to={`/projects/${project.id}`}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
                    >
                      <Eye className="h-3.5 w-3.5" aria-hidden="true" />
                      View
                    </Link>
                    {!isActive ? (
                      <button
                        type="button"
                        onClick={() => setActiveProjectId(project.id)}
                        className="inline-flex items-center gap-1 rounded-lg border border-indigo-200 bg-indigo-50 px-3 py-1.5 text-xs font-medium text-indigo-700 hover:bg-indigo-100"
                      >
                        <Check className="h-3.5 w-3.5" aria-hidden="true" />
                        Set Active
                      </button>
                    ) : null}
                  </div>

                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => openEdit(project)}
                      aria-label={`Edit ${project.name}`}
                      className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100"
                    >
                      <Edit3 className="h-3.5 w-3.5" aria-hidden="true" />
                      Edit
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        deleteMutation.resetError()
                        setDeletingProject(project)
                      }}
                      aria-label={`Delete ${project.name}`}
                      className="inline-flex items-center gap-1 rounded-lg border border-rose-200 px-2.5 py-1.5 text-xs font-medium text-rose-700 hover:bg-rose-50"
                    >
                      <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                      Delete
                    </button>
                  </div>
                </div>
              </article>
            )
          })}
        </div>
      )}

      {/* Pagination */}
      {total > PAGE_SIZE ? (
        <div className="flex items-center justify-between rounded-xl border border-slate-200 bg-white px-4 py-3 text-sm">
          <span className="text-slate-600">
            Showing {skip + 1}–{Math.min(skip + PAGE_SIZE, total)} of {total}
          </span>
          <div className="flex gap-2">
            <button
              type="button"
              disabled={skip === 0}
              onClick={() => setSkip(Math.max(0, skip - PAGE_SIZE))}
              className="rounded-lg border border-slate-300 px-3 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
            >
              Previous
            </button>
            <button
              type="button"
              disabled={skip + PAGE_SIZE >= total}
              onClick={() => setSkip(skip + PAGE_SIZE)}
              className="rounded-lg border border-slate-300 px-3 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
            >
              Next
            </button>
          </div>
        </div>
      ) : null}

      <ProjectFormModal
        open={modalOpen}
        mode={modalMode}
        initialProject={editingProject}
        loading={modalMode === 'edit' ? updateMutation.loading : createMutation.loading}
        error={modalMode === 'edit' ? updateMutation.error : createMutation.error}
        onSubmit={handleSave}
        onClose={() => setModalOpen(false)}
      />

      <ConfirmDialog
        open={Boolean(deletingProject)}
        title="Delete Research Project"
        message={
          deletingProject
            ? `Delete "${deletingProject.name}"? Its project-specific paper selections, search history, report metadata, and workflow runs will be deleted. Globally shared Paper catalog records are preserved.`
            : ''
        }
        confirmLabel="Delete Project"
        loading={deleteMutation.loading}
        onConfirm={handleConfirmDelete}
        onCancel={() => setDeletingProject(null)}
      />
    </div>
  )
}
