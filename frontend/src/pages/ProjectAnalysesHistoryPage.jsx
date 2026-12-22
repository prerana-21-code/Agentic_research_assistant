import { useCallback, useEffect, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  CheckCircle2,
  Clock,
  FileText,
  History,
  RefreshCw,
  Trash2,
} from 'lucide-react'
import { getProject } from '../api/projectsApi'
import {
  deleteResearchAnalysis,
  listProjectResearchAnalyses,
} from '../api/researchAnalysisApi'
import { ConfirmDialog } from '../components/common/ConfirmDialog'
import {
  EmptyState,
  ErrorBanner,
  LoadingState,
  SuccessBanner,
} from '../components/common/StateViews'
import { useProjectContext } from '../hooks/useProjectContext'
import { formatDateTime } from '../utils/formatters'

const PAGE_SIZE = 20

function AnalysisStatusPill({ status }) {
  if (status === 'completed') {
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-0.5 text-xs font-medium text-emerald-700 ring-1 ring-inset ring-emerald-600/20">
        <CheckCircle2 className="h-3 w-3" aria-hidden="true" />
        Completed
      </span>
    )
  }
  if (status === 'insufficient_evidence') {
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-amber-50 px-2.5 py-0.5 text-xs font-medium text-amber-800 ring-1 ring-inset ring-amber-600/20">
        <AlertTriangle className="h-3 w-3" aria-hidden="true" />
        Insufficient Evidence
      </span>
    )
  }
  return (
    <span className="inline-flex items-center gap-1 rounded-full bg-rose-50 px-2.5 py-0.5 text-xs font-medium text-rose-700 ring-1 ring-inset ring-rose-600/20">
      <AlertTriangle className="h-3 w-3" aria-hidden="true" />
      Failed
    </span>
  )
}

export function ProjectAnalysesHistoryPage() {
  const { projectId: routeProjectId } = useParams()
  const { activeProjectId, setActiveProjectId } = useProjectContext()

  const numericProjectId = Number(routeProjectId)
  const validProjectId = Number.isInteger(numericProjectId) && numericProjectId > 0
  const targetProjectId = validProjectId ? numericProjectId : null

  const [project, setProject] = useState(null)
  const [items, setItems] = useState([])
  const [total, setTotal] = useState(0)
  const [loading, setLoading] = useState(true)
  const [loadingMore, setLoadingMore] = useState(false)
  const [error, setError] = useState(null)

  const [deleteTarget, setDeleteTarget] = useState(null)
  const [deleting, setDeleting] = useState(false)
  const [deleteError, setDeleteError] = useState(null)
  const [deleteSuccess, setDeleteSuccess] = useState('')

  useEffect(() => {
    if (targetProjectId && targetProjectId !== activeProjectId) {
      setActiveProjectId(targetProjectId)
    }
  }, [targetProjectId, activeProjectId, setActiveProjectId])

  const loadHistory = useCallback(
    async (signal) => {
      if (!targetProjectId) {
        setLoading(false)
        return
      }
      setLoading(true)
      setError(null)
      try {
        const [projectData, listData] = await Promise.all([
          getProject(targetProjectId, { signal }),
          listProjectResearchAnalyses(targetProjectId, {
            skip: 0,
            limit: PAGE_SIZE,
            signal,
          }),
        ])
        if (signal?.aborted) return
        setProject(projectData)
        setItems(Array.isArray(listData?.items) ? listData.items : [])
        setTotal(typeof listData?.total === 'number' ? listData.total : 0)
      } catch (err) {
        if (!err?.isAborted && !signal?.aborted) {
          setError(err)
        }
      } finally {
        if (!signal?.aborted) {
          setLoading(false)
        }
      }
    },
    [targetProjectId],
  )

  useEffect(() => {
    const controller = new AbortController()
    loadHistory(controller.signal)
    return () => controller.abort()
  }, [loadHistory])

  const handleLoadMore = async () => {
    if (!targetProjectId || loadingMore || items.length >= total) return
    setLoadingMore(true)
    setError(null)
    try {
      const nextPage = await listProjectResearchAnalyses(targetProjectId, {
        skip: items.length,
        limit: PAGE_SIZE,
      })
      const nextItems = Array.isArray(nextPage?.items) ? nextPage.items : []
      setItems((prev) => [...prev, ...nextItems])
      if (typeof nextPage?.total === 'number') {
        setTotal(nextPage.total)
      }
    } catch (err) {
      setError(err)
    } finally {
      setLoadingMore(false)
    }
  }

  const handleConfirmDelete = async () => {
    if (!deleteTarget || deleting) return
    setDeleting(true)
    setDeleteError(null)
    try {
      await deleteResearchAnalysis(deleteTarget.id)
      setItems((prev) => prev.filter((item) => item.id !== deleteTarget.id))
      setTotal((prev) => Math.max(0, prev - 1))
      setDeleteSuccess(
        'Analysis record removed from history. Your papers and PDFs remain untouched.',
      )
      setDeleteTarget(null)
    } catch (err) {
      setDeleteError(err)
    } finally {
      setDeleting(false)
    }
  }

  if (!targetProjectId) {
    return (
      <div className="mx-auto max-w-4xl space-y-6">
        <ErrorBanner
          error="The requested project analysis history link is invalid."
          title="Invalid workspace"
        />
        <Link
          to="/new-research"
          className="inline-flex items-center gap-2 rounded-xl border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50"
        >
          Return to New Research
        </Link>
      </div>
    )
  }

  return (
    <div className="mx-auto max-w-5xl space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-4">
          <Link
            to={`/projects/${targetProjectId}/selected-papers`}
            className="inline-flex items-center gap-1.5 text-sm font-medium text-slate-600 hover:text-slate-900"
          >
            <ArrowLeft className="h-4 w-4" aria-hidden="true" />
            Back to Selected Papers
          </Link>
          <Link
            to={`/projects/${targetProjectId}/discover`}
            className="text-xs font-medium text-indigo-600 hover:text-indigo-700"
          >
            Discover Papers
          </Link>
        </div>

        <button
          type="button"
          onClick={() => loadHistory()}
          disabled={loading}
          className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-60"
        >
          <RefreshCw
            className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`}
            aria-hidden="true"
          />
          Refresh
        </button>
      </div>

      <header>
        <h1 className="text-2xl font-bold tracking-tight text-slate-900">
          Research Analysis History
        </h1>
        <p className="mt-1 text-sm text-slate-600">
          {project ? (
            <>
              Saved direct synthesis runs for{' '}
              <span className="font-semibold text-slate-800">{project.name}</span>.
            </>
          ) : (
            'Reopen previous synthesis reports or remove old analysis records without affecting your saved papers.'
          )}
        </p>
      </header>

      {deleteSuccess ? (
        <SuccessBanner message={deleteSuccess} onDismiss={() => setDeleteSuccess('')} />
      ) : null}

      {deleteError ? (
        <ErrorBanner error={deleteError} title="Could not delete analysis record" />
      ) : null}

      {error ? (
        <ErrorBanner
          error={error}
          title="Could not load research analysis history"
          onRetry={() => loadHistory()}
        />
      ) : null}

      {loading && items.length === 0 ? (
        <LoadingState label="Loading saved research analyses..." rows={3} />
      ) : items.length === 0 ? (
        <EmptyState
          title="No research analyses yet"
          description="Select papers in this workspace and click Start Research Analysis to generate your first structured literature synthesis."
          icon={History}
          action={
            <Link
              to={`/projects/${targetProjectId}/selected-papers`}
              className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-700"
            >
              Go to Selected Papers
            </Link>
          }
        />
      ) : (
        <div className="space-y-3">
          {items.map((item) => (
            <article
              key={item.id}
              className="flex flex-col gap-4 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm sm:flex-row sm:items-center sm:justify-between"
            >
              <div className="min-w-0 flex-1 space-y-2">
                <div className="flex flex-wrap items-center gap-2">
                  <AnalysisStatusPill status={item.status} />
                  <span className="inline-flex items-center gap-1 rounded-full bg-slate-100 px-2.5 py-0.5 text-xs text-slate-700">
                    <FileText className="h-3 w-3" aria-hidden="true" />
                    {item.analyzed_paper_count || item.selected_paper_count}{' '}
                    {(item.analyzed_paper_count || item.selected_paper_count) === 1
                      ? 'paper'
                      : 'papers'}
                  </span>
                  {item.include_abstract_fallback ? (
                    <span className="rounded-full bg-amber-50 px-2.5 py-0.5 text-[11px] font-medium text-amber-800">
                      Abstract fallback enabled
                    </span>
                  ) : null}
                </div>

                <h2 className="text-base font-semibold text-slate-900">
                  {item.research_goal}
                </h2>

                <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-slate-500">
                  <span className="inline-flex items-center gap-1.5">
                    <Clock className="h-3.5 w-3.5 text-slate-400" aria-hidden="true" />
                    {formatDateTime(item.created_at)}
                  </span>
                  <span>
                    Model: {item.model}
                    {item.is_mock ? ' (Mock)' : ''}
                  </span>
                </div>

                {item.error_message ? (
                  <p className="text-xs text-rose-700">{item.error_message}</p>
                ) : null}
              </div>

              <div className="flex shrink-0 items-center gap-2">
                <Link
                  to={`/projects/${targetProjectId}/research-analysis/${item.id}`}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
                >
                  Open Results
                  <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
                </Link>
                <button
                  type="button"
                  onClick={() => {
                    setDeleteError(null)
                    setDeleteTarget(item)
                  }}
                  aria-label={`Delete analysis ${item.id}`}
                  className="inline-flex items-center gap-1 rounded-xl border border-rose-200 bg-white px-3 py-2 text-xs font-medium text-rose-700 hover:bg-rose-50"
                >
                  <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                  Delete
                </button>
              </div>
            </article>
          ))}

          {items.length < total ? (
            <div className="flex justify-center pt-2">
              <button
                type="button"
                disabled={loadingMore}
                onClick={handleLoadMore}
                className="rounded-xl border border-slate-300 bg-white px-4 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-60"
              >
                {loadingMore ? 'Loading...' : `Load more (${items.length} of ${total})`}
              </button>
            </div>
          ) : null}
        </div>
      )}

      <ConfirmDialog
        open={Boolean(deleteTarget)}
        title="Delete saved research analysis record?"
        message="This deletes only the saved research analysis record from history. Your selected papers, downloaded PDFs, and project workspace will remain intact."
        confirmLabel="Delete Analysis Record"
        loading={deleting}
        danger
        onConfirm={handleConfirmDelete}
        onCancel={() => {
          if (!deleting) setDeleteTarget(null)
        }}
      />
    </div>
  )
}
