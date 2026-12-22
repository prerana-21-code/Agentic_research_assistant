import { Link, useNavigate } from 'react-router-dom'
import { ArrowRight, Calendar, Clock, History, Info, PlusCircle, RefreshCw, Search } from 'lucide-react'
import { EmptyState, ErrorBanner, LoadingState } from '../components/common/StateViews'
import { useProjectContext } from '../hooks/useProjectContext'
import { formatDateTime, formatSourceLabel, formatYearRange } from '../utils/formatters'

function formatHistorySources(rawSource) {
  if (!rawSource || typeof rawSource !== 'string') return 'OpenAlex'
  if (rawSource === 'all') return 'All Sources'
  return rawSource
    .split(',')
    .map((part) => formatSourceLabel(part.trim()))
    .filter(Boolean)
    .join(', ')
}

export function RecentSearchesPage() {
  const navigate = useNavigate()
  const {
    recentSearches,
    recentSearchesLoading,
    recentSearchesError,
    refreshRecentSearches,
  } = useProjectContext()

  const handleOpenSearch = (entry) => {
    navigate(`/projects/${entry.project_id}/discover`, {
      state: { reopenedHistory: entry },
    })
  }

  return (
    <div className="mx-auto max-w-5xl space-y-6">
      <header className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Recent Searches
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Revisit previous academic paper searches and reopen their research workspace.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={refreshRecentSearches}
            disabled={recentSearchesLoading}
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 bg-white px-3.5 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-60"
          >
            <RefreshCw
              className={`h-4 w-4 ${recentSearchesLoading ? 'animate-spin' : ''}`}
              aria-hidden="true"
            />
            Refresh
          </button>
          <Link
            to="/new-research"
            className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-4 py-2 text-sm font-medium text-white shadow-sm hover:bg-indigo-700"
          >
            <PlusCircle className="h-4 w-4" aria-hidden="true" />
            New Research
          </Link>
        </div>
      </header>

      <div
        className="flex items-start gap-3 rounded-xl border border-slate-200 bg-white px-4 py-3 text-xs text-slate-600"
        role="note"
      >
        <Info className="mt-0.5 h-4 w-4 shrink-0 text-slate-400" aria-hidden="true" />
        <p className="leading-relaxed">
          Search history records the query, publication filters, and result counts for each paper
          search. Clicking any entry opens its workspace with saved papers and restores that query
          so you can review selections or run a fresh OpenAlex search.
        </p>
      </div>

      {recentSearchesError ? (
        <ErrorBanner
          error={recentSearchesError}
          title="Could not load recent searches"
          onRetry={refreshRecentSearches}
        />
      ) : null}

      {recentSearchesLoading && recentSearches.length === 0 ? (
        <LoadingState label="Loading recent paper searches..." rows={4} />
      ) : recentSearches.length === 0 ? (
        <EmptyState
          title="No paper searches yet"
          description="Start a new research search to explore OpenAlex literature and build your search history."
          icon={History}
          action={
            <Link
              to="/new-research"
              className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-700"
            >
              <PlusCircle className="h-4 w-4" aria-hidden="true" />
              Start New Research
            </Link>
          }
        />
      ) : (
        <div className="space-y-3">
          {recentSearches.map((entry) => {
            const filters = entry.filters || {}
            const hasYearFilter = filters.year_from != null || filters.year_to != null
            return (
              <article
                key={`${entry.project_id}-${entry.id}`}
                className="flex flex-col gap-3 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm transition-all hover:border-indigo-300 hover:shadow sm:flex-row sm:items-center sm:justify-between"
              >
                <div className="min-w-0 flex-1 space-y-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="inline-flex items-center gap-1 rounded-full bg-indigo-50 px-2.5 py-0.5 text-xs font-medium text-indigo-700">
                      <Search className="h-3 w-3" aria-hidden="true" />
                      {entry.results_count}{' '}
                      {entry.results_count === 1 ? 'paper found' : 'papers found'}
                    </span>
                    <span className="inline-flex items-center rounded-full bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-slate-700">
                      {formatHistorySources(entry.source)}
                    </span>
                    {hasYearFilter ? (
                      <span className="inline-flex items-center gap-1 rounded-full bg-slate-100 px-2.5 py-0.5 text-xs text-slate-600">
                        <Calendar className="h-3 w-3" aria-hidden="true" />
                        {formatYearRange(filters.year_from, filters.year_to)}
                      </span>
                    ) : null}
                  </div>

                  <h2 className="text-base font-semibold text-slate-900">
                    {entry.query}
                  </h2>

                  <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-slate-500">
                    <span className="inline-flex items-center gap-1.5">
                      <Clock className="h-3.5 w-3.5 text-slate-400" aria-hidden="true" />
                      {formatDateTime(entry.searched_at)}
                    </span>
                    {entry.project_name ? (
                      <span className="truncate">Workspace: {entry.project_name}</span>
                    ) : null}
                  </div>
                </div>

                <div className="flex shrink-0 flex-wrap items-center gap-2">
                  <Link
                    to={`/projects/${entry.project_id}/analyses`}
                    className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
                  >
                    <History className="h-3.5 w-3.5 text-slate-500" aria-hidden="true" />
                    Analyses
                  </Link>
                  <button
                    type="button"
                    onClick={() => handleOpenSearch(entry)}
                    className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-50 px-3 py-1.5 text-xs font-semibold text-indigo-700 hover:bg-indigo-100"
                  >
                    Open workspace
                    <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
                  </button>
                </div>
              </article>
            )
          })}
        </div>
      )}
    </div>
  )
}
