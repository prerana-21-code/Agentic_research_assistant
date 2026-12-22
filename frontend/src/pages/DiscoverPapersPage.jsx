import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Link, useLocation, useNavigate, useParams } from 'react-router-dom'
import { AlertTriangle, ArrowRight, CheckCircle2, History, Info, Search } from 'lucide-react'
import {
  collectProjectPapers,
  listProjectPapers,
  updateProjectPaperSelection,
} from '../api/papersApi'
import { createProject, getProject } from '../api/projectsApi'
import { EmptyState, ErrorBanner, LoadingState } from '../components/common/StateViews'
import { PaperDetailModal } from '../components/papers/PaperDetailModal'
import { PaperResultCard } from '../components/papers/PaperResultCard'
import { PaperSearchForm } from '../components/papers/PaperSearchForm'
import { useProjectContext } from '../hooks/useProjectContext'

function formatSourceDisplayName(source) {
  if (source === 'openalex') return 'OpenAlex'
  if (source === 'semantic_scholar') return 'Semantic Scholar'
  return source
}

function buildCollectionViewState(response, fallbackQuery) {
  const nextMetaMap = new Map()
  const currentRows = []
  const collectedItems = Array.isArray(response?.collected_papers)
    ? response.collected_papers
    : []

  for (const item of collectedItems) {
    const projectPaper = item?.project_paper
    if (!projectPaper) continue
    currentRows.push(projectPaper)

    const paperId = projectPaper.paper_id
    if (paperId != null) {
      nextMetaMap.set(paperId, {
        newlyCreated: Boolean(item.newly_created_paper),
        newlyLinked: Boolean(item.newly_linked_to_project),
        potentialTitleDuplicatesCount: Array.isArray(item.potential_title_duplicate_indices)
          ? item.potential_title_duplicate_indices.length
          : 0,
      })
    }
  }

  const relevantStatuses = Array.isArray(response?.source_statuses)
    ? response.source_statuses.filter((status) => status.source === 'openalex')
    : []

  const failedSources = relevantStatuses
    .filter((status) => !status.ok || status.error)
    .map((status) => ({
      label: formatSourceDisplayName(status.source),
      message: status.error || 'OpenAlex request did not complete cleanly.',
    }))

  const resolvedQuery = response?.query || fallbackQuery

  return {
    currentRows,
    nextMetaMap,
    resolvedQuery,
    summary: {
      query: resolvedQuery,
      totalFetched: response?.total_fetched ?? currentRows.length,
      uniquePapersCount: response?.unique_papers_count ?? currentRows.length,
      newlyLinkedToProject: response?.newly_linked_to_project ?? 0,
      titleWarningCount: response?.title_warning_count ?? 0,
      partialFailure: Boolean(response?.partial_failure) && failedSources.length > 0,
      failedSources,
    },
  }
}

export function DiscoverPapersPage({ isNewResearch = false }) {
  const { projectId: routeProjectId } = useParams()
  const location = useLocation()
  const navigate = useNavigate()
  const {
    activeProjectId,
    activeProject,
    setActiveProjectId,
    refreshProjects,
    refreshRecentSearches,
  } = useProjectContext()

  const hasRouteParam = typeof routeProjectId === 'string' && routeProjectId.length > 0
  const parsedRouteId = hasRouteParam ? Number(routeProjectId) : null
  const routeIdValid = !hasRouteParam || (Number.isInteger(parsedRouteId) && parsedRouteId > 0)
  const targetProjectId = isNewResearch
    ? null
    : hasRouteParam
      ? routeIdValid
        ? parsedRouteId
        : null
      : activeProjectId

  const [project, setProject] = useState(null)
  const [savedPapers, setSavedPapers] = useState([])
  const [pageLoading, setPageLoading] = useState(false)
  const [pageError, setPageError] = useState(null)

  const [searchResults, setSearchResults] = useState([])
  const [hasSearched, setHasSearched] = useState(false)
  const [activeQuery, setActiveQuery] = useState('')
  const [resultsQuery, setResultsQuery] = useState('')
  const [isCollecting, setIsCollecting] = useState(false)
  const [collectError, setCollectError] = useState(null)
  const [collectSummary, setCollectSummary] = useState(null)
  const [collectionMetaByPaperId, setCollectionMetaByPaperId] = useState(() => new Map())

  const [viewMode, setViewMode] = useState('saved')
  const [updatingPaperIds, setUpdatingPaperIds] = useState(() => new Set())
  const [selectionErrorsByPaperId, setSelectionErrorsByPaperId] = useState({})
  const [detailTarget, setDetailTarget] = useState(null)
  const [reopenedNotice, setReopenedNotice] = useState(null)
  const [formOverride, setFormOverride] = useState(null)
  const [resetNonce, setResetNonce] = useState(0)

  const collectAbortRef = useRef(null)
  const selectionAbortsRef = useRef(new Map())
  const createdWorkspaceIdRef = useRef(null)
  const lastConsumedNavKeyRef = useRef(null)

  useEffect(() => {
    if (!isNewResearch && hasRouteParam && routeIdValid && parsedRouteId !== activeProjectId) {
      setActiveProjectId(parsedRouteId)
    }
  }, [isNewResearch, hasRouteParam, routeIdValid, parsedRouteId, activeProjectId, setActiveProjectId])

  const loadWorkspaceAndPapers = useCallback(async (signal) => {
    if (!targetProjectId) {
      setProject(null)
      setSavedPapers([])
      setPageError(null)
      setPageLoading(false)
      return
    }

    setPageLoading(true)
    setPageError(null)

    try {
      const [projectData, paperRows] = await Promise.all([
        getProject(targetProjectId, { signal }),
        listProjectPapers(targetProjectId, { selectedOnly: false, signal }),
      ])
      if (signal?.aborted) return
      setProject(projectData)
      setSavedPapers(Array.isArray(paperRows) ? paperRows : [])
    } catch (err) {
      if (err?.isAborted || signal?.aborted) return
      setPageError(err)
    } finally {
      if (!signal?.aborted) {
        setPageLoading(false)
      }
    }
  }, [targetProjectId])

  useEffect(() => {
    const controller = new AbortController()
    const selectionAborts = selectionAbortsRef.current

    if (collectAbortRef.current) {
      collectAbortRef.current.abort()
      collectAbortRef.current = null
    }
    for (const ctrl of selectionAborts.values()) {
      ctrl.abort()
    }
    selectionAborts.clear()

    createdWorkspaceIdRef.current = null
    setIsCollecting(false)
    setCollectError(null)
    setUpdatingPaperIds(new Set())
    setSelectionErrorsByPaperId({})
    setDetailTarget(null)

    const navState = location.state || null
    const navKey = location.key || ''
    const hasFreshCollection =
      navState?.initialCollection &&
      navKey &&
      lastConsumedNavKeyRef.current !== navKey

    if (hasFreshCollection) {
      lastConsumedNavKeyRef.current = navKey
      const built = buildCollectionViewState(navState.initialCollection, navState.initialQuery || '')
      setSearchResults(built.currentRows)
      setHasSearched(true)
      setActiveQuery(built.resolvedQuery)
      setResultsQuery(built.resolvedQuery)
      setCollectSummary(built.summary)
      setCollectionMetaByPaperId(built.nextMetaMap)
      setViewMode('search')
      setReopenedNotice(null)
      setFormOverride({
        key: `${navKey}-initial`,
        query: built.resolvedQuery,
      })
    } else {
      setSearchResults([])
      setHasSearched(false)
      setActiveQuery('')
      setResultsQuery('')
      setCollectSummary(null)
      setCollectionMetaByPaperId(new Map())
      setViewMode('saved')
      if (isNewResearch) {
        setReopenedNotice(null)
        setFormOverride(null)
        setResetNonce((n) => n + 1)
      }
    }

    loadWorkspaceAndPapers(controller.signal)

    return () => {
      controller.abort()
      if (collectAbortRef.current) {
        collectAbortRef.current.abort()
      }
      for (const ctrl of selectionAborts.values()) {
        ctrl.abort()
      }
      selectionAborts.clear()
    }
  }, [isNewResearch, location.key, location.state, loadWorkspaceAndPapers])

  // Apply reopened recent search filters whenever a user clicks a Recent Searches entry,
  // even if the clicked search belongs to the same underlying workspace.
  useEffect(() => {
    const historyEntry = location.state?.reopenedHistory
    if (!historyEntry || isNewResearch) return

    const filters = historyEntry.filters || {}
    setFormOverride({
      key: `${location.key}-${historyEntry.id}`,
      query: historyEntry.query || '',
      yearFrom: filters.year_from !== undefined ? filters.year_from : undefined,
      yearTo: filters.year_to !== undefined ? filters.year_to : undefined,
      maxPapers:
        filters.max_papers_per_source !== undefined
          ? filters.max_papers_per_source
          : undefined,
    })
    setReopenedNotice({
      query: historyEntry.query,
      resultsCount: historyEntry.results_count,
    })
    setViewMode('saved')
  }, [isNewResearch, location.key, location.state])

  const handleSearchSubmit = async (payload) => {
    if (collectAbortRef.current) {
      collectAbortRef.current.abort()
    }
    const controller = new AbortController()
    collectAbortRef.current = controller

    const requestPayload = {
      ...payload,
      sources: ['openalex'],
    }

    // Clear previous search results immediately when starting a new search
    // so stale results from earlier topics are never shown under a new or failed query.
    setHasSearched(true)
    setIsCollecting(true)
    setActiveQuery(requestPayload.query)
    setResultsQuery('')
    setSearchResults([])
    setCollectSummary(null)
    setCollectError(null)
    setReopenedNotice(null)
    setCollectionMetaByPaperId(new Map())
    setViewMode('search')

    try {
      let workspaceId = targetProjectId
      let createdFreshWorkspace = false

      if (!workspaceId) {
        if (createdWorkspaceIdRef.current) {
          workspaceId = createdWorkspaceIdRef.current
        } else {
          const topicTitle = requestPayload.query.slice(0, 200)
          const createdProject = await createProject(
            {
              name: topicTitle,
              research_topic: requestPayload.query.slice(0, 500),
              year_from: requestPayload.year_from,
              year_to: requestPayload.year_to,
              preferred_sources: ['openalex'],
              max_papers: requestPayload.max_papers_per_source,
            },
            { signal: controller.signal },
          )
          if (controller.signal.aborted) return
          workspaceId = createdProject.id
          createdWorkspaceIdRef.current = workspaceId
          createdFreshWorkspace = true
          setActiveProjectId(workspaceId)
          refreshProjects()
        }
      }

      const response = await collectProjectPapers(workspaceId, requestPayload, {
        signal: controller.signal,
      })
      if (controller.signal.aborted) return

      refreshRecentSearches()

      if (createdFreshWorkspace || !targetProjectId) {
        navigate(`/projects/${workspaceId}/discover`, {
          replace: true,
          state: {
            initialCollection: response,
            initialQuery: requestPayload.query,
          },
        })
        return
      }

      const built = buildCollectionViewState(response, requestPayload.query)
      setSearchResults(built.currentRows)
      setResultsQuery(built.resolvedQuery)
      setCollectionMetaByPaperId(built.nextMetaMap)
      setCollectSummary(built.summary)

      // Synchronize workspace saved library and selected counts separately
      // without mixing older saved papers into Search Results.
      const refreshedSavedPapers = await listProjectPapers(workspaceId, {
        selectedOnly: false,
        signal: controller.signal,
      })
      if (!controller.signal.aborted && Array.isArray(refreshedSavedPapers)) {
        setSavedPapers(refreshedSavedPapers)
      }
    } catch (err) {
      if (err?.isAborted || controller.signal.aborted) return
      setSearchResults([])
      setResultsQuery('')
      setCollectError(err)
    } finally {
      if (collectAbortRef.current === controller) {
        collectAbortRef.current = null
      }
      if (!controller.signal.aborted) {
        setIsCollecting(false)
      }
    }
  }

  const handleToggleSelection = async (paperId, nextSelected) => {
    const effectiveWorkspaceId = targetProjectId || createdWorkspaceIdRef.current
    if (!effectiveWorkspaceId || paperId == null) return

    const existingController = selectionAbortsRef.current.get(paperId)
    if (existingController) {
      existingController.abort()
    }

    const controller = new AbortController()
    selectionAbortsRef.current.set(paperId, controller)

    setUpdatingPaperIds((prev) => {
      const next = new Set(prev)
      next.add(paperId)
      return next
    })
    setSelectionErrorsByPaperId((prev) => {
      const next = { ...prev }
      delete next[paperId]
      return next
    })

    try {
      const updated = await updateProjectPaperSelection(
        effectiveWorkspaceId,
        paperId,
        { is_selected: nextSelected },
        { signal: controller.signal },
      )
      if (controller.signal.aborted) return

      setSearchResults((prev) =>
        prev.map((item) => (item.paper_id === paperId ? updated : item)),
      )
      setSavedPapers((prev) =>
        prev.map((item) => (item.paper_id === paperId ? updated : item)),
      )
      setDetailTarget((prev) =>
        prev && prev.item?.paper_id === paperId
          ? { ...prev, item: updated }
          : prev,
      )
    } catch (err) {
      if (err?.isAborted || controller.signal.aborted) return
      setSelectionErrorsByPaperId((prev) => ({
        ...prev,
        [paperId]: err?.message || 'Could not update paper selection. Please try again.',
      }))
    } finally {
      if (selectionAbortsRef.current.get(paperId) === controller) {
        selectionAbortsRef.current.delete(paperId)
      }
      if (!controller.signal.aborted) {
        setUpdatingPaperIds((prev) => {
          const next = new Set(prev)
          next.delete(paperId)
          return next
        })
      }
    }
  }

  const totalSavedCount = savedPapers.length
  const selectedPapers = useMemo(
    () => savedPapers.filter((item) => Boolean(item.is_selected)),
    [savedPapers],
  )
  const selectedCount = selectedPapers.length

  const visiblePapers = useMemo(() => {
    if (viewMode === 'search') {
      return searchResults
    }
    if (viewMode === 'selected') {
      return selectedPapers
    }
    return savedPapers
  }, [viewMode, searchResults, selectedPapers, savedPapers])

  const effectiveProject = isNewResearch ? null : project || activeProject

  if (!isNewResearch && !routeIdValid) {
    return (
      <div className="mx-auto max-w-4xl space-y-6">
        <ErrorBanner
          error="The requested research workspace link is invalid."
          title="Invalid workspace"
        />
        <Link
          to="/new-research"
          className="inline-flex items-center gap-2 rounded-xl border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50"
        >
          Start New Research
        </Link>
      </div>
    )
  }

  return (
    <div className="mx-auto max-w-5xl space-y-6">
      <header className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            {isNewResearch ? 'Start New Research' : 'Discover Research Papers'}
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Find academic literature for your research topic.
          </p>
        </div>

        {effectiveProject ? (
          <div className="flex flex-wrap items-center gap-2.5">
            <span className="inline-flex items-center rounded-full border border-slate-200 bg-white px-3 py-1 text-xs font-medium text-slate-700">
              Topic:{' '}
              <strong className="ml-1 font-semibold text-slate-900">
                {effectiveProject.name}
              </strong>
            </span>
            {targetProjectId ? (
              <>
                <Link
                  to={`/projects/${targetProjectId}/analyses`}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
                >
                  <History className="h-3.5 w-3.5 text-slate-500" aria-hidden="true" />
                  Analysis History
                </Link>
                <Link
                  to={`/projects/${targetProjectId}/selected-papers`}
                  className={`inline-flex items-center gap-1.5 rounded-xl px-3.5 py-1.5 text-xs font-semibold transition-colors ${
                    selectedCount > 0
                      ? 'bg-indigo-600 text-white shadow-sm hover:bg-indigo-700'
                      : 'border border-slate-300 bg-white text-slate-700 hover:bg-slate-50'
                  }`}
                >
                  Review Selected Papers ({selectedCount})
                  <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
                </Link>
              </>
            ) : null}
          </div>
        ) : null}
      </header>

      {pageLoading && !project ? (
        <LoadingState label="Loading saved papers..." rows={3} />
      ) : null}

      {pageError ? (
        <ErrorBanner
          error={pageError}
          title="Could not load research workspace"
          onRetry={() => loadWorkspaceAndPapers()}
        />
      ) : null}

      {!pageError ? (
        <>
          <PaperSearchForm
            project={effectiveProject}
            initialOverride={formOverride}
            resetNonce={resetNonce}
            isCollecting={isCollecting}
            serverError={collectError}
            onSubmit={handleSearchSubmit}
          />

          {reopenedNotice && !isCollecting ? (
            <div
              className="flex items-start gap-3 rounded-xl border border-indigo-200 bg-indigo-50/70 px-4 py-3 text-sm text-indigo-950"
              role="note"
            >
              <Info className="mt-0.5 h-4 w-4 shrink-0 text-indigo-600" aria-hidden="true" />
              <div className="space-y-0.5">
                <p className="font-semibold">
                  Reopened workspace for &ldquo;{reopenedNotice.query}&rdquo;
                </p>
                <p className="text-xs leading-relaxed text-indigo-900">
                  Search history stores your query and filters ({reopenedNotice.resultsCount}{' '}
                  {reopenedNotice.resultsCount === 1 ? 'paper' : 'papers'} recorded), not an
                  isolated snapshot of that single run. Saved workspace papers are shown below, and
                  your query and filters are loaded above to re-run on OpenAlex.
                </p>
              </div>
            </div>
          ) : null}

          {collectSummary && !isCollecting ? (
            <div className="space-y-3">
              {collectSummary.totalFetched === 0 && !collectSummary.partialFailure ? (
                <div
                  className="flex items-start gap-3 rounded-xl border border-slate-200 bg-white px-4 py-3 text-sm text-slate-700"
                  role="status"
                >
                  <Info className="mt-0.5 h-4 w-4 shrink-0 text-slate-500" aria-hidden="true" />
                  <div>
                    <p className="font-semibold text-slate-900">
                      No papers matched &ldquo;{collectSummary.query}&rdquo;
                    </p>
                    <p className="mt-0.5 text-slate-600">
                      Try broadening your research topic keywords or expanding the publication year range.
                    </p>
                  </div>
                </div>
              ) : (
                <div
                  className="flex items-start gap-3 rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-3 text-sm text-emerald-900"
                  role="status"
                >
                  <CheckCircle2
                    className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600"
                    aria-hidden="true"
                  />
                  <div className="space-y-0.5">
                    <p className="font-semibold">
                      Showing {searchResults.length}{' '}
                      {searchResults.length === 1 ? 'paper' : 'papers'} for &ldquo;
                      {collectSummary.query}&rdquo;
                    </p>
                    <p className="text-xs text-emerald-800">
                      {collectSummary.newlyLinkedToProject}{' '}
                      {collectSummary.newlyLinkedToProject === 1 ? 'paper was' : 'papers were'}{' '}
                      newly saved to this research topic. Existing paper selections were preserved.
                      {collectSummary.titleWarningCount > 0
                        ? ` ${collectSummary.titleWarningCount} ${collectSummary.titleWarningCount === 1 ? 'entry has' : 'entries have'} a similar title to existing records for manual review.`
                        : ''}
                    </p>
                  </div>
                </div>
              )}

              {collectSummary.partialFailure ? (
                <div
                  className="flex items-start gap-3 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-900"
                  role="alert"
                >
                  <AlertTriangle
                    className="mt-0.5 h-4 w-4 shrink-0 text-amber-600"
                    aria-hidden="true"
                  />
                  <div>
                    <p className="font-semibold">Partial OpenAlex results loaded</p>
                    <p className="mt-0.5 text-xs text-amber-800">
                      OpenAlex encountered an issue after fetching part of the results.
                    </p>
                    {collectSummary.failedSources.length > 0 ? (
                      <ul className="mt-1.5 list-disc space-y-0.5 pl-4 text-xs text-amber-800">
                        {collectSummary.failedSources.map((failure) => (
                          <li key={failure.label}>
                            <span className="font-medium">{failure.label}:</span>{' '}
                            {failure.message}
                          </li>
                        ))}
                      </ul>
                    ) : null}
                  </div>
                </div>
              ) : null}
            </div>
          ) : null}

          {isNewResearch && !hasSearched ? null : (
            <section aria-labelledby="collected-papers-heading" className="space-y-4">
              <div className="flex flex-col gap-3 rounded-2xl border border-slate-200 bg-white px-5 py-3.5 sm:flex-row sm:items-center sm:justify-between">
                <div>
                  <h2
                    id="collected-papers-heading"
                    className="text-sm font-semibold text-slate-900"
                  >
                    {viewMode === 'search'
                      ? resultsQuery
                        ? `Search Results for “${resultsQuery}”`
                        : activeQuery && isCollecting
                          ? `Searching OpenAlex for “${activeQuery}”`
                          : 'Current Search Results'
                      : viewMode === 'selected'
                        ? 'Selected for Analysis'
                        : 'Saved Workspace Papers'}
                  </h2>
                  <p className="text-xs text-slate-500">
                    {totalSavedCount} saved &middot;{' '}
                    <span className="font-semibold text-indigo-700">
                      {selectedCount} selected for analysis
                    </span>
                  </p>
                </div>

                <div
                  className="flex flex-wrap items-center gap-1.5"
                  role="group"
                  aria-label="Paper list view"
                >
                  {hasSearched ? (
                    <button
                      type="button"
                      onClick={() => setViewMode('search')}
                      className={`rounded-lg px-3 py-1.5 text-xs font-medium transition-colors ${
                        viewMode === 'search'
                          ? 'bg-indigo-600 text-white'
                          : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
                      }`}
                    >
                      Search Results ({searchResults.length})
                    </button>
                  ) : null}
                  <button
                    type="button"
                    onClick={() => setViewMode('saved')}
                    className={`rounded-lg px-3 py-1.5 text-xs font-medium transition-colors ${
                      viewMode === 'saved'
                        ? 'bg-indigo-600 text-white'
                        : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
                    }`}
                  >
                    Saved Papers ({totalSavedCount})
                  </button>
                  <button
                    type="button"
                    onClick={() => setViewMode('selected')}
                    className={`rounded-lg px-3 py-1.5 text-xs font-medium transition-colors ${
                      viewMode === 'selected'
                        ? 'bg-indigo-600 text-white'
                        : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
                    }`}
                  >
                    Selected ({selectedCount})
                  </button>
                </div>
              </div>

              {viewMode === 'search' && isCollecting ? (
                <LoadingState
                  label={`Collecting papers from OpenAlex for "${activeQuery}"...`}
                  rows={3}
                />
              ) : pageLoading ? (
                <LoadingState label="Refreshing saved papers..." rows={3} />
              ) : viewMode === 'search' && collectError ? (
                <EmptyState
                  title={`Search failed for "${activeQuery}"`}
                  description="Review the error above and try again. Saved workspace papers remain available under Saved Papers without being mixed into this failed search."
                  icon={Search}
                />
              ) : viewMode === 'search' && visiblePapers.length === 0 ? (
                <EmptyState
                  title={
                    resultsQuery
                      ? `No papers matched "${resultsQuery}"`
                      : 'No search results to display'
                  }
                  description="Try broader keywords or adjust your publication-year filters, then run a new search above."
                  icon={Search}
                />
              ) : viewMode === 'saved' && totalSavedCount === 0 ? (
                <EmptyState
                  title="No papers saved for this topic yet"
                  description="Enter a research topic above and search OpenAlex to discover and save papers here."
                  icon={Search}
                />
              ) : viewMode === 'selected' && visiblePapers.length === 0 ? (
                <EmptyState
                  title="No papers selected yet"
                  description="Choose Select Paper on any result card to include it in analysis."
                  icon={Search}
                  action={
                    <button
                      type="button"
                      onClick={() => setViewMode(hasSearched ? 'search' : 'saved')}
                      className="rounded-lg border border-slate-300 bg-white px-3.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
                    >
                      {hasSearched ? 'Back to Search Results' : 'View Saved Papers'}
                    </button>
                  }
                />
              ) : (
                <div className="space-y-3">
                  {visiblePapers.map((projectPaper) => (
                    <PaperResultCard
                      key={`${viewMode}-${projectPaper.paper_id}`}
                      projectPaper={projectPaper}
                      collectionMeta={
                        viewMode === 'search'
                          ? collectionMetaByPaperId.get(projectPaper.paper_id) || null
                          : null
                      }
                      isUpdating={updatingPaperIds.has(projectPaper.paper_id)}
                      selectionError={selectionErrorsByPaperId[projectPaper.paper_id] || ''}
                      onToggleSelect={handleToggleSelection}
                      onViewDetails={(item, meta) => setDetailTarget({ item, meta })}
                    />
                  ))}
                </div>
              )}
            </section>
          )}
        </>
      ) : null}

      <PaperDetailModal
        open={Boolean(detailTarget)}
        projectPaper={detailTarget?.item || null}
        collectionMeta={detailTarget?.meta || null}
        isUpdating={
          detailTarget?.item ? updatingPaperIds.has(detailTarget.item.paper_id) : false
        }
        onToggleSelect={handleToggleSelection}
        onClose={() => setDetailTarget(null)}
      />
    </div>
  )
}
