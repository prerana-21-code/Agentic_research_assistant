import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { ArrowLeft, History, Search } from 'lucide-react'
import {
  executeProjectWorkflow,
  getProjectIndexStatus,
  getProjectPaperDocument,
  indexProjectPapers,
  ingestProjectPapers,
} from '../api/analysisApi'
import { startResearchAnalysis } from '../api/researchAnalysisApi'
import { listProjectPapers, updateProjectPaperSelection } from '../api/papersApi'
import { getProject } from '../api/projectsApi'
import { AnalysisLaunchButtons } from '../components/analysis/AnalysisLaunchButtons'
import { AnalysisProgressPanel } from '../components/analysis/AnalysisProgressPanel'
import { SelectedPaperCard } from '../components/analysis/SelectedPaperCard'
import { EmptyState, ErrorBanner, LoadingState } from '../components/common/StateViews'
import { PaperDetailModal } from '../components/papers/PaperDetailModal'
import { useProjectContext } from '../hooks/useProjectContext'
import { evaluateAnalysisReadiness } from '../utils/readiness'
import {
  ANALYSIS_MODE_DIRECT,
  ANALYSIS_MODE_MULTI_AGENT,
  createRunLock,
  resolveWorkflowNavigation,
} from '../utils/workflowNavigation'

const WORKFLOW_MAX_PAPERS = 8
const GOAL_MIN_CHARS = 3
const GOAL_MAX_CHARS = 2000

export function SelectedPapersPage() {
  const { projectId: routeProjectId } = useParams()
  const navigate = useNavigate()
  const { activeProjectId, setActiveProjectId } = useProjectContext()

  const numericId = Number(routeProjectId)
  const validProjectId = Number.isInteger(numericId) && numericId > 0
  const targetProjectId = validProjectId ? numericId : null

  const [project, setProject] = useState(null)
  const [selectedPapers, setSelectedPapers] = useState([])
  const [documentsByPaperId, setDocumentsByPaperId] = useState({})
  const [indexItemsByPaperId, setIndexItemsByPaperId] = useState({})

  const [loading, setLoading] = useState(true)
  const [pageError, setPageError] = useState(null)

  const [removingPaperIds, setRemovingPaperIds] = useState(() => new Set())
  const [removeErrorsByPaperId, setRemoveErrorsByPaperId] = useState({})
  const [detailTarget, setDetailTarget] = useState(null)

  const [researchGoal, setResearchGoal] = useState('')
  const [goalError, setGoalError] = useState('')
  const [includeAbstractFallback, setIncludeAbstractFallback] = useState(false)

  const [isRunning, setIsRunning] = useState(false)
  const [runMode, setRunMode] = useState(ANALYSIS_MODE_DIRECT)
  const [activeStage, setActiveStage] = useState(null)
  const [completedStages, setCompletedStages] = useState({
    ingest: false,
    index: false,
    workflow: false,
  })
  const [failedStage, setFailedStage] = useState(null)
  const [stageError, setStageError] = useState(null)
  const [readinessSummary, setReadinessSummary] = useState(null)

  const runAbortRef = useRef(null)
  const runLockRef = useRef(createRunLock())
  const removeAbortsRef = useRef(new Map())

  useEffect(() => {
    if (targetProjectId && targetProjectId !== activeProjectId) {
      setActiveProjectId(targetProjectId)
    }
  }, [targetProjectId, activeProjectId, setActiveProjectId])

  const loadSelectedAndStatuses = useCallback(async (signal) => {
    if (!targetProjectId) {
      setLoading(false)
      return
    }

    setLoading(true)
    setPageError(null)

    try {
      const [projectData, paperRows, indexStatusData] = await Promise.all([
        getProject(targetProjectId, { signal }),
        listProjectPapers(targetProjectId, { selectedOnly: true, signal }),
        getProjectIndexStatus(targetProjectId, { signal }),
      ])
      if (signal?.aborted) return

      const safePapers = Array.isArray(paperRows) ? paperRows : []
      const nextIndexMap = {}
      if (Array.isArray(indexStatusData?.papers)) {
        for (const item of indexStatusData.papers) {
          nextIndexMap[item.paper_id] = item
        }
      }

      setProject(projectData)
      setSelectedPapers(safePapers)
      setIndexItemsByPaperId(nextIndexMap)

      // Fetch document statuses only for selected papers whose indexing snapshot shows prior processing,
      // avoiding spurious 404 noise for papers never ingested yet.
      const papersWithExistingDocs = safePapers.filter((pp) => {
        const idxItem = nextIndexMap[pp.paper_id]
        return Boolean(idxItem && idxItem.chunking_status != null)
      })

      if (papersWithExistingDocs.length > 0) {
        const docResults = await Promise.allSettled(
          papersWithExistingDocs.map((pp) =>
            getProjectPaperDocument(targetProjectId, pp.paper_id, { signal }),
          ),
        )
        if (signal?.aborted) return
        const nextDocsMap = {}
        docResults.forEach((res, idx) => {
          if (res.status === 'fulfilled' && res.value) {
            nextDocsMap[papersWithExistingDocs[idx].paper_id] = res.value
          }
        })
        setDocumentsByPaperId(nextDocsMap)
      } else {
        setDocumentsByPaperId({})
      }
    } catch (err) {
      if (err?.isAborted || signal?.aborted) return
      setPageError(err)
    } finally {
      if (!signal?.aborted) {
        setLoading(false)
      }
    }
  }, [targetProjectId])

  useEffect(() => {
    const controller = new AbortController()
    const removeAborts = removeAbortsRef.current

    if (runAbortRef.current) {
      runAbortRef.current.abort()
      runAbortRef.current = null
    }
    for (const ctrl of removeAborts.values()) {
      ctrl.abort()
    }
    removeAborts.clear()

    runLockRef.current.release()
    setIsRunning(false)
    setRunMode(ANALYSIS_MODE_DIRECT)
    setActiveStage(null)
    setCompletedStages({ ingest: false, index: false, workflow: false })
    setFailedStage(null)
    setStageError(null)
    setReadinessSummary(null)
    setDetailTarget(null)

    loadSelectedAndStatuses(controller.signal)

    return () => {
      controller.abort()
      if (runAbortRef.current) {
        runAbortRef.current.abort()
      }
      for (const ctrl of removeAborts.values()) {
        ctrl.abort()
      }
      removeAborts.clear()
    }
  }, [loadSelectedAndStatuses])

  const handleRemovePaper = async (paperId) => {
    if (!targetProjectId || paperId == null || isRunning) return

    const existingCtrl = removeAbortsRef.current.get(paperId)
    if (existingCtrl) {
      existingCtrl.abort()
    }
    const controller = new AbortController()
    removeAbortsRef.current.set(paperId, controller)

    setRemovingPaperIds((prev) => {
      const next = new Set(prev)
      next.add(paperId)
      return next
    })
    setRemoveErrorsByPaperId((prev) => {
      const next = { ...prev }
      delete next[paperId]
      return next
    })

    try {
      await updateProjectPaperSelection(
        targetProjectId,
        paperId,
        { is_selected: false },
        { signal: controller.signal },
      )
      if (controller.signal.aborted) return

      setSelectedPapers((prev) => prev.filter((item) => item.paper_id !== paperId))
      setDetailTarget((prev) => (prev && prev.paper_id === paperId ? null : prev))
      setReadinessSummary(null)
    } catch (err) {
      if (err?.isAborted || controller.signal.aborted) return
      setRemoveErrorsByPaperId((prev) => ({
        ...prev,
        [paperId]: err?.message || 'Could not remove paper from selection.',
      }))
    } finally {
      if (removeAbortsRef.current.get(paperId) === controller) {
        removeAbortsRef.current.delete(paperId)
      }
      if (!controller.signal.aborted) {
        setRemovingPaperIds((prev) => {
          const next = new Set(prev)
          next.delete(paperId)
          return next
        })
      }
    }
  }

  const validateBeforeRun = () => {
    const trimmedGoal = researchGoal.trim()
    if (trimmedGoal.length < GOAL_MIN_CHARS) {
      setGoalError('Please enter at least 3 characters describing what you want to investigate.')
      return null
    }
    if (trimmedGoal.length > GOAL_MAX_CHARS) {
      setGoalError('Research goal must be 2000 characters or fewer.')
      return null
    }
    setGoalError('')
    return trimmedGoal
  }

  const runAnalysisPipeline = async ({
    reusePrepared = false,
    mode = ANALYSIS_MODE_DIRECT,
  } = {}) => {
    if (!targetProjectId || isRunning || runLockRef.current.isLocked()) return
    if (selectedPapers.length === 0 || selectedPapers.length > WORKFLOW_MAX_PAPERS) return

    const validatedGoal = validateBeforeRun()
    if (!validatedGoal) return
    if (!runLockRef.current.tryAcquire()) return

    if (runAbortRef.current) {
      runAbortRef.current.abort()
    }
    const controller = new AbortController()
    runAbortRef.current = controller

    setRunMode(mode)
    setIsRunning(true)
    setFailedStage(null)
    setStageError(null)
    setReadinessSummary(null)

    let latestDocsMap = { ...documentsByPaperId }
    let latestIndexMap = { ...indexItemsByPaperId }

    const shouldSkipIngest = reusePrepared && completedStages.ingest
    const shouldSkipIndex = reusePrepared && completedStages.index

    if (!reusePrepared) {
      setCompletedStages({ ingest: false, index: false, workflow: false })
    }

    let attemptStage = shouldSkipIngest ? 'index' : 'ingest'

    try {
      // Stage A — PDF ingestion (selected papers only, idempotent backend behavior)
      if (!shouldSkipIngest) {
        attemptStage = 'ingest'
        setActiveStage('ingest')
        const ingestResult = await ingestProjectPapers(targetProjectId, {
          forceRedownload: false,
          forceReprocess: false,
          signal: controller.signal,
        })
        if (controller.signal.aborted) return

        const updatedDocs = { ...latestDocsMap }
        if (Array.isArray(ingestResult?.results)) {
          for (const item of ingestResult.results) {
            if (item?.document) {
              updatedDocs[item.paper_id] = item.document
            }
          }
        }
        latestDocsMap = updatedDocs
        setDocumentsByPaperId(updatedDocs)
        setCompletedStages((prev) => ({ ...prev, ingest: true }))
      }

      // Stage B — Embeddings and indexing (selected papers with usable chunks)
      if (!shouldSkipIndex) {
        attemptStage = 'index'
        setActiveStage('index')
        await indexProjectPapers(targetProjectId, {
          forceReindex: false,
          signal: controller.signal,
        })
        if (controller.signal.aborted) return

        const refreshedIndexStatus = await getProjectIndexStatus(targetProjectId, {
          signal: controller.signal,
        })
        if (controller.signal.aborted) return

        const nextIndexMap = {}
        if (Array.isArray(refreshedIndexStatus?.papers)) {
          for (const item of refreshedIndexStatus.papers) {
            nextIndexMap[item.paper_id] = item
          }
        }
        latestIndexMap = nextIndexMap
        setIndexItemsByPaperId(nextIndexMap)
        setCompletedStages((prev) => ({ ...prev, index: true }))
      }
    } catch (err) {
      if (err?.isAborted || controller.signal.aborted) {
        runLockRef.current.release()
        return
      }
      setFailedStage(attemptStage)
      setStageError(err)
      setActiveStage(null)
      setIsRunning(false)
      if (runAbortRef.current === controller) {
        runAbortRef.current = null
      }
      runLockRef.current.release()
      return
    }

    // Stage C — Readiness evaluation strictly using real ingestion & indexing results
    const evaluation = evaluateAnalysisReadiness(
      selectedPapers,
      latestDocsMap,
      latestIndexMap,
      includeAbstractFallback,
    )
    setReadinessSummary(evaluation)

    if (!evaluation.canProceed) {
      setActiveStage(null)
      setIsRunning(false)
      if (runAbortRef.current === controller) {
        runAbortRef.current = null
      }
      runLockRef.current.release()
      return
    }

    // Stage D — Execute the selected research workflow mode
    try {
      setActiveStage('workflow')
      const selectedIds = selectedPapers.map((pp) => pp.paper_id)

      if (mode === ANALYSIS_MODE_MULTI_AGENT) {
        const workflowResponse = await executeProjectWorkflow(
          targetProjectId,
          {
            research_goal: validatedGoal,
            paper_ids: selectedIds,
            include_abstract_fallback: includeAbstractFallback,
          },
          { signal: controller.signal },
        )
        if (controller.signal.aborted) return

        const navigation = resolveWorkflowNavigation(workflowResponse, {
          projectId: targetProjectId,
          selectedPapers,
        })

        setCompletedStages({ ingest: true, index: true, workflow: true })
        setActiveStage(null)
        setIsRunning(false)

        navigate(navigation.path, { state: navigation.state })
      } else {
        // Version 1.0 RAG-powered direct research synthesis (unchanged)
        const analysisResponse = await startResearchAnalysis(
          targetProjectId,
          {
            research_goal: validatedGoal,
            paper_ids: selectedIds,
            include_abstract_fallback: includeAbstractFallback,
          },
          { signal: controller.signal },
        )
        if (controller.signal.aborted) return

        setCompletedStages({ ingest: true, index: true, workflow: true })
        setActiveStage(null)
        setIsRunning(false)

        navigate(`/projects/${targetProjectId}/research-analysis/${analysisResponse.analysis_id}`, {
          state: {
            analysisResponse,
            selectedPapersSnapshot: selectedPapers,
          },
        })
      }
    } catch (err) {
      if (err?.isAborted || controller.signal.aborted) return
      setFailedStage('workflow')
      setStageError(err)
      setActiveStage(null)
      setIsRunning(false)
    } finally {
      if (runAbortRef.current === controller) {
        runAbortRef.current = null
      }
      runLockRef.current.release()
    }
  }

  const exceedsPaperLimit = selectedPapers.length > WORKFLOW_MAX_PAPERS
  const trimmedGoalLength = researchGoal.trim().length
  const hasStartedAnyStage = useMemo(
    () =>
      isRunning ||
      failedStage !== null ||
      completedStages.ingest ||
      completedStages.index ||
      completedStages.workflow,
    [isRunning, failedStage, completedStages],
  )

  if (!targetProjectId) {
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
      <div className="flex flex-wrap items-center justify-between gap-3">
        <Link
          to={`/projects/${targetProjectId}/discover`}
          className="inline-flex items-center gap-1.5 text-sm font-medium text-slate-600 hover:text-slate-900"
        >
          <ArrowLeft className="h-4 w-4" aria-hidden="true" />
          Back to Discover Papers
        </Link>

        <div className="flex flex-wrap items-center gap-2.5">
          <Link
            to={`/projects/${targetProjectId}/analyses`}
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
          >
            <History className="h-3.5 w-3.5 text-slate-500" aria-hidden="true" />
            Analysis History
          </Link>
          {project ? (
            <span className="inline-flex items-center rounded-full border border-slate-200 bg-white px-3 py-1 text-xs font-medium text-slate-700">
              Topic: <strong className="ml-1 font-semibold text-slate-900">{project.name}</strong>
            </span>
          ) : null}
        </div>
      </div>

      <header>
        <h1 className="text-2xl font-bold tracking-tight text-slate-900">
          Review Your Selected Papers
        </h1>
        <p className="mt-1 text-sm text-slate-600">
          Confirm the papers to include, describe your research goal, and launch full analysis and
          literature synthesis.
        </p>
      </header>

      {loading ? (
        <LoadingState label="Loading selected papers and document readiness..." rows={3} />
      ) : pageError ? (
        <ErrorBanner
          error={pageError}
          title="Could not load selected papers"
          onRetry={() => loadSelectedAndStatuses()}
        />
      ) : selectedPapers.length === 0 ? (
        <EmptyState
          title="No papers selected for analysis"
          description="Return to Discover Papers and select one or more research papers before starting analysis."
          icon={Search}
          action={
            <Link
              to={`/projects/${targetProjectId}/discover`}
              className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-700"
            >
              Back to Discover Papers
            </Link>
          }
        />
      ) : (
        <>
          <section
            aria-labelledby="research-goal-heading"
            className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm sm:p-6"
          >
            <div className="space-y-4">
              <div>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <label
                    id="research-goal-heading"
                    htmlFor="research-goal-input"
                    className="block text-sm font-semibold text-slate-900"
                  >
                    What do you want to investigate?
                  </label>
                  <span
                    className={`text-xs ${
                      trimmedGoalLength > GOAL_MAX_CHARS ? 'font-medium text-rose-600' : 'text-slate-400'
                    }`}
                  >
                    {trimmedGoalLength} / {GOAL_MAX_CHARS}
                  </span>
                </div>
                <p className="mt-0.5 text-xs text-slate-500">
                  Describe your objective, research questions, or comparison scope across the selected
                  papers (3–2000 characters).
                </p>
                <textarea
                  id="research-goal-input"
                  rows={4}
                  disabled={isRunning}
                  value={researchGoal}
                  onChange={(e) => {
                    setResearchGoal(e.target.value)
                    if (goalError) setGoalError('')
                  }}
                  placeholder="e.g., Compare hybrid retrieval methods and evaluation metrics across the selected studies, highlight verified performance findings, and identify open methodological gaps."
                  className={`mt-2 w-full rounded-xl border bg-slate-50/60 px-4 py-3 text-sm text-slate-900 placeholder:text-slate-400 focus:bg-white focus:outline-none focus:ring-2 ${
                    goalError
                      ? 'border-rose-300 focus:border-rose-500 focus:ring-rose-500/20'
                      : 'border-slate-300 focus:border-indigo-500 focus:ring-indigo-500/20'
                  }`}
                />
                {goalError ? <p className="mt-1.5 text-xs text-rose-600">{goalError}</p> : null}
              </div>

              <label className="flex cursor-pointer items-start gap-2.5 rounded-xl border border-slate-200 bg-slate-50/70 px-3.5 py-2.5 text-sm text-slate-700">
                <input
                  type="checkbox"
                  checked={includeAbstractFallback}
                  disabled={isRunning}
                  onChange={(e) => {
                    setIncludeAbstractFallback(e.target.checked)
                    setReadinessSummary(null)
                  }}
                  className="mt-0.5 h-4 w-4 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
                />
                <div>
                  <span className="font-medium text-slate-800">
                    Include abstracts for papers without readable PDFs
                  </span>
                  <p className="mt-0.5 text-xs text-slate-500">
                    When unchecked, only papers with extracted open-access full text are analyzed.
                  </p>
                </div>
              </label>

              {exceedsPaperLimit ? (
                <div
                  className="rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-900"
                  role="alert"
                >
                  <p className="font-semibold">
                    Too many selected papers ({selectedPapers.length} selected · maximum{' '}
                    {WORKFLOW_MAX_PAPERS})
                  </p>
                  <p className="mt-0.5">
                    Remove {selectedPapers.length - WORKFLOW_MAX_PAPERS}{' '}
                    {selectedPapers.length - WORKFLOW_MAX_PAPERS === 1 ? 'paper' : 'papers'} below
                    so the selection stays within the {WORKFLOW_MAX_PAPERS}-paper limit per analysis
                    run.
                  </p>
                </div>
              ) : null}

              <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-100 pt-4">
                <p className="text-xs text-slate-500">
                  {selectedPapers.length} of {WORKFLOW_MAX_PAPERS} maximum selected papers ready for
                  review
                </p>

                <AnalysisLaunchButtons
                  isRunning={isRunning}
                  runMode={runMode}
                  exceedsPaperLimit={exceedsPaperLimit}
                  onStartDirect={() =>
                    runAnalysisPipeline({
                      reusePrepared: completedStages.ingest && completedStages.index && !failedStage,
                      mode: ANALYSIS_MODE_DIRECT,
                    })
                  }
                  onStartWorkflow={() =>
                    runAnalysisPipeline({
                      reusePrepared: completedStages.ingest && completedStages.index && !failedStage,
                      mode: ANALYSIS_MODE_MULTI_AGENT,
                    })
                  }
                />
              </div>
            </div>
          </section>

          <AnalysisProgressPanel
            activeStage={activeStage}
            completedStages={completedStages}
            failedStage={failedStage}
            stageError={stageError}
            readinessSummary={readinessSummary}
            isRunning={isRunning}
            runMode={runMode}
            onRetryFailedStage={() =>
              runAnalysisPipeline({ reusePrepared: true, mode: runMode })
            }
          />

          <section aria-labelledby="selected-papers-list-heading" className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2 px-1">
              <h2
                id="selected-papers-list-heading"
                className="text-sm font-semibold text-slate-900"
              >
                Selected Papers ({selectedPapers.length})
              </h2>
              <Link
                to={`/projects/${targetProjectId}/discover`}
                className="text-xs font-medium text-indigo-600 hover:text-indigo-700"
              >
                Add or change selection in Discover Papers
              </Link>
            </div>

            <div className="space-y-3">
              {selectedPapers.map((projectPaper) => (
                <SelectedPaperCard
                  key={projectPaper.paper_id}
                  projectPaper={projectPaper}
                  documentStatus={documentsByPaperId[projectPaper.paper_id] || null}
                  indexItem={indexItemsByPaperId[projectPaper.paper_id] || null}
                  includeAbstractFallback={includeAbstractFallback}
                  hasPreparationRun={hasStartedAnyStage}
                  isRemoving={removingPaperIds.has(projectPaper.paper_id)}
                  removeError={removeErrorsByPaperId[projectPaper.paper_id] || ''}
                  onRemove={handleRemovePaper}
                  onViewDetails={(item) => setDetailTarget(item)}
                />
              ))}
            </div>
          </section>
        </>
      )}

      <PaperDetailModal
        open={Boolean(detailTarget)}
        projectPaper={detailTarget}
        isUpdating={detailTarget ? removingPaperIds.has(detailTarget.paper_id) : false}
        onToggleSelect={(paperId) => handleRemovePaper(paperId)}
        onClose={() => setDetailTarget(null)}
      />
    </div>
  )
}
