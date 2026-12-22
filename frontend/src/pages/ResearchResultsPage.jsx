import { useCallback, useEffect, useMemo, useState } from 'react'
import { Link, useLocation, useNavigate, useParams } from 'react-router-dom'
import {
  AlertTriangle,
  ArrowLeft,
  CheckCircle2,
  Clock,
  History,
  Info,
  Trash2,
} from 'lucide-react'
import { deleteResearchAnalysis, getResearchAnalysis } from '../api/researchAnalysisApi'
import { ConfirmDialog } from '../components/common/ConfirmDialog'
import { EmptyState, ErrorBanner, LoadingState } from '../components/common/StateViews'
import {
  ExecutiveSummarySection,
  FindingsComparisonSection,
  LimitationsSection,
  LiteratureReviewSection,
  MethodologyComparisonSection,
  PaperAnalysesSection,
  ResearchGapsSection,
} from '../components/synthesis/SynthesisSections'
import { formatDateTime } from '../utils/formatters'

const RESULT_TABS = [
  { key: 'all', label: 'Full Report' },
  { key: 'summary', label: 'Executive Summary' },
  { key: 'papers', label: 'Paper Analyses' },
  { key: 'methodology', label: 'Methodology' },
  { key: 'findings', label: 'Findings' },
  { key: 'limitations', label: 'Limitations' },
  { key: 'gaps', label: 'Research Gaps' },
  { key: 'review', label: 'Literature Review & Sources' },
]

function normalizeRecordShape(rawRecord, routeProjectId) {
  if (!rawRecord || typeof rawRecord !== 'object') return null

  // Supports both POST ResearchAnalysisExecuteResponse ({ analysis_id, ... })
  // and GET ResearchAnalysisDetailResponse ({ id, ... }).
  const analysisId = rawRecord.id ?? rawRecord.analysis_id ?? null
  const result = rawRecord.result || null
  const projectId =
    result?.project_id ??
    rawRecord.project_id ??
    (Number.isInteger(Number(routeProjectId)) && Number(routeProjectId) > 0
      ? Number(routeProjectId)
      : null)

  return {
    analysisId,
    projectId,
    status: rawRecord.status || result?.status || 'completed',
    researchGoal: rawRecord.research_goal || result?.research_goal || '',
    createdAt: rawRecord.created_at || null,
    errorMessage: rawRecord.error_message || null,
    warnings: Array.isArray(result?.warnings)
      ? result.warnings
      : Array.isArray(rawRecord.warnings)
        ? rawRecord.warnings
        : [],
    diagnostics: result?.diagnostics || rawRecord.diagnostics || null,
    result,
  }
}

export function ResearchResultsPage() {
  const { projectId: routeProjectId, analysisId: routeAnalysisId } = useParams()
  const location = useLocation()
  const navigate = useNavigate()

  const numericAnalysisId = Number(routeAnalysisId)
  const validAnalysisId = Number.isInteger(numericAnalysisId) && numericAnalysisId > 0

  const initialRecord = useMemo(() => {
    const stateResp = location.state?.analysisResponse
    if (
      stateResp &&
      validAnalysisId &&
      Number(stateResp.analysis_id ?? stateResp.id) === numericAnalysisId
    ) {
      return stateResp
    }
    return null
  }, [location.state, numericAnalysisId, validAnalysisId])

  const [rawRecord, setRawRecord] = useState(initialRecord)
  const [loading, setLoading] = useState(!initialRecord && validAnalysisId)
  const [error, setError] = useState(null)
  const [activeTab, setActiveTab] = useState('all')

  const [confirmDeleteOpen, setConfirmDeleteOpen] = useState(false)
  const [deleting, setDeleting] = useState(false)
  const [deleteError, setDeleteError] = useState(null)

  const fetchAnalysis = useCallback(
    async (signal) => {
      if (!validAnalysisId) {
        setLoading(false)
        return
      }
      setLoading(true)
      setError(null)
      try {
        const detail = await getResearchAnalysis(numericAnalysisId, { signal })
        if (!signal?.aborted) {
          setRawRecord(detail)
        }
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
    [numericAnalysisId, validAnalysisId],
  )

  useEffect(() => {
    if (initialRecord) {
      setRawRecord(initialRecord)
      setLoading(false)
      setError(null)
      return undefined
    }
    const controller = new AbortController()
    fetchAnalysis(controller.signal)
    return () => controller.abort()
  }, [initialRecord, fetchAnalysis])

  const normalized = useMemo(
    () => normalizeRecordShape(rawRecord, routeProjectId),
    [rawRecord, routeProjectId],
  )

  const sourceMap = useMemo(() => {
    const map = new Map()
    const refs = normalized?.result?.referenced_sources
    if (Array.isArray(refs)) {
      for (const item of refs) {
        if (item?.source_id) {
          map.set(item.source_id, item)
        }
      }
    }
    return map
  }, [normalized])

  const handleConfirmDelete = async () => {
    if (!validAnalysisId || deleting) return
    setDeleting(true)
    setDeleteError(null)
    try {
      await deleteResearchAnalysis(numericAnalysisId)
      setConfirmDeleteOpen(false)
      if (normalized?.projectId) {
        navigate(`/projects/${normalized.projectId}/analyses`, { replace: true })
      } else {
        navigate('/', { replace: true })
      }
    } catch (err) {
      setDeleteError(err)
    } finally {
      setDeleting(false)
    }
  }

  if (!validAnalysisId) {
    return (
      <div className="mx-auto max-w-4xl space-y-6">
        <ErrorBanner
          error="The requested research analysis link does not contain a valid analysis ID."
          title="Invalid analysis link"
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

  const resolvedProjectId = normalized?.projectId
  const synthesis = normalized?.result?.synthesis || null
  const result = normalized?.result || null
  const citationAudit = result?.citation_audit || null
  const retrievalStats = normalized?.diagnostics?.retrieval || null
  const warnings = normalized?.warnings || []

  return (
    <div className="mx-auto max-w-6xl space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-4">
          {resolvedProjectId ? (
            <>
              <Link
                to={`/projects/${resolvedProjectId}/selected-papers`}
                className="inline-flex items-center gap-1.5 text-sm font-medium text-slate-600 hover:text-slate-900"
              >
                <ArrowLeft className="h-4 w-4" aria-hidden="true" />
                Back to Selected Papers
              </Link>
              <Link
                to={`/projects/${resolvedProjectId}/analyses`}
                className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                <History className="h-3.5 w-3.5 text-slate-500" aria-hidden="true" />
                Analysis History
              </Link>
            </>
          ) : (
            <Link
              to="/"
              className="inline-flex items-center gap-1.5 text-sm font-medium text-slate-600 hover:text-slate-900"
            >
              <ArrowLeft className="h-4 w-4" aria-hidden="true" />
              Home
            </Link>
          )}
        </div>

        {normalized ? (
          <button
            type="button"
            onClick={() => {
              setDeleteError(null)
              setConfirmDeleteOpen(true)
            }}
            className="inline-flex items-center gap-1.5 rounded-xl border border-rose-200 bg-white px-3 py-1.5 text-xs font-medium text-rose-700 hover:bg-rose-50"
          >
            <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
            Delete Analysis Record
          </button>
        ) : null}
      </div>

      {loading ? (
        <LoadingState label="Loading research synthesis report..." rows={4} />
      ) : error ? (
        <ErrorBanner
          error={error}
          title="Could not load research analysis"
          onRetry={() => fetchAnalysis()}
        />
      ) : !normalized ? (
        <EmptyState
          title="Research analysis not found"
          description="This saved synthesis record may have been removed."
          action={
            resolvedProjectId ? (
              <Link
                to={`/projects/${resolvedProjectId}/analyses`}
                className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-700"
              >
                View Analysis History
              </Link>
            ) : null
          }
        />
      ) : (
        <>
          {deleteError ? (
            <ErrorBanner error={deleteError} title="Could not delete analysis record" />
          ) : null}

          <header className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm sm:p-6">
            <div className="flex flex-wrap items-start justify-between gap-4">
              <div className="space-y-1.5">
                <div className="flex flex-wrap items-center gap-2">
                  {normalized.status === 'completed' ? (
                    <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-0.5 text-xs font-medium text-emerald-700 ring-1 ring-inset ring-emerald-600/20">
                      <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
                      Synthesis Complete
                    </span>
                  ) : normalized.status === 'insufficient_evidence' ? (
                    <span className="inline-flex items-center gap-1 rounded-full bg-amber-50 px-2.5 py-0.5 text-xs font-medium text-amber-800 ring-1 ring-inset ring-amber-600/20">
                      <AlertTriangle className="h-3.5 w-3.5" aria-hidden="true" />
                      Insufficient Evidence
                    </span>
                  ) : (
                    <span className="inline-flex items-center gap-1 rounded-full bg-rose-50 px-2.5 py-0.5 text-xs font-medium text-rose-700 ring-1 ring-inset ring-rose-600/20">
                      <AlertTriangle className="h-3.5 w-3.5" aria-hidden="true" />
                      Synthesis Failed
                    </span>
                  )}

                  {normalized.createdAt ? (
                    <span className="inline-flex items-center gap-1 text-xs text-slate-500">
                      <Clock className="h-3.5 w-3.5 text-slate-400" aria-hidden="true" />
                      {formatDateTime(normalized.createdAt)}
                    </span>
                  ) : null}
                </div>

                <h1 className="text-xl font-bold tracking-tight text-slate-900 sm:text-2xl">
                  Research Synthesis Report
                </h1>
                {normalized.researchGoal ? (
                  <p className="text-sm text-slate-600">{normalized.researchGoal}</p>
                ) : null}
              </div>

              {normalized.diagnostics ? (
                <div className="rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2 text-xs text-slate-600">
                  <p>
                    Model:{' '}
                    <span className="font-medium text-slate-800">
                      {normalized.diagnostics.model}
                    </span>
                    {normalized.diagnostics.is_mock ? ' (Mock)' : ''}
                  </p>
                  {normalized.diagnostics.usage?.total_tokens != null ? (
                    <p className="mt-0.5 text-[11px] text-slate-500">
                      Tokens: {normalized.diagnostics.usage.total_tokens} · Sources:{' '}
                      {retrievalStats?.total_retrieved_sources ?? 0}
                    </p>
                  ) : null}
                </div>
              ) : null}
            </div>
          </header>

          {warnings.length > 0 ? (
            <div
              className="rounded-2xl border border-amber-200 bg-amber-50/80 px-4 py-3.5 text-xs text-amber-950"
              role="note"
            >
              <div className="flex items-start gap-2.5">
                <Info className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" aria-hidden="true" />
                <div className="space-y-1">
                  <p className="font-semibold">Evidence & Verification Notes</p>
                  <ul className="list-disc space-y-0.5 pl-4 leading-relaxed">
                    {warnings.map((w, idx) => (
                      <li key={idx}>{w}</li>
                    ))}
                  </ul>
                </div>
              </div>
            </div>
          ) : null}

          {normalized.status === 'insufficient_evidence' ? (
            <div className="rounded-2xl border border-amber-200 bg-white p-6 shadow-sm space-y-4">
              <div className="flex items-start gap-3">
                <div className="rounded-full bg-amber-100 p-2 text-amber-700">
                  <AlertTriangle className="h-5 w-5" aria-hidden="true" />
                </div>
                <div className="space-y-1">
                  <h2 className="text-base font-semibold text-slate-900">
                    Insufficient paper evidence to run synthesis
                  </h2>
                  <p className="text-sm leading-relaxed text-slate-600">
                    None of the selected papers had readable full-text PDF sections (or enabled
                    abstract fallbacks) available for retrieval, so no AI synthesis was fabricated.
                  </p>
                </div>
              </div>

              {resolvedProjectId ? (
                <Link
                  to={`/projects/${resolvedProjectId}/selected-papers`}
                  className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-700"
                >
                  Return to Selected Papers
                </Link>
              ) : null}
            </div>
          ) : normalized.status === 'failed' || !synthesis ? (
            <div className="rounded-2xl border border-rose-200 bg-white p-6 shadow-sm space-y-4">
              <ErrorBanner
                error={
                  normalized.errorMessage ||
                  'This research synthesis run did not produce completed output.'
                }
                title="Research analysis could not be completed"
              />
              {resolvedProjectId ? (
                <Link
                  to={`/projects/${resolvedProjectId}/selected-papers`}
                  className="inline-flex items-center gap-2 rounded-xl border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50"
                >
                  Back to Selected Papers
                </Link>
              ) : null}
            </div>
          ) : (
            <>
              <nav
                aria-label="Synthesis report sections"
                className="flex flex-wrap gap-1.5 rounded-2xl border border-slate-200 bg-white p-2 shadow-sm"
              >
                {RESULT_TABS.map((tab) => (
                  <button
                    key={tab.key}
                    type="button"
                    onClick={() => setActiveTab(tab.key)}
                    className={`rounded-xl px-3 py-1.5 text-xs font-medium transition-colors ${
                      activeTab === tab.key
                        ? 'bg-indigo-600 text-white shadow-sm'
                        : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
                    }`}
                  >
                    {tab.label}
                  </button>
                ))}
              </nav>

              <div className="space-y-6">
                {activeTab === 'all' || activeTab === 'summary' ? (
                  <ExecutiveSummarySection
                    researchGoal={synthesis.research_goal}
                    executiveSummary={synthesis.executive_summary}
                    retrievalStats={retrievalStats}
                    citationAudit={citationAudit}
                  />
                ) : null}

                {activeTab === 'all' || activeTab === 'papers' ? (
                  <PaperAnalysesSection
                    paperAnalyses={synthesis.paper_analyses}
                    sourceMap={sourceMap}
                  />
                ) : null}

                {activeTab === 'all' || activeTab === 'methodology' ? (
                  <MethodologyComparisonSection
                    methodologyComparison={synthesis.methodology_comparison}
                    sourceMap={sourceMap}
                  />
                ) : null}

                {activeTab === 'all' || activeTab === 'findings' ? (
                  <FindingsComparisonSection
                    findingsComparison={synthesis.findings_comparison}
                    sourceMap={sourceMap}
                  />
                ) : null}

                {activeTab === 'all' || activeTab === 'limitations' ? (
                  <LimitationsSection
                    limitations={synthesis.limitations}
                    sourceMap={sourceMap}
                  />
                ) : null}

                {activeTab === 'all' || activeTab === 'gaps' ? (
                  <ResearchGapsSection
                    gaps={synthesis.potential_research_gaps}
                    sourceMap={sourceMap}
                  />
                ) : null}

                {activeTab === 'all' || activeTab === 'review' ? (
                  <LiteratureReviewSection
                    literatureReview={synthesis.literature_review}
                    referencedSources={result?.referenced_sources}
                    sourceMap={sourceMap}
                  />
                ) : null}
              </div>
            </>
          )}
        </>
      )}

      <ConfirmDialog
        open={confirmDeleteOpen}
        title="Delete saved research analysis record?"
        message="This deletes only the saved research analysis record from history. Your selected papers, downloaded PDFs, and project workspace will remain intact."
        confirmLabel="Delete Analysis Record"
        loading={deleting}
        danger
        onConfirm={handleConfirmDelete}
        onCancel={() => {
          if (!deleting) setConfirmDeleteOpen(false)
        }}
      />
    </div>
  )
}
