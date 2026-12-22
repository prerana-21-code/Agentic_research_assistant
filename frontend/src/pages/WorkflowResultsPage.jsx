import { useCallback, useEffect, useMemo, useState } from 'react'
import { Link, useLocation, useParams } from 'react-router-dom'
import { AlertTriangle, ArrowLeft, CheckCircle2, Info, Search } from 'lucide-react'
import { getWorkflowRun } from '../api/analysisApi'
import { ErrorBanner, LoadingState } from '../components/common/StateViews'
import {
  CitationsAuditTab,
  ComparisonTab,
  LiteratureReviewTab,
  PaperAnalysesTab,
  PlanDiagnosticsTab,
  ResearchGapsTab,
} from '../components/results/WorkflowResultTabs'

const TABS = [
  { key: 'review', label: 'Literature Review' },
  { key: 'analyses', label: 'Paper Analyses' },
  { key: 'comparison', label: 'Comparison' },
  { key: 'gaps', label: 'Research Gaps' },
  { key: 'citations', label: 'Evidence & Citations' },
  { key: 'plan', label: 'Plan & Run Summary' },
]

export function WorkflowResultsPage() {
  const { projectId: routeProjectId, workflowId: routeWorkflowId } = useParams()
  const location = useLocation()

  const numericWorkflowId = Number(routeWorkflowId)
  const validWorkflowId = Number.isInteger(numericWorkflowId) && numericWorkflowId > 0

  const initialRecord =
    location.state?.workflowResponse &&
    Number(location.state.workflowResponse.workflow_id) === numericWorkflowId
      ? location.state.workflowResponse
      : null

  const [workflowRecord, setWorkflowRecord] = useState(initialRecord)
  const [loading, setLoading] = useState(!initialRecord && validWorkflowId)
  const [error, setError] = useState(null)
  const [activeTab, setActiveTab] = useState('review')

  const fetchRun = useCallback(async (signal) => {
    if (!validWorkflowId) {
      setLoading(false)
      return
    }
    setLoading(true)
    setError(null)
    try {
      const detail = await getWorkflowRun(numericWorkflowId, { signal })
      if (!signal?.aborted) {
        setWorkflowRecord(detail)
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
  }, [numericWorkflowId, validWorkflowId])

  useEffect(() => {
    if (initialRecord) {
      setWorkflowRecord(initialRecord)
      setLoading(false)
      setError(null)
      return undefined
    }
    const controller = new AbortController()
    fetchRun(controller.signal)
    return () => controller.abort()
  }, [initialRecord, fetchRun])

  const result = workflowRecord?.result || null
  const resolvedProjectId =
    result?.project_id || workflowRecord?.project_id || Number(routeProjectId) || null

  const paperTitleById = useMemo(() => {
    const map = new Map()
    const snapshot = location.state?.selectedPapersSnapshot
    if (Array.isArray(snapshot)) {
      for (const pp of snapshot) {
        if (pp?.paper_id && pp?.paper?.title) {
          map.set(pp.paper_id, pp.paper.title)
        }
      }
    }
    if (Array.isArray(result?.paper_analyses)) {
      for (const analysis of result.paper_analyses) {
        if (analysis?.paper_id && analysis?.title) {
          map.set(analysis.paper_id, analysis.title)
        }
      }
    }
    if (Array.isArray(result?.literature_review?.referenced_sources)) {
      for (const ref of result.literature_review.referenced_sources) {
        if (ref?.paper_id && ref?.title) {
          map.set(ref.paper_id, ref.title)
        }
      }
    }
    return map
  }, [location.state, result])

  if (!validWorkflowId) {
    return (
      <div className="mx-auto max-w-4xl space-y-6">
        <ErrorBanner error="The requested research analysis link is invalid." title="Invalid result" />
        <Link
          to="/"
          className="inline-flex items-center gap-2 rounded-xl border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50"
        >
          Return to Home
        </Link>
      </div>
    )
  }

  if (loading) {
    return (
      <div className="mx-auto max-w-5xl space-y-6">
        <LoadingState label="Loading research analysis results..." rows={4} />
      </div>
    )
  }

  if (error) {
    return (
      <div className="mx-auto max-w-5xl space-y-6">
        <ErrorBanner
          error={error}
          title="Could not load research analysis results"
          onRetry={() => fetchRun()}
        />
        {resolvedProjectId ? (
          <Link
            to={`/projects/${resolvedProjectId}/selected-papers`}
            className="inline-flex items-center gap-2 rounded-xl border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50"
          >
            <ArrowLeft className="h-4 w-4" aria-hidden="true" />
            Back to Selected Papers
          </Link>
        ) : null}
      </div>
    )
  }

  if (!result) {
    return (
      <div className="mx-auto max-w-4xl space-y-6">
        <ErrorBanner
          error={
            workflowRecord?.error_message ||
            'This analysis run did not produce a structured result.'
          }
          title="Analysis did not complete"
        />
        {resolvedProjectId ? (
          <Link
            to={`/projects/${resolvedProjectId}/selected-papers`}
            className="inline-flex items-center gap-2 rounded-xl border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50"
          >
            <ArrowLeft className="h-4 w-4" aria-hidden="true" />
            Back to Selected Papers
          </Link>
        ) : null}
      </div>
    )
  }

  const isMockRun =
    workflowRecord?.is_mock ||
    result.citation_audit?.assessment_mode === 'mock' ||
    Boolean(result.diagnostics?.stage_traces?.some((trace) => trace.is_mock))

  const statusMeta =
    result.status === 'completed'
      ? {
          label: 'Completed',
          style: 'bg-emerald-50 text-emerald-700 ring-1 ring-inset ring-emerald-600/20',
          Icon: CheckCircle2,
        }
      : result.status === 'partial_failure'
        ? {
            label: 'Partial Results',
            style: 'bg-amber-50 text-amber-800 ring-1 ring-inset ring-amber-600/20',
            Icon: AlertTriangle,
          }
        : {
            label: 'Insufficient Evidence',
            style: 'bg-amber-50 text-amber-800 ring-1 ring-inset ring-amber-600/20',
            Icon: Info,
          }

  const StatusIcon = statusMeta.Icon

  return (
    <div className="mx-auto max-w-5xl space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        {resolvedProjectId ? (
          <Link
            to={`/projects/${resolvedProjectId}/selected-papers`}
            className="inline-flex items-center gap-1.5 text-sm font-medium text-slate-600 hover:text-slate-900"
          >
            <ArrowLeft className="h-4 w-4" aria-hidden="true" />
            Back to Selected Papers
          </Link>
        ) : (
          <Link
            to="/"
            className="inline-flex items-center gap-1.5 text-sm font-medium text-slate-600 hover:text-slate-900"
          >
            <ArrowLeft className="h-4 w-4" aria-hidden="true" />
            Home
          </Link>
        )}

        {resolvedProjectId ? (
          <Link
            to={`/projects/${resolvedProjectId}/discover`}
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 bg-white px-3.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
          >
            <Search className="h-3.5 w-3.5" aria-hidden="true" />
            Discover More Papers
          </Link>
        ) : null}
      </div>

      <header className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-3">
        <div className="flex flex-wrap items-center gap-2.5">
          <span
            className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-semibold ${statusMeta.style}`}
          >
            <StatusIcon className="h-3.5 w-3.5" aria-hidden="true" />
            {statusMeta.label}
          </span>
          <span className="text-xs text-slate-500">
            {result.selected_paper_ids?.length || 0} selected{' '}
            {result.selected_paper_ids?.length === 1 ? 'paper' : 'papers'} &middot;{' '}
            {result.paper_analyses?.length || 0} analyzed &middot;{' '}
            {result.registered_evidence_count} evidence passages checked
          </span>
        </div>

        <h1 className="text-2xl font-bold tracking-tight text-slate-900">
          {result.literature_review?.title || 'Research Analysis Results'}
        </h1>

        <p className="text-sm text-slate-600">
          <span className="font-medium text-slate-800">Research Goal:</span>{' '}
          {result.research_goal}
        </p>
      </header>

      {isMockRun ? (
        <div
          className="flex items-start gap-3 rounded-xl border border-slate-200 bg-white px-4 py-3 text-xs text-slate-700"
          role="note"
        >
          <Info className="mt-0.5 h-4 w-4 shrink-0 text-slate-400" aria-hidden="true" />
          <p className="leading-relaxed">
            This analysis ran with the offline mock LLM provider (`mock`), so claim verification is
            conservatively marked uncertain rather than semantically verified against a live
            reasoning model.
          </p>
        </div>
      ) : null}

      {result.warnings?.length > 0 ||
      result.failed_paper_ids?.length > 0 ||
      result.insufficient_paper_ids?.length > 0 ? (
        <div
          className="rounded-2xl border border-amber-200 bg-amber-50 p-4 text-xs text-amber-950 space-y-2"
          role="alert"
        >
          <p className="font-semibold">Warnings & Coverage Notes</p>
          {result.failed_paper_ids?.length > 0 ? (
            <p>
              <strong>Papers that failed analysis:</strong>{' '}
              {result.failed_paper_ids
                .map((pid) => paperTitleById.get(pid) || 'Selected paper')
                .join(', ')}
            </p>
          ) : null}
          {result.insufficient_paper_ids?.length > 0 ? (
            <p>
              <strong>Papers excluded due to insufficient evidence:</strong>{' '}
              {result.insufficient_paper_ids
                .map((pid) => paperTitleById.get(pid) || 'Selected paper')
                .join(', ')}
            </p>
          ) : null}
          {result.warnings?.length > 0 ? (
            <ul className="list-disc space-y-1 pl-4 text-amber-900">
              {result.warnings.map((warn, idx) => (
                <li key={idx}>{warn}</li>
              ))}
            </ul>
          ) : null}
        </div>
      ) : null}

      <div
        className="flex flex-wrap gap-1.5 rounded-2xl border border-slate-200 bg-white p-2 shadow-sm"
        role="tablist"
        aria-label="Research analysis sections"
      >
        {TABS.map((tab) => (
          <button
            key={tab.key}
            type="button"
            role="tab"
            aria-selected={activeTab === tab.key}
            onClick={() => setActiveTab(tab.key)}
            className={`rounded-xl px-3.5 py-2 text-xs font-semibold transition-colors ${
              activeTab === tab.key
                ? 'bg-indigo-600 text-white'
                : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
            }`}
          >
            {tab.label}
          </button>
        ))}
      </div>

      {activeTab === 'review' ? (
        <LiteratureReviewTab review={result.literature_review} />
      ) : activeTab === 'analyses' ? (
        <PaperAnalysesTab analyses={result.paper_analyses} />
      ) : activeTab === 'comparison' ? (
        <ComparisonTab comparison={result.comparison} paperTitleById={paperTitleById} />
      ) : activeTab === 'gaps' ? (
        <ResearchGapsTab researchGaps={result.research_gaps} paperTitleById={paperTitleById} />
      ) : activeTab === 'citations' ? (
        <CitationsAuditTab
          audit={result.citation_audit}
          validation={result.literature_review?.final_citation_validation}
        />
      ) : (
        <PlanDiagnosticsTab plan={result.plan} diagnostics={result.diagnostics} />
      )}
    </div>
  )
}
