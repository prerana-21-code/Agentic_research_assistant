import { AlertCircle, CheckCircle2, Circle, Loader2, RefreshCw } from 'lucide-react'
import { ANALYSIS_MODE_MULTI_AGENT } from '../../utils/workflowNavigation'

function StepIcon({ status }) {
  if (status === 'completed') {
    return <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-600" aria-hidden="true" />
  }
  if (status === 'active') {
    return <Loader2 className="h-4 w-4 shrink-0 animate-spin text-indigo-600" aria-hidden="true" />
  }
  if (status === 'failed') {
    return <AlertCircle className="h-4 w-4 shrink-0 text-rose-600" aria-hidden="true" />
  }
  return <Circle className="h-4 w-4 shrink-0 text-slate-300" aria-hidden="true" />
}

const SYNTHESIS_SUBSTEPS = [
  'Retrieving balanced paper evidence',
  'Analyzing individual papers',
  'Comparing methodologies and findings',
  'Validating citations and review',
]

const MULTI_AGENT_SUBSTEPS = [
  'Planning the research steps',
  'Analyzing each selected paper',
  'Comparing findings and gaps',
  'Auditing evidence and drafting review',
]

export function AnalysisProgressPanel({
  activeStage,
  completedStages,
  failedStage = null,
  stageError = null,
  readinessSummary = null,
  isRunning = false,
  runMode = 'direct',
  onRetryFailedStage = null,
}) {
  if (!isRunning && !failedStage && !completedStages.ingest && !readinessSummary?.stopReason) {
    return null
  }

  const getStatus = (stageKey) => {
    if (failedStage === stageKey) return 'failed'
    if (completedStages[stageKey]) return 'completed'
    if (activeStage === stageKey) return 'active'
    return 'pending'
  }

  const ingestStatus = getStatus('ingest')
  const indexStatus = getStatus('index')
  const workflowStatus = getStatus('workflow')
  const isMultiAgent = runMode === ANALYSIS_MODE_MULTI_AGENT

  return (
    <div
      className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm"
      role="status"
      aria-live="polite"
    >
      <div className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-semibold text-slate-900">
            {isRunning
              ? activeStage === 'ingest'
                ? 'Preparing your selected research papers...'
                : activeStage === 'index'
                  ? 'Preparing papers for AI search...'
                  : isMultiAgent
                    ? 'Running multi-agent research workflow...'
                    : 'Synthesizing research findings and literature review...'
              : failedStage || readinessSummary?.stopReason
                ? 'Research preparation update'
                : 'Preparation progress'}
          </h3>
          {isRunning ? (
            <span className="text-xs font-medium text-indigo-600">
              In progress — please keep this page open
            </span>
          ) : null}
        </div>

        <ol className="space-y-3 text-sm">
          <li className="flex items-start gap-2.5">
            <StepIcon status={ingestStatus} />
            <div>
              <p className="font-medium text-slate-800">Preparing research documents</p>
              <p className="text-xs text-slate-500">
                {ingestStatus === 'active'
                  ? 'Downloading open-access PDFs and extracting structured text...'
                  : ingestStatus === 'completed'
                    ? 'Document collection and text extraction finished.'
                    : ingestStatus === 'failed'
                      ? 'Could not complete document preparation.'
                      : 'Pending document preparation.'}
              </p>
            </div>
          </li>

          <li className="flex items-start gap-2.5">
            <StepIcon status={indexStatus} />
            <div>
              <p className="font-medium text-slate-800">Preparing papers for AI search</p>
              <p className="text-xs text-slate-500">
                {indexStatus === 'active'
                  ? 'Organizing extracted text sections for semantic retrieval...'
                  : indexStatus === 'completed'
                    ? 'Prepared papers verified against workspace status.'
                    : indexStatus === 'failed'
                      ? 'Search preparation did not complete.'
                      : 'Waiting for document preparation.'}
              </p>
            </div>
          </li>

          <li className="flex items-start gap-2.5">
            <StepIcon status={workflowStatus} />
            <div className="space-y-1.5">
              <p className="font-medium text-slate-800">
                {isMultiAgent
                  ? 'Running multi-agent research workflow'
                  : 'Synthesizing research findings and literature review'}
              </p>
              <p className="text-xs text-slate-500">
                {workflowStatus === 'active'
                  ? isMultiAgent
                    ? 'Planning the research, analyzing each paper, comparing findings, checking citations, and writing the literature review:'
                    : 'Retrieving balanced evidence across selected papers, generating structured comparisons, and verifying citations:'
                  : workflowStatus === 'completed'
                    ? isMultiAgent
                      ? 'Multi-agent research workflow completed.'
                      : 'Research synthesis completed and verified.'
                    : workflowStatus === 'failed'
                      ? isMultiAgent
                        ? 'The multi-agent research workflow did not complete.'
                        : 'The research synthesis step did not complete.'
                      : 'Runs once selected papers are confirmed ready.'}
              </p>
              <ul className="grid gap-1 text-xs text-slate-500 sm:grid-cols-2">
                {(isMultiAgent ? MULTI_AGENT_SUBSTEPS : SYNTHESIS_SUBSTEPS).map((label) => (
                  <li key={label} className="flex items-center gap-1.5">
                    <span
                      className={`h-1.5 w-1.5 rounded-full ${
                        workflowStatus === 'completed'
                          ? 'bg-emerald-500'
                          : workflowStatus === 'active'
                            ? 'bg-indigo-400'
                            : 'bg-slate-300'
                      }`}
                    />
                    <span>{label}</span>
                  </li>
                ))}
              </ul>
            </div>
          </li>
        </ol>

        {readinessSummary?.summaryText ? (
          <div className="rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-xs text-slate-700">
            {readinessSummary.summaryText}
          </div>
        ) : null}

        {readinessSummary?.stopReason ? (
          <div
            className="rounded-xl border border-amber-200 bg-amber-50 px-3.5 py-3 text-xs text-amber-900"
            role="alert"
          >
            <p className="font-semibold">Additional evidence needed before starting analysis</p>
            <p className="mt-1 leading-relaxed">{readinessSummary.stopReason}</p>
          </div>
        ) : null}

        {stageError ? (
          <div
            className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-900"
            role="alert"
          >
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <p className="font-semibold">
                  {failedStage === 'ingest'
                    ? 'Failed while preparing research documents'
                    : failedStage === 'index'
                      ? 'Failed while preparing papers for AI search'
                      : isMultiAgent
                        ? 'Failed while running multi-agent workflow'
                        : 'Failed while running research analysis'}
                </p>
                <p className="mt-0.5 text-xs text-rose-800">
                  {stageError.message || 'An unexpected error occurred.'}
                </p>
              </div>
              {onRetryFailedStage && failedStage ? (
                <button
                  type="button"
                  onClick={onRetryFailedStage}
                  className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-rose-300 bg-white px-3 py-1.5 text-xs font-medium text-rose-800 hover:bg-rose-100"
                >
                  <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                  Retry failed step
                </button>
              ) : null}
            </div>
          </div>
        ) : null}
      </div>
    </div>
  )
}
