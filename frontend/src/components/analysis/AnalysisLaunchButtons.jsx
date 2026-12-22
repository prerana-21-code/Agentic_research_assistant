import { Loader2, Network, Play } from 'lucide-react'
import { ANALYSIS_MODE_MULTI_AGENT } from '../../utils/workflowNavigation'

export function AnalysisLaunchButtons({
  isRunning = false,
  runMode = 'direct',
  exceedsPaperLimit = false,
  onStartDirect = null,
  onStartWorkflow = null,
}) {
  const isDisabled = isRunning || exceedsPaperLimit
  const directRunning = isRunning && runMode !== ANALYSIS_MODE_MULTI_AGENT
  const workflowRunning = isRunning && runMode === ANALYSIS_MODE_MULTI_AGENT

  return (
    <div className="flex w-full flex-col gap-2.5 sm:w-auto sm:flex-row sm:items-center">
      <button
        type="button"
        disabled={isDisabled}
        onClick={onStartDirect}
        className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white shadow-sm transition-colors hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-60 sm:w-auto"
      >
        {directRunning ? (
          <>
            <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
            Starting Research Analysis...
          </>
        ) : (
          <>
            <Play className="h-4 w-4" aria-hidden="true" />
            Start Research Analysis
          </>
        )}
      </button>

      <button
        type="button"
        disabled={isDisabled}
        onClick={onStartWorkflow}
        className="inline-flex w-full items-center justify-center gap-2 rounded-xl border border-indigo-300 bg-white px-5 py-2.5 text-sm font-semibold text-indigo-700 shadow-sm transition-colors hover:bg-indigo-50 disabled:cursor-not-allowed disabled:opacity-60 sm:w-auto"
      >
        {workflowRunning ? (
          <>
            <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
            Running Multi-agent Workflow...
          </>
        ) : (
          <>
            <Network className="h-4 w-4" aria-hidden="true" />
            Multi-agent Research Workflow
          </>
        )}
      </button>
    </div>
  )
}
