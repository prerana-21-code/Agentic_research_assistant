import { AlertCircle, CheckCircle2, FolderOpen, RefreshCw } from 'lucide-react'

export function LoadingState({ label = 'Loading data...', rows = 3 }) {
  return (
    <div className="space-y-3" role="status" aria-live="polite">
      <p className="text-xs font-medium text-slate-500">{label}</p>
      {Array.from({ length: rows }).map((_, idx) => (
        <div
          key={idx}
          className="h-16 animate-pulse rounded-xl border border-slate-200 bg-white/80"
        />
      ))}
    </div>
  )
}

export function EmptyState({ title, description, action = null, icon: Icon = FolderOpen }) {
  return (
    <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-slate-300 bg-white px-6 py-10 text-center">
      <div className="mb-3 rounded-full bg-slate-100 p-3 text-slate-500">
        <Icon className="h-6 w-6" aria-hidden="true" />
      </div>
      <h3 className="text-sm font-semibold text-slate-900">{title}</h3>
      {description ? (
        <p className="mt-1 max-w-md text-sm text-slate-600">{description}</p>
      ) : null}
      {action ? <div className="mt-4">{action}</div> : null}
    </div>
  )
}

export function ErrorBanner({ error, title = 'Request failed', onRetry = null }) {
  if (!error) return null
  const message = typeof error === 'string' ? error : error.message || 'Unexpected error occurred.'
  const fieldErrors = error && typeof error === 'object' ? error.fieldErrors || {} : {}
  const fieldEntries = Object.entries(fieldErrors)

  return (
    <div
      className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-900"
      role="alert"
    >
      <div className="flex items-start justify-between gap-3">
        <div className="flex items-start gap-2.5">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" aria-hidden="true" />
          <div>
            <p className="font-semibold">{title}</p>
            <p className="mt-0.5 text-rose-800">{message}</p>
            {fieldEntries.length > 0 ? (
              <ul className="mt-1.5 list-disc space-y-0.5 pl-4 text-xs text-rose-800">
                {fieldEntries.map(([field, detail]) => (
                  <li key={field}>
                    <span className="font-medium">{field}:</span> {detail}
                  </li>
                ))}
              </ul>
            ) : null}
          </div>
        </div>
        {onRetry ? (
          <button
            type="button"
            onClick={onRetry}
            className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-rose-300 bg-white px-2.5 py-1 text-xs font-medium text-rose-800 hover:bg-rose-100"
          >
            <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
            Retry
          </button>
        ) : null}
      </div>
    </div>
  )
}

export function SuccessBanner({ message, onDismiss = null }) {
  if (!message) return null
  return (
    <div
      className="flex items-center justify-between gap-3 rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-3 text-sm text-emerald-900"
      role="status"
    >
      <div className="flex items-center gap-2">
        <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-600" aria-hidden="true" />
        <span>{message}</span>
      </div>
      {onDismiss ? (
        <button
          type="button"
          onClick={onDismiss}
          className="text-xs font-medium text-emerald-800 hover:underline"
        >
          Dismiss
        </button>
      ) : null}
    </div>
  )
}
