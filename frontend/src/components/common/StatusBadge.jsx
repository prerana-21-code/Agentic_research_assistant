const VARIANT_STYLES = {
  ok: 'bg-emerald-50 text-emerald-700 ring-emerald-600/20',
  completed: 'bg-emerald-50 text-emerald-700 ring-emerald-600/20',
  partial_failure: 'bg-amber-50 text-amber-800 ring-amber-600/20',
  insufficient_evidence: 'bg-slate-100 text-slate-700 ring-slate-500/20',
  failed: 'bg-rose-50 text-rose-700 ring-rose-600/20',
  error: 'bg-rose-50 text-rose-700 ring-rose-600/20',
  mock: 'bg-indigo-50 text-indigo-700 ring-indigo-600/20',
  neutral: 'bg-slate-100 text-slate-700 ring-slate-500/20',
}

export function StatusBadge({ label, variant = 'neutral' }) {
  const style = VARIANT_STYLES[variant] || VARIANT_STYLES.neutral
  return (
    <span
      className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-medium ring-1 ring-inset ${style}`}
    >
      {label}
    </span>
  )
}
