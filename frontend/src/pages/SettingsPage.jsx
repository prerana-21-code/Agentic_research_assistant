import { Link } from 'react-router-dom'
import { BookOpen, Info, PlusCircle } from 'lucide-react'

export function SettingsPage() {
  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <header>
        <h1 className="text-2xl font-bold tracking-tight text-slate-900">
          Settings
        </h1>
        <p className="mt-1 text-sm text-slate-600">
          Current research assistant preferences and active discovery configuration.
        </p>
      </header>

      <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex items-start gap-3">
          <div className="rounded-xl bg-indigo-50 p-2.5 text-indigo-600">
            <BookOpen className="h-5 w-5" aria-hidden="true" />
          </div>
          <div className="space-y-1">
            <h2 className="text-base font-semibold text-slate-900">
              Literature Discovery Preferences
            </h2>
            <p className="text-sm text-slate-600">
              Paper discovery currently queries <strong>OpenAlex</strong> by default when starting
              a new research search. Publication-year bounds and result limits can be tailored
              directly in the search form for each topic.
            </p>
          </div>
        </div>

        <dl className="mt-6 grid gap-4 border-t border-slate-100 pt-5 sm:grid-cols-2">
          <div className="rounded-xl bg-slate-50 px-4 py-3">
            <dt className="text-xs font-medium uppercase tracking-wide text-slate-500">
              Active Search Source
            </dt>
            <dd className="mt-1 text-sm font-semibold text-slate-900">OpenAlex</dd>
          </div>
          <div className="rounded-xl bg-slate-50 px-4 py-3">
            <dt className="text-xs font-medium uppercase tracking-wide text-slate-500">
              Workspace Persistence
            </dt>
            <dd className="mt-1 text-sm font-semibold text-slate-900">
              Automatic per new research topic
            </dd>
          </div>
        </dl>
      </section>

      <div
        className="flex items-start justify-between gap-4 rounded-2xl border border-slate-200 bg-white p-5 text-sm text-slate-600"
        role="note"
      >
        <div className="flex items-start gap-3">
          <Info className="mt-0.5 h-4 w-4 shrink-0 text-slate-400" aria-hidden="true" />
          <p className="leading-relaxed">
            No user account or login is required. Additional analysis, review export, and
            customizable preferences will be introduced in upcoming phases.
          </p>
        </div>
        <Link
          to="/new-research"
          className="inline-flex shrink-0 items-center gap-1.5 rounded-xl bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
        >
          <PlusCircle className="h-3.5 w-3.5" aria-hidden="true" />
          New Research
        </Link>
      </div>
    </div>
  )
}
