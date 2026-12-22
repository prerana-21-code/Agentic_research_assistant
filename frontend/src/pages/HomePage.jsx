import { Link } from 'react-router-dom'
import {
  ArrowRight,
  BookOpen,
  FileSearch,
  History,
  PlusCircle,
  ShieldCheck,
  Sparkles,
} from 'lucide-react'

const FEATURES = [
  {
    title: 'Discover Academic Papers',
    description:
      'Search OpenAlex by topic and publication window, inspect abstracts and open-access links, and curate the exact papers you want to examine.',
    icon: FileSearch,
  },
  {
    title: 'AI-Powered Research Analysis',
    description:
      'Turn selected scholarly PDFs into structured findings, methodologies, and cross-paper comparisons tailored to your topic.',
    icon: Sparkles,
  },
  {
    title: 'Literature Review Generation',
    description:
      'Synthesize verified observations, methodological contrasts, and candidate research gaps into structured academic reviews.',
    icon: BookOpen,
  },
  {
    title: 'Evidence and Citation Tracking',
    description:
      'Keep every claim tied to its source paper, DOI, and page reference so conclusions stay grounded and verifiable.',
    icon: ShieldCheck,
  },
]

export function HomePage() {
  return (
    <div className="mx-auto max-w-5xl space-y-12 py-4 sm:py-8">
      <section className="rounded-3xl border border-slate-200 bg-white px-6 py-10 shadow-sm sm:px-10 sm:py-14">
        <div className="mx-auto max-w-3xl text-center">
          <h1 className="text-3xl font-bold tracking-tight text-slate-900 sm:text-5xl">
            Research smarter with AI
          </h1>
          <p className="mx-auto mt-4 max-w-2xl text-base leading-relaxed text-slate-600 sm:text-lg">
            Discover academic literature, analyse research papers and generate evidence-based
            literature reviews with AI.
          </p>

          <div className="mt-8 flex flex-col items-center justify-center gap-3 sm:flex-row">
            <Link
              to="/new-research"
              className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-600 px-6 py-3 text-sm font-semibold text-white shadow-sm transition-colors hover:bg-indigo-700 sm:w-auto"
            >
              <PlusCircle className="h-4 w-4" aria-hidden="true" />
              Start New Research
            </Link>
            <Link
              to="/recent-searches"
              className="inline-flex w-full items-center justify-center gap-2 rounded-xl border border-slate-300 bg-white px-6 py-3 text-sm font-semibold text-slate-700 transition-colors hover:bg-slate-50 sm:w-auto"
            >
              <History className="h-4 w-4" aria-hidden="true" />
              Explore Recent Research
            </Link>
          </div>
        </div>
      </section>

      <section aria-labelledby="home-capabilities-heading" className="space-y-4">
        <div className="flex items-center justify-between px-1">
          <h2
            id="home-capabilities-heading"
            className="text-sm font-semibold uppercase tracking-wider text-slate-500"
          >
            Research Capabilities
          </h2>
          <Link
            to="/new-research"
            className="inline-flex items-center gap-1 text-xs font-semibold text-indigo-600 hover:text-indigo-700"
          >
            Begin paper search
            <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
          </Link>
        </div>

        <div className="grid gap-4 sm:grid-cols-2">
          {FEATURES.map((feature) => {
            const Icon = feature.icon
            return (
              <div
                key={feature.title}
                className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm transition-colors hover:border-slate-300"
              >
                <div className="inline-flex h-10 w-10 items-center justify-center rounded-xl bg-indigo-50 text-indigo-600">
                  <Icon className="h-5 w-5" aria-hidden="true" />
                </div>
                <h3 className="mt-4 text-base font-semibold text-slate-900">
                  {feature.title}
                </h3>
                <p className="mt-1.5 text-sm leading-relaxed text-slate-600">
                  {feature.description}
                </p>
              </div>
            )
          })}
        </div>
      </section>
    </div>
  )
}
