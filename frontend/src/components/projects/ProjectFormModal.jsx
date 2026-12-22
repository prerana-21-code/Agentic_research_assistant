import { useEffect, useState } from 'react'
import { X } from 'lucide-react'
import { ErrorBanner } from '../common/StateViews'

const AVAILABLE_SOURCES = [
  { id: 'openalex', label: 'OpenAlex' },
  { id: 'semantic_scholar', label: 'Semantic Scholar' },
]

function buildInitialState(project) {
  if (!project) {
    return {
      name: '',
      research_topic: '',
      description: '',
      subject_area: '',
      author_name: '',
      year_from: '',
      year_to: '',
      preferred_sources: ['openalex', 'semantic_scholar'],
      max_papers: '25',
    }
  }
  return {
    name: project.name || '',
    research_topic: project.research_topic || '',
    description: project.description || '',
    subject_area: project.subject_area || '',
    author_name: project.author_name || '',
    year_from: project.year_from != null ? String(project.year_from) : '',
    year_to: project.year_to != null ? String(project.year_to) : '',
    preferred_sources:
      Array.isArray(project.preferred_sources) && project.preferred_sources.length > 0
        ? project.preferred_sources
        : ['openalex', 'semantic_scholar'],
    max_papers: project.max_papers != null ? String(project.max_papers) : '25',
  }
}

export function ProjectFormModal({
  open,
  mode = 'create',
  initialProject = null,
  loading = false,
  error = null,
  onSubmit,
  onClose,
}) {
  const [form, setForm] = useState(() => buildInitialState(initialProject))
  const [localError, setLocalError] = useState(null)

  useEffect(() => {
    if (open) {
      setForm(buildInitialState(initialProject))
      setLocalError(null)
    }
  }, [open, initialProject])

  if (!open) return null

  const toggleSource = (sourceId) => {
    setForm((prev) => {
      const exists = prev.preferred_sources.includes(sourceId)
      const next = exists
        ? prev.preferred_sources.filter((s) => s !== sourceId)
        : [...prev.preferred_sources, sourceId]
      return { ...prev, preferred_sources: next }
    })
  }

  const handleSubmit = (event) => {
    event.preventDefault()
    setLocalError(null)

    const trimmedName = form.name.trim()
    const trimmedTopic = form.research_topic.trim()
    if (!trimmedName) {
      setLocalError('Project name is required.')
      return
    }
    if (!trimmedTopic) {
      setLocalError('Research topic is required.')
      return
    }
    if (form.preferred_sources.length === 0) {
      setLocalError('Select at least one academic source.')
      return
    }

    const parsedYearFrom = form.year_from.trim() ? Number(form.year_from.trim()) : null
    const parsedYearTo = form.year_to.trim() ? Number(form.year_to.trim()) : null
    if (
      parsedYearFrom !== null &&
      (!Number.isInteger(parsedYearFrom) || parsedYearFrom < 1800 || parsedYearFrom > 2100)
    ) {
      setLocalError('Year from must be an integer between 1800 and 2100.')
      return
    }
    if (
      parsedYearTo !== null &&
      (!Number.isInteger(parsedYearTo) || parsedYearTo < 1800 || parsedYearTo > 2100)
    ) {
      setLocalError('Year to must be an integer between 1800 and 2100.')
      return
    }
    if (parsedYearFrom !== null && parsedYearTo !== null && parsedYearFrom > parsedYearTo) {
      setLocalError('Start year must be less than or equal to end year.')
      return
    }

    const parsedMaxPapers = Number(form.max_papers)
    if (!Number.isInteger(parsedMaxPapers) || parsedMaxPapers < 1 || parsedMaxPapers > 500) {
      setLocalError('Max papers must be an integer between 1 and 500.')
      return
    }

    const payload = {
      name: trimmedName,
      research_topic: trimmedTopic,
      description: form.description.trim() || null,
      subject_area: form.subject_area.trim() || null,
      author_name: form.author_name.trim() || null,
      year_from: parsedYearFrom,
      year_to: parsedYearTo,
      preferred_sources: form.preferred_sources,
      max_papers: parsedMaxPapers,
    }

    onSubmit(payload)
  }

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center overflow-y-auto bg-slate-900/50 p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="project-form-title"
    >
      <div className="w-full max-w-2xl rounded-2xl border border-slate-200 bg-white shadow-xl">
        <div className="flex items-center justify-between border-b border-slate-200 px-6 py-4">
          <div>
            <h2 id="project-form-title" className="text-lg font-semibold text-slate-900">
              {mode === 'edit' ? 'Edit Research Project' : 'Create Research Project'}
            </h2>
            <p className="mt-0.5 text-xs text-slate-500">
              Configure topic, optional author attribution, year filters, and preferred academic APIs.
            </p>
          </div>
          <button
            type="button"
            disabled={loading}
            onClick={onClose}
            aria-label="Close modal"
            className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-100"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4 px-6 py-5">
          {localError ? <ErrorBanner error={localError} title="Validation error" /> : null}
          {error ? <ErrorBanner error={error} title="Unable to save project" /> : null}

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div className="sm:col-span-2">
              <label htmlFor="project-name" className="block text-sm font-medium text-slate-700">
                Project Name <span className="text-rose-600">*</span>
              </label>
              <input
                id="project-name"
                type="text"
                required
                maxLength={200}
                value={form.name}
                onChange={(e) => setForm((f) => ({ ...f, name: e.target.value }))}
                placeholder="e.g., Hybrid RAG Evaluation Study"
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 focus:border-indigo-500 focus:outline-none"
              />
            </div>

            <div className="sm:col-span-2">
              <label htmlFor="project-topic" className="block text-sm font-medium text-slate-700">
                Research Topic <span className="text-rose-600">*</span>
              </label>
              <input
                id="project-topic"
                type="text"
                required
                maxLength={500}
                value={form.research_topic}
                onChange={(e) => setForm((f) => ({ ...f, research_topic: e.target.value }))}
                placeholder="e.g., Reciprocal Rank Fusion in academic literature retrieval"
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 focus:border-indigo-500 focus:outline-none"
              />
            </div>

            <div className="sm:col-span-2">
              <label htmlFor="project-description" className="block text-sm font-medium text-slate-700">
                Description
              </label>
              <textarea
                id="project-description"
                rows={3}
                value={form.description}
                onChange={(e) => setForm((f) => ({ ...f, description: e.target.value }))}
                placeholder="Scope notes, research questions, or inclusion criteria..."
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 focus:border-indigo-500 focus:outline-none"
              />
            </div>

            <div>
              <label htmlFor="project-subject" className="block text-sm font-medium text-slate-700">
                Subject Area
              </label>
              <input
                id="project-subject"
                type="text"
                maxLength={150}
                value={form.subject_area}
                onChange={(e) => setForm((f) => ({ ...f, subject_area: e.target.value }))}
                placeholder="e.g., Information Retrieval / NLP"
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 focus:border-indigo-500 focus:outline-none"
              />
            </div>

            <div>
              <label htmlFor="project-author" className="block text-sm font-medium text-slate-700">
                Report Author (Optional)
              </label>
              <input
                id="project-author"
                type="text"
                maxLength={150}
                value={form.author_name}
                onChange={(e) => setForm((f) => ({ ...f, author_name: e.target.value }))}
                placeholder="Optional researcher / author name"
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 focus:border-indigo-500 focus:outline-none"
              />
            </div>

            <div>
              <label htmlFor="project-year-from" className="block text-sm font-medium text-slate-700">
                Year From
              </label>
              <input
                id="project-year-from"
                type="number"
                min={1800}
                max={2100}
                value={form.year_from}
                onChange={(e) => setForm((f) => ({ ...f, year_from: e.target.value }))}
                placeholder="2018"
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 focus:border-indigo-500 focus:outline-none"
              />
            </div>

            <div>
              <label htmlFor="project-year-to" className="block text-sm font-medium text-slate-700">
                Year To
              </label>
              <input
                id="project-year-to"
                type="number"
                min={1800}
                max={2100}
                value={form.year_to}
                onChange={(e) => setForm((f) => ({ ...f, year_to: e.target.value }))}
                placeholder="2026"
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 focus:border-indigo-500 focus:outline-none"
              />
            </div>

            <div>
              <span className="block text-sm font-medium text-slate-700">Preferred Sources</span>
              <div className="mt-2 flex flex-wrap gap-3">
                {AVAILABLE_SOURCES.map((source) => (
                  <label
                    key={source.id}
                    className="inline-flex cursor-pointer items-center gap-2 rounded-lg border border-slate-200 px-3 py-1.5 text-sm text-slate-700 hover:bg-slate-50"
                  >
                    <input
                      type="checkbox"
                      checked={form.preferred_sources.includes(source.id)}
                      onChange={() => toggleSource(source.id)}
                      className="h-4 w-4 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
                    />
                    <span>{source.label}</span>
                  </label>
                ))}
              </div>
            </div>

            <div>
              <label htmlFor="project-max-papers" className="block text-sm font-medium text-slate-700">
                Max Papers Per Collection
              </label>
              <input
                id="project-max-papers"
                type="number"
                min={1}
                max={500}
                required
                value={form.max_papers}
                onChange={(e) => setForm((f) => ({ ...f, max_papers: e.target.value }))}
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 focus:border-indigo-500 focus:outline-none"
              />
            </div>
          </div>

          <div className="flex justify-end gap-2.5 border-t border-slate-200 pt-4">
            <button
              type="button"
              disabled={loading}
              onClick={onClose}
              className="rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-60"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={loading}
              className="rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white shadow-sm hover:bg-indigo-700 disabled:opacity-60"
            >
              {loading
                ? 'Saving...'
                : mode === 'edit'
                  ? 'Save Changes'
                  : 'Create Project'}
            </button>
          </div>
        </form>
      </div>
    </div>
  )
}
