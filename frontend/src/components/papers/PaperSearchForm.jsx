import { useEffect, useState } from 'react'
import { Check, Loader2, RotateCcw, Search } from 'lucide-react'
import { ErrorBanner } from '../common/StateViews'

const FIXED_SOURCES = ['openalex']

function buildFilterDefaults(projectYearFrom, projectYearTo, projectMaxPapers) {
  return {
    yearFrom: projectYearFrom != null ? String(projectYearFrom) : '',
    yearTo: projectYearTo != null ? String(projectYearTo) : '',
    maxPapers:
      projectMaxPapers != null &&
      Number.isInteger(projectMaxPapers) &&
      projectMaxPapers >= 1 &&
      projectMaxPapers <= 500
        ? String(projectMaxPapers)
        : '25',
  }
}

export function PaperSearchForm({
  project,
  initialOverride = null,
  resetNonce = 0,
  isCollecting = false,
  serverError = null,
  onSubmit,
}) {
  const projectId = project?.id
  const projectYearFrom = project?.year_from
  const projectYearTo = project?.year_to
  const projectMaxPapers = project?.max_papers

  const overrideKey = initialOverride?.key || ''
  const overrideQuery = initialOverride?.query || ''
  const overrideYearFrom = initialOverride?.yearFrom
  const overrideYearTo = initialOverride?.yearTo
  const overrideMaxPapers = initialOverride?.maxPapers

  const [formValues, setFormValues] = useState(() => ({
    query: overrideQuery || '',
    ...buildFilterDefaults(
      overrideYearFrom !== undefined ? overrideYearFrom : projectYearFrom,
      overrideYearTo !== undefined ? overrideYearTo : projectYearTo,
      overrideMaxPapers !== undefined ? overrideMaxPapers : projectMaxPapers,
    ),
  }))
  const [validationErrors, setValidationErrors] = useState({})

  useEffect(() => {
    setFormValues({
      query: '',
      ...buildFilterDefaults(projectYearFrom, projectYearTo, projectMaxPapers),
    })
    setValidationErrors({})
  }, [projectId, projectYearFrom, projectYearTo, projectMaxPapers, resetNonce])

  useEffect(() => {
    if (!overrideKey) return
    setFormValues({
      query: overrideQuery || '',
      ...buildFilterDefaults(
        overrideYearFrom !== undefined ? overrideYearFrom : projectYearFrom,
        overrideYearTo !== undefined ? overrideYearTo : projectYearTo,
        overrideMaxPapers !== undefined ? overrideMaxPapers : projectMaxPapers,
      ),
    })
    setValidationErrors({})
  }, [
    overrideKey,
    overrideQuery,
    overrideYearFrom,
    overrideYearTo,
    overrideMaxPapers,
    projectYearFrom,
    projectYearTo,
    projectMaxPapers,
  ])

  const handleResetFilters = () => {
    setFormValues({
      query: '',
      ...buildFilterDefaults(projectYearFrom, projectYearTo, projectMaxPapers),
    })
    setValidationErrors({})
  }

  const validate = () => {
    const errors = {}
    const trimmedQuery = formValues.query.trim()
    if (!trimmedQuery) {
      errors.query = 'Enter a research topic before searching.'
    } else if (trimmedQuery.length > 300) {
      errors.query = 'Research topic must be 300 characters or fewer.'
    }

    let parsedYearFrom = null
    if (formValues.yearFrom.trim() !== '') {
      parsedYearFrom = Number(formValues.yearFrom)
      if (!Number.isInteger(parsedYearFrom) || parsedYearFrom < 1800 || parsedYearFrom > 2100) {
        errors.yearFrom = 'Enter a valid year between 1800 and 2100.'
      }
    }

    let parsedYearTo = null
    if (formValues.yearTo.trim() !== '') {
      parsedYearTo = Number(formValues.yearTo)
      if (!Number.isInteger(parsedYearTo) || parsedYearTo < 1800 || parsedYearTo > 2100) {
        errors.yearTo = 'Enter a valid year between 1800 and 2100.'
      }
    }

    if (
      parsedYearFrom != null &&
      parsedYearTo != null &&
      !errors.yearFrom &&
      !errors.yearTo &&
      parsedYearFrom > parsedYearTo
    ) {
      errors.yearTo = 'End year must be greater than or equal to start year.'
    }

    const parsedMaxPapers = Number(formValues.maxPapers)
    if (
      formValues.maxPapers.trim() === '' ||
      !Number.isInteger(parsedMaxPapers) ||
      parsedMaxPapers < 1 ||
      parsedMaxPapers > 500
    ) {
      errors.maxPapers = 'Enter a whole number between 1 and 500.'
    }

    return {
      errors,
      payload: {
        query: trimmedQuery,
        sources: FIXED_SOURCES,
        year_from: parsedYearFrom,
        year_to: parsedYearTo,
        max_papers_per_source: parsedMaxPapers,
      },
    }
  }

  const handleFormSubmit = (event) => {
    event.preventDefault()
    if (isCollecting) return

    const { errors, payload } = validate()
    if (Object.keys(errors).length > 0) {
      setValidationErrors(errors)
      return
    }
    setValidationErrors({})
    onSubmit(payload)
  }

  return (
    <form
      onSubmit={handleFormSubmit}
      noValidate
      className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm sm:p-6"
    >
      <div className="space-y-5">
        <div>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <label
              htmlFor="discover-topic"
              className="block text-sm font-medium text-slate-800"
            >
              Research Topic
            </label>
            <button
              type="button"
              onClick={handleResetFilters}
              disabled={isCollecting}
              className="inline-flex items-center gap-1 text-xs font-medium text-slate-500 hover:text-indigo-600 disabled:opacity-50"
            >
              <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
              Reset search filters
            </button>
          </div>
          <input
            id="discover-topic"
            type="text"
            value={formValues.query}
            onChange={(e) => {
              setFormValues((prev) => ({ ...prev, query: e.target.value }))
              setValidationErrors((prev) => ({ ...prev, query: undefined }))
            }}
            disabled={isCollecting}
            placeholder="e.g., Retrieval-augmented generation, neural machine translation, solar desalination"
            className={`mt-1.5 w-full rounded-xl border bg-slate-50/60 px-4 py-2.5 text-sm text-slate-900 placeholder:text-slate-400 focus:bg-white focus:outline-none focus:ring-2 ${
              validationErrors.query
                ? 'border-rose-300 focus:border-rose-500 focus:ring-rose-500/20'
                : 'border-slate-300 focus:border-indigo-500 focus:ring-indigo-500/20'
            }`}
          />
          {validationErrors.query ? (
            <p className="mt-1.5 text-xs text-rose-600">{validationErrors.query}</p>
          ) : null}
        </div>

        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div>
            <label
              htmlFor="discover-year-from"
              className="block text-xs font-medium text-slate-700"
            >
              Publication Year From
            </label>
            <input
              id="discover-year-from"
              type="number"
              min={1800}
              max={2100}
              value={formValues.yearFrom}
              onChange={(e) => {
                setFormValues((prev) => ({ ...prev, yearFrom: e.target.value }))
                setValidationErrors((prev) => ({
                  ...prev,
                  yearFrom: undefined,
                  yearTo: undefined,
                }))
              }}
              disabled={isCollecting}
              placeholder="e.g., 2020"
              className={`mt-1.5 w-full rounded-xl border px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none focus:ring-2 ${
                validationErrors.yearFrom
                  ? 'border-rose-300 focus:border-rose-500 focus:ring-rose-500/20'
                  : 'border-slate-300 focus:border-indigo-500 focus:ring-indigo-500/20'
              }`}
            />
            {validationErrors.yearFrom ? (
              <p className="mt-1 text-xs text-rose-600">{validationErrors.yearFrom}</p>
            ) : null}
          </div>

          <div>
            <label
              htmlFor="discover-year-to"
              className="block text-xs font-medium text-slate-700"
            >
              Publication Year To
            </label>
            <input
              id="discover-year-to"
              type="number"
              min={1800}
              max={2100}
              value={formValues.yearTo}
              onChange={(e) => {
                setFormValues((prev) => ({ ...prev, yearTo: e.target.value }))
                setValidationErrors((prev) => ({
                  ...prev,
                  yearFrom: undefined,
                  yearTo: undefined,
                }))
              }}
              disabled={isCollecting}
              placeholder="e.g., 2026"
              className={`mt-1.5 w-full rounded-xl border px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none focus:ring-2 ${
                validationErrors.yearTo
                  ? 'border-rose-300 focus:border-rose-500 focus:ring-rose-500/20'
                  : 'border-slate-300 focus:border-indigo-500 focus:ring-indigo-500/20'
              }`}
            />
            {validationErrors.yearTo ? (
              <p className="mt-1 text-xs text-rose-600">{validationErrors.yearTo}</p>
            ) : null}
          </div>

          <div>
            <label
              htmlFor="discover-max-papers"
              className="block text-xs font-medium text-slate-700"
            >
              Maximum Papers
            </label>
            <input
              id="discover-max-papers"
              type="number"
              min={1}
              max={500}
              value={formValues.maxPapers}
              onChange={(e) => {
                setFormValues((prev) => ({ ...prev, maxPapers: e.target.value }))
                setValidationErrors((prev) => ({ ...prev, maxPapers: undefined }))
              }}
              disabled={isCollecting}
              className={`mt-1.5 w-full rounded-xl border px-3 py-2 text-sm text-slate-900 focus:outline-none focus:ring-2 ${
                validationErrors.maxPapers
                  ? 'border-rose-300 focus:border-rose-500 focus:ring-rose-500/20'
                  : 'border-slate-300 focus:border-indigo-500 focus:ring-indigo-500/20'
              }`}
            />
            {validationErrors.maxPapers ? (
              <p className="mt-1 text-xs text-rose-600">{validationErrors.maxPapers}</p>
            ) : (
              <p className="mt-1 text-xs text-slate-500">Maximum results (1–500)</p>
            )}
          </div>

          <div>
            <span className="block text-xs font-medium text-slate-700">Academic Source</span>
            <div className="mt-1.5 flex items-center gap-2 rounded-xl border border-indigo-200 bg-indigo-50/70 px-3 py-2 text-sm text-indigo-900">
              <span className="inline-flex h-4 w-4 items-center justify-center rounded bg-indigo-600 text-white">
                <Check className="h-3 w-3" aria-hidden="true" />
              </span>
              <span className="font-medium">OpenAlex</span>
            </div>
            <p className="mt-1 text-xs text-slate-500">Default academic literature source</p>
          </div>
        </div>

        {serverError ? (
          <ErrorBanner error={serverError} title="Paper search could not be completed" />
        ) : null}

        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-100 pt-4">
          <p className="text-xs text-slate-500">
            Matching papers are saved automatically for selection and review.
          </p>
          <button
            type="submit"
            disabled={isCollecting}
            className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white shadow-sm transition-colors hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-60 sm:w-auto"
          >
            {isCollecting ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                Searching OpenAlex...
              </>
            ) : (
              <>
                <Search className="h-4 w-4" aria-hidden="true" />
                Search Academic Papers
              </>
            )}
          </button>
        </div>
      </div>
    </form>
  )
}
