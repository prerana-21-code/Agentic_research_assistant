import { BookOpen, Calendar, Check, ExternalLink, FileText, Loader2, Users, X } from 'lucide-react'
import { getPaperSourceLabels } from '../../utils/formatters'
import { formatDoiHref, normalizeDoiDisplay, toSafeHttpUrl } from '../../utils/safety'

export function PaperDetailModal({
  open,
  projectPaper,
  collectionMeta = null,
  isUpdating = false,
  onToggleSelect,
  onClose,
}) {
  if (!open || !projectPaper) return null

  const paper = projectPaper.paper || {}
  const isSelected = Boolean(projectPaper.is_selected)
  const sourceLabels = getPaperSourceLabels(paper)
  const doiDisplay = normalizeDoiDisplay(paper.doi)
  const doiHref = formatDoiHref(paper.doi)
  const pdfHref = toSafeHttpUrl(paper.pdf_url)
  const articleHref = toSafeHttpUrl(paper.url)

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="paper-detail-title"
    >
      <div className="flex max-h-[90vh] w-full max-w-2xl flex-col overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-xl">
        <div className="flex items-start justify-between gap-4 border-b border-slate-200 px-6 py-4">
          <div className="space-y-1">
            <div className="flex flex-wrap items-center gap-2">
              {sourceLabels.map((label) => (
                <span
                  key={label}
                  className="inline-flex items-center rounded-full bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-slate-700"
                >
                  {label}
                </span>
              ))}
              {paper.is_open_access ? (
                <span className="inline-flex items-center rounded-full bg-emerald-50 px-2.5 py-0.5 text-xs font-medium text-emerald-700 ring-1 ring-inset ring-emerald-600/20">
                  Open Access
                </span>
              ) : null}
              {collectionMeta ? (
                <span className="inline-flex items-center rounded-full bg-indigo-50 px-2.5 py-0.5 text-xs font-medium text-indigo-700">
                  {collectionMeta.newlyLinked || collectionMeta.newlyCreated
                    ? 'Newly collected'
                    : 'Already in workspace'}
                </span>
              ) : null}
            </div>
            <h2
              id="paper-detail-title"
              className="text-lg font-semibold leading-snug text-slate-900"
            >
              {paper.title || 'Untitled paper'}
            </h2>
          </div>

          <button
            type="button"
            onClick={onClose}
            aria-label="Close paper details"
            className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 hover:text-slate-600"
          >
            <X className="h-5 w-5" aria-hidden="true" />
          </button>
        </div>

        <div className="space-y-5 overflow-y-auto px-6 py-5 text-sm text-slate-700">
          <div className="grid gap-3 rounded-xl bg-slate-50 p-4 sm:grid-cols-2">
            <div className="flex items-start gap-2">
              <Users className="mt-0.5 h-4 w-4 shrink-0 text-slate-400" aria-hidden="true" />
              <div>
                <p className="text-xs font-medium uppercase tracking-wide text-slate-500">
                  Authors
                </p>
                <p className="mt-0.5 text-slate-800">{paper.authors || 'Not listed'}</p>
              </div>
            </div>

            <div className="flex items-start gap-2">
              <Calendar className="mt-0.5 h-4 w-4 shrink-0 text-slate-400" aria-hidden="true" />
              <div>
                <p className="text-xs font-medium uppercase tracking-wide text-slate-500">
                  Publication Year
                </p>
                <p className="mt-0.5 text-slate-800">
                  {paper.publication_year ?? 'Year unavailable'}
                </p>
              </div>
            </div>

            {paper.venue ? (
              <div className="flex items-start gap-2 sm:col-span-2">
                <BookOpen className="mt-0.5 h-4 w-4 shrink-0 text-slate-400" aria-hidden="true" />
                <div>
                  <p className="text-xs font-medium uppercase tracking-wide text-slate-500">
                    Publication Venue
                  </p>
                  <p className="mt-0.5 text-slate-800">{paper.venue}</p>
                </div>
              </div>
            ) : null}
          </div>

          <div>
            <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              Abstract
            </h3>
            {paper.abstract ? (
              <p className="mt-2 whitespace-pre-line leading-relaxed text-slate-700">
                {paper.abstract}
              </p>
            ) : (
              <p className="mt-2 italic text-slate-400">Abstract unavailable from source.</p>
            )}
          </div>

          {doiHref || pdfHref || articleHref ? (
            <div>
              <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                External Links
              </h3>
              <div className="mt-2 flex flex-wrap gap-3">
                {doiHref ? (
                  <a
                    href={doiHref}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
                  >
                    DOI: {doiDisplay}
                    <ExternalLink className="h-3.5 w-3.5" aria-hidden="true" />
                  </a>
                ) : null}

                {pdfHref ? (
                  <a
                    href={pdfHref}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-200 bg-emerald-50 px-3 py-1.5 text-xs font-medium text-emerald-700 hover:bg-emerald-100"
                  >
                    <FileText className="h-3.5 w-3.5" aria-hidden="true" />
                    Open PDF
                    <ExternalLink className="h-3.5 w-3.5" aria-hidden="true" />
                  </a>
                ) : null}

                {articleHref ? (
                  <a
                    href={articleHref}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
                  >
                    Publisher / Source Page
                    <ExternalLink className="h-3.5 w-3.5" aria-hidden="true" />
                  </a>
                ) : null}
              </div>
            </div>
          ) : null}
        </div>

        <div className="flex flex-wrap items-center justify-end gap-2.5 border-t border-slate-200 bg-slate-50 px-6 py-3.5">
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 hover:bg-slate-100"
          >
            Close
          </button>
          <button
            type="button"
            disabled={isUpdating}
            onClick={() => onToggleSelect(projectPaper.paper_id, !isSelected)}
            className={`inline-flex items-center gap-2 rounded-lg px-4 py-2 text-sm font-medium transition-colors disabled:opacity-60 ${
              isSelected
                ? 'bg-indigo-600 text-white hover:bg-indigo-700'
                : 'border border-indigo-600 bg-white text-indigo-600 hover:bg-indigo-50'
            }`}
          >
            {isUpdating ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                Saving...
              </>
            ) : isSelected ? (
              <>
                <Check className="h-4 w-4" aria-hidden="true" />
                Selected
              </>
            ) : (
              'Select Paper'
            )}
          </button>
        </div>
      </div>
    </div>
  )
}
