import { useState } from 'react'
import {
  BookOpen,
  Calendar,
  Check,
  ChevronDown,
  ChevronUp,
  ExternalLink,
  FileText,
  Loader2,
  Users,
} from 'lucide-react'
import { getPaperSourceLabels } from '../../utils/formatters'
import { formatDoiHref, normalizeDoiDisplay, toSafeHttpUrl } from '../../utils/safety'

const ABSTRACT_PREVIEW_LIMIT = 300

export function PaperResultCard({
  projectPaper,
  collectionMeta = null,
  isUpdating = false,
  selectionError = '',
  onToggleSelect,
  onViewDetails,
}) {
  const [abstractExpanded, setAbstractExpanded] = useState(false)

  const paper = projectPaper?.paper || {}
  const isSelected = Boolean(projectPaper?.is_selected)
  const sourceLabels = getPaperSourceLabels(paper)
  const doiDisplay = normalizeDoiDisplay(paper.doi)
  const doiHref = formatDoiHref(paper.doi)
  const pdfHref = toSafeHttpUrl(paper.pdf_url)
  const articleHref = toSafeHttpUrl(paper.url)

  const abstractText = typeof paper.abstract === 'string' ? paper.abstract.trim() : ''
  const needsTruncation = abstractText.length > ABSTRACT_PREVIEW_LIMIT
  const shownAbstract =
    needsTruncation && !abstractExpanded
      ? `${abstractText.slice(0, ABSTRACT_PREVIEW_LIMIT).trimEnd()}...`
      : abstractText

  return (
    <article
      className={`rounded-2xl border bg-white p-5 shadow-sm transition-colors ${
        isSelected
          ? 'border-indigo-300 ring-1 ring-indigo-500/20'
          : 'border-slate-200 hover:border-slate-300'
      }`}
    >
      <div className="flex flex-col gap-4 sm:flex-row sm:items-start sm:justify-between">
        <div className="min-w-0 flex-1 space-y-2.5">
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
              <span
                className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-medium ${
                  collectionMeta.newlyLinked || collectionMeta.newlyCreated
                    ? 'bg-indigo-50 text-indigo-700 ring-1 ring-inset ring-indigo-600/20'
                    : 'bg-slate-100 text-slate-600'
                }`}
              >
                {collectionMeta.newlyLinked || collectionMeta.newlyCreated
                  ? 'Newly collected'
                  : 'Already in workspace'}
              </span>
            ) : null}

            {collectionMeta?.potentialTitleDuplicatesCount > 0 ? (
              <span className="inline-flex items-center rounded-full bg-amber-50 px-2.5 py-0.5 text-xs font-medium text-amber-800 ring-1 ring-inset ring-amber-600/20">
                Similar title detected
              </span>
            ) : null}
          </div>

          <h3 className="text-base font-semibold leading-snug text-slate-900">
            {paper.title || 'Untitled paper'}
          </h3>

          <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 text-xs text-slate-600">
            {paper.authors ? (
              <span className="inline-flex items-center gap-1.5">
                <Users className="h-3.5 w-3.5 shrink-0 text-slate-400" aria-hidden="true" />
                <span className="line-clamp-1">{paper.authors}</span>
              </span>
            ) : null}

            <span className="inline-flex items-center gap-1.5">
              <Calendar className="h-3.5 w-3.5 shrink-0 text-slate-400" aria-hidden="true" />
              <span>{paper.publication_year ?? 'Year unavailable'}</span>
            </span>

            {paper.venue ? (
              <span className="inline-flex items-center gap-1.5">
                <BookOpen className="h-3.5 w-3.5 shrink-0 text-slate-400" aria-hidden="true" />
                <span className="line-clamp-1">{paper.venue}</span>
              </span>
            ) : null}
          </div>
        </div>

        <div className="flex shrink-0 items-center sm:pt-0.5">
          <button
            type="button"
            disabled={isUpdating}
            onClick={() => onToggleSelect(projectPaper.paper_id, !isSelected)}
            aria-pressed={isSelected}
            className={`inline-flex w-full items-center justify-center gap-2 rounded-xl border px-3.5 py-2 text-sm font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-60 sm:w-auto ${
              isSelected
                ? 'border-indigo-600 bg-indigo-600 text-white hover:bg-indigo-700'
                : 'border-slate-300 bg-white text-slate-700 hover:bg-slate-50'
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

      <div className="mt-3.5 text-sm leading-relaxed text-slate-600">
        {abstractText ? (
          <div>
            <p>{shownAbstract}</p>
            {needsTruncation ? (
              <button
                type="button"
                onClick={() => setAbstractExpanded((prev) => !prev)}
                className="mt-1 inline-flex items-center gap-1 text-xs font-medium text-indigo-600 hover:text-indigo-700"
              >
                {abstractExpanded ? (
                  <>
                    Show less
                    <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
                  </>
                ) : (
                  <>
                    Read full abstract
                    <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
                  </>
                )}
              </button>
            ) : null}
          </div>
        ) : (
          <p className="italic text-slate-400">Abstract unavailable from source.</p>
        )}
      </div>

      {selectionError ? (
        <p className="mt-3 rounded-lg bg-rose-50 px-3 py-2 text-xs font-medium text-rose-700" role="alert">
          {selectionError}
        </p>
      ) : null}

      <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-slate-100 pt-3 text-xs">
        <div className="flex flex-wrap items-center gap-3">
          {doiHref ? (
            <a
              href={doiHref}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 font-medium text-slate-700 hover:text-indigo-600"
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
              className="inline-flex items-center gap-1 font-medium text-emerald-700 hover:text-emerald-800"
            >
              <FileText className="h-3.5 w-3.5" aria-hidden="true" />
              Open PDF
              <ExternalLink className="h-3 w-3" aria-hidden="true" />
            </a>
          ) : null}

          {articleHref && articleHref !== doiHref && articleHref !== pdfHref ? (
            <a
              href={articleHref}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 font-medium text-slate-600 hover:text-indigo-600"
            >
              Source Link
              <ExternalLink className="h-3 w-3" aria-hidden="true" />
            </a>
          ) : null}
        </div>

        {onViewDetails ? (
          <button
            type="button"
            onClick={() => onViewDetails(projectPaper, collectionMeta)}
            className="font-medium text-indigo-600 hover:text-indigo-700"
          >
            View Details
          </button>
        ) : null}
      </div>
    </article>
  )
}
