import { useState } from 'react'
import {
  AlertTriangle,
  BookOpen,
  Calendar,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Clock,
  ExternalLink,
  FileCheck2,
  FileWarning,
  Loader2,
  Trash2,
  Users,
  XCircle,
} from 'lucide-react'
import { getPaperSourceLabels } from '../../utils/formatters'
import { getPaperPdfAvailability, getPaperReadinessDisplay } from '../../utils/readiness'
import { formatDoiHref, normalizeDoiDisplay } from '../../utils/safety'

const ABSTRACT_PREVIEW_LIMIT = 260

const TONE_STYLES = {
  ready: {
    pill: 'bg-emerald-50 text-emerald-800 ring-1 ring-inset ring-emerald-600/20',
    Icon: CheckCircle2,
  },
  warning: {
    pill: 'bg-amber-50 text-amber-800 ring-1 ring-inset ring-amber-600/20',
    Icon: AlertTriangle,
  },
  error: {
    pill: 'bg-rose-50 text-rose-800 ring-1 ring-inset ring-rose-600/20',
    Icon: XCircle,
  },
  neutral: {
    pill: 'bg-slate-100 text-slate-700',
    Icon: Clock,
  },
}

export function SelectedPaperCard({
  projectPaper,
  documentStatus = null,
  indexItem = null,
  includeAbstractFallback = false,
  hasPreparationRun = false,
  isRemoving = false,
  removeError = '',
  onRemove,
  onViewDetails,
}) {
  const [abstractExpanded, setAbstractExpanded] = useState(false)

  const paper = projectPaper?.paper || {}
  const sourceLabels = getPaperSourceLabels(paper)
  const doiDisplay = normalizeDoiDisplay(paper.doi)
  const doiHref = formatDoiHref(paper.doi)
  const pdfInfo = getPaperPdfAvailability(paper)
  const readiness = getPaperReadinessDisplay(
    paper,
    documentStatus,
    indexItem,
    includeAbstractFallback,
  )

  const showReadinessBadge =
    hasPreparationRun ||
    documentStatus !== null ||
    readiness.code !== 'pending'

  const toneConfig = TONE_STYLES[readiness.tone] || TONE_STYLES.neutral
  const ReadinessIcon = toneConfig.Icon

  const abstractText = typeof paper.abstract === 'string' ? paper.abstract.trim() : ''
  const needsTruncation = abstractText.length > ABSTRACT_PREVIEW_LIMIT
  const shownAbstract =
    needsTruncation && !abstractExpanded
      ? `${abstractText.slice(0, ABSTRACT_PREVIEW_LIMIT).trimEnd()}...`
      : abstractText

  return (
    <article className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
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

            <span
              className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-medium ${
                pdfInfo.available
                  ? 'bg-emerald-50 text-emerald-700 ring-1 ring-inset ring-emerald-600/20'
                  : 'bg-slate-100 text-slate-600'
              }`}
            >
              {pdfInfo.available ? (
                <FileCheck2 className="h-3 w-3" aria-hidden="true" />
              ) : (
                <FileWarning className="h-3 w-3" aria-hidden="true" />
              )}
              {pdfInfo.label}
            </span>

            {showReadinessBadge ? (
              <span
                className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-medium ${toneConfig.pill}`}
              >
                <ReadinessIcon className="h-3 w-3" aria-hidden="true" />
                {readiness.label}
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

        <div className="flex shrink-0 items-center gap-2">
          <button
            type="button"
            disabled={isRemoving}
            onClick={() => onRemove(projectPaper.paper_id)}
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 transition-colors hover:border-rose-300 hover:bg-rose-50 hover:text-rose-700 disabled:cursor-not-allowed disabled:opacity-60"
          >
            {isRemoving ? (
              <>
                <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                Removing...
              </>
            ) : (
              <>
                <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                Remove
              </>
            )}
          </button>
        </div>
      </div>

      {showReadinessBadge && readiness.detail ? (
        <p className="mt-2.5 text-xs text-slate-600">{readiness.detail}</p>
      ) : null}

      <div className="mt-3 text-sm leading-relaxed text-slate-600">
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

      {removeError ? (
        <p
          className="mt-3 rounded-lg bg-rose-50 px-3 py-2 text-xs font-medium text-rose-700"
          role="alert"
        >
          {removeError}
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

          {pdfInfo.primaryPdfUrl ? (
            <a
              href={pdfInfo.primaryPdfUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 font-medium text-emerald-700 hover:text-emerald-800"
            >
              Open PDF
              <ExternalLink className="h-3 w-3" aria-hidden="true" />
            </a>
          ) : null}
        </div>

        <button
          type="button"
          onClick={() => onViewDetails(projectPaper)}
          className="font-medium text-indigo-600 hover:text-indigo-700"
        >
          View Details
        </button>
      </div>
    </article>
  )
}
