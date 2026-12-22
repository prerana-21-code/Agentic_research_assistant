import { AlertTriangle, ExternalLink, FileText, ShieldAlert } from 'lucide-react'
import { formatDoiHref, normalizeDoiDisplay } from '../../utils/safety'

/**
 * Distinct badge separating full-text chunk coverage from abstract-only or insufficient coverage.
 */
export function CoverageBadge({ coverage, isAbstractOnly = false }) {
  const effective = isAbstractOnly && coverage !== 'insufficient' ? 'abstract_only' : coverage

  if (effective === 'full_text') {
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-0.5 text-[11px] font-medium text-emerald-700 ring-1 ring-inset ring-emerald-600/20">
        <FileText className="h-3 w-3" aria-hidden="true" />
        Full-text evidence
      </span>
    )
  }

  if (effective === 'abstract_only') {
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-amber-50 px-2.5 py-0.5 text-[11px] font-medium text-amber-800 ring-1 ring-inset ring-amber-600/20">
        <AlertTriangle className="h-3 w-3" aria-hidden="true" />
        Abstract-only evidence
      </span>
    )
  }

  return (
    <span className="inline-flex items-center gap-1 rounded-full bg-slate-100 px-2.5 py-0.5 text-[11px] font-medium text-slate-600 ring-1 ring-inset ring-slate-500/20">
      Insufficient evidence
    </span>
  )
}

function formatCitationPageLabel(cite) {
  if (cite?.page_start == null) return null
  if (cite.page_end != null && cite.page_end !== cite.page_start) {
    return `pp. ${cite.page_start}–${cite.page_end}`
  }
  return `p. ${cite.page_start}`
}

/**
 * Render traceable citation badges preserving source ID, page span, DOI link, and abstract-only status.
 */
export function SynthesisCitationBadges({ citations, sourceMap = null }) {
  if (!Array.isArray(citations) || citations.length === 0) {
    return (
      <span className="mt-1.5 inline-flex items-center gap-1 rounded-md bg-rose-50 px-2 py-0.5 text-[11px] font-medium text-rose-700 ring-1 ring-inset ring-rose-600/20">
        <ShieldAlert className="h-3 w-3" aria-hidden="true" />
        Unverified — missing source citation
      </span>
    )
  }

  return (
    <div className="mt-1.5 flex flex-wrap gap-1.5">
      {citations.map((cite, idx) => {
        const refMeta = sourceMap && cite?.source_id ? sourceMap.get(cite.source_id) : null
        const isAbstract = Boolean(
          cite?.is_abstract_only ||
            cite?.evidence_kind === 'abstract' ||
            String(cite?.source_id || '').endsWith('-ABS-1'),
        )
        const pageLabel = isAbstract
          ? 'Abstract Only'
          : formatCitationPageLabel(cite) || formatCitationPageLabel(refMeta)
        const doiValue = cite?.doi || refMeta?.doi
        const doiHref = formatDoiHref(doiValue)
        const titleHint = refMeta?.title
          ? `${refMeta.title}${doiValue ? ` · DOI: ${normalizeDoiDisplay(doiValue)}` : ''}`
          : doiValue
            ? `DOI: ${normalizeDoiDisplay(doiValue)}`
            : cite.source_id
        const labelText = pageLabel ? `${cite.source_id} · ${pageLabel}` : cite.source_id

        const badgeClass = isAbstract
          ? 'bg-amber-50 text-amber-800 ring-1 ring-inset ring-amber-600/20 hover:bg-amber-100'
          : 'bg-indigo-50 text-indigo-700 ring-1 ring-inset ring-indigo-600/15 hover:bg-indigo-100'

        if (doiHref) {
          return (
            <a
              key={`${cite.source_id}-${idx}`}
              href={doiHref}
              target="_blank"
              rel="noopener noreferrer"
              title={titleHint}
              className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[11px] font-medium transition-colors ${badgeClass}`}
            >
              <span>{labelText}</span>
              <ExternalLink className="h-2.5 w-2.5 opacity-70" aria-hidden="true" />
            </a>
          )
        }

        return (
          <span
            key={`${cite.source_id}-${idx}`}
            title={titleHint}
            className={`inline-flex items-center rounded-md px-2 py-0.5 text-[11px] font-medium ${badgeClass}`}
          >
            {labelText}
          </span>
        )
      })}
    </div>
  )
}

/**
 * List of grounded statements requiring traceable citations.
 */
export function GroundedStatementList({
  statements,
  sourceMap = null,
  emptyLabel = 'None reported.',
}) {
  if (!Array.isArray(statements) || statements.length === 0) {
    return <p className="text-xs italic text-slate-400">{emptyLabel}</p>
  }

  return (
    <ul className="space-y-2.5">
      {statements.map((item, idx) => (
        <li
          key={idx}
          className="rounded-xl border border-slate-200 bg-slate-50/70 px-3.5 py-2.5 text-sm text-slate-700"
        >
          <p className="leading-relaxed">{item?.statement}</p>
          <SynthesisCitationBadges citations={item?.citations} sourceMap={sourceMap} />
        </li>
      ))}
    </ul>
  )
}
