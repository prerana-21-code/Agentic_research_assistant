import {
  AlertTriangle,
  BookOpen,
  ExternalLink,
  FileText,
  FlaskConical,
  Lightbulb,
  ShieldCheck,
  Sparkles,
} from 'lucide-react'
import { formatDoiHref, normalizeDoiDisplay, toSafeHttpUrl } from '../../utils/safety'
import {
  CoverageBadge,
  GroundedStatementList,
  SynthesisCitationBadges,
} from './SynthesisCitations'

function formatAuthorsList(authors) {
  if (!Array.isArray(authors) || authors.length === 0) return 'Authors unavailable'
  if (authors.length <= 4) return authors.join(', ')
  return `${authors.slice(0, 4).join(', ')} et al.`
}

function AgreementBadge({ level }) {
  const styles = {
    consistent: 'bg-emerald-50 text-emerald-700 ring-emerald-600/20',
    mixed: 'bg-amber-50 text-amber-800 ring-amber-600/20',
    conflicting: 'bg-rose-50 text-rose-700 ring-rose-600/20',
    single_paper: 'bg-slate-100 text-slate-700 ring-slate-500/20',
  }
  const labels = {
    consistent: 'Consistent',
    mixed: 'Mixed',
    conflicting: 'Conflicting',
    single_paper: 'Single Paper',
  }
  return (
    <span
      className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-[11px] font-medium ring-1 ring-inset ${
        styles[level] || 'bg-slate-100 text-slate-700 ring-slate-500/20'
      }`}
    >
      {labels[level] || level}
    </span>
  )
}

export function ExecutiveSummarySection({
  researchGoal,
  executiveSummary,
  retrievalStats,
  citationAudit,
}) {
  return (
    <section
      aria-labelledby="section-executive-summary"
      className="space-y-4 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm sm:p-6"
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 id="section-executive-summary" className="text-base font-semibold text-slate-900">
            1. Executive Summary
          </h2>
          {researchGoal ? (
            <p className="mt-1 text-xs text-slate-500">
              Research objective: <span className="font-medium text-slate-700">{researchGoal}</span>
            </p>
          ) : null}
        </div>

        {retrievalStats ? (
          <div className="flex flex-wrap gap-1.5 text-[11px] font-medium">
            <span className="rounded-full bg-emerald-50 px-2.5 py-0.5 text-emerald-700 ring-1 ring-inset ring-emerald-600/20">
              {retrievalStats.chunked_paper_count ?? 0} Full-text
            </span>
            {(retrievalStats.abstract_fallback_paper_count ?? 0) > 0 ? (
              <span className="rounded-full bg-amber-50 px-2.5 py-0.5 text-amber-800 ring-1 ring-inset ring-amber-600/20">
                {retrievalStats.abstract_fallback_paper_count} Abstract-only
              </span>
            ) : null}
            {(retrievalStats.insufficient_paper_count ?? 0) > 0 ? (
              <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-slate-600 ring-1 ring-inset ring-slate-500/20">
                {retrievalStats.insufficient_paper_count} Insufficient
              </span>
            ) : null}
          </div>
        ) : null}
      </div>

      <p className="whitespace-pre-line text-sm leading-relaxed text-slate-700">
        {executiveSummary || 'No executive summary returned.'}
      </p>

      {citationAudit ? (
        <div className="flex flex-wrap items-center gap-2 rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-xs text-slate-600">
          <ShieldCheck className="h-4 w-4 shrink-0 text-indigo-600" aria-hidden="true" />
          <span>
            {citationAudit.citations_grounded && citationAudit.all_citations_valid
              ? `All ${citationAudit.cited_source_ids?.length || 0} cited source references matched retrieved project evidence.`
              : 'Deterministic citation audit flagged unverified or missing source references; ungrounded claims were excluded.'}{' '}
            <span className="text-slate-500">
              (Provenance check verifies source-ID ownership and DB metadata, not automatic semantic entailment.)
            </span>
          </span>
        </div>
      ) : null}
    </section>
  )
}

export function PaperAnalysesSection({ paperAnalyses, sourceMap }) {
  return (
    <section aria-labelledby="section-paper-analyses" className="space-y-4">
      <div className="px-1">
        <h2 id="section-paper-analyses" className="text-base font-semibold text-slate-900">
          2. Individual Paper Analyses
        </h2>
        <p className="mt-0.5 text-xs text-slate-500">
          Bibliographic fields (title, authors, year, venue, DOI) are populated directly from verified workspace records.
        </p>
      </div>

      {!Array.isArray(paperAnalyses) || paperAnalyses.length === 0 ? (
        <div className="rounded-2xl border border-slate-200 bg-white p-6 text-sm text-slate-500 shadow-sm">
          No individual paper analyses were returned.
        </div>
      ) : (
        <div className="space-y-4">
          {paperAnalyses.map((paper) => {
            const doiHref = formatDoiHref(paper.doi)
            const safeUrl = toSafeHttpUrl(paper.url)
            return (
              <article
                key={paper.paper_id}
                className="space-y-4 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm sm:p-6"
              >
                <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-100 pb-4">
                  <div className="space-y-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <CoverageBadge
                        coverage={paper.evidence_coverage}
                        isAbstractOnly={paper.is_abstract_only}
                      />
                      {paper.publication_year ? (
                        <span className="text-xs font-medium text-slate-500">
                          {paper.publication_year}
                        </span>
                      ) : null}
                      {paper.venue ? (
                        <span className="text-xs text-slate-500">· {paper.venue}</span>
                      ) : null}
                    </div>
                    <h3 className="text-base font-semibold text-slate-900">{paper.title}</h3>
                    <p className="text-xs text-slate-600">{formatAuthorsList(paper.authors)}</p>
                  </div>

                  <div className="flex flex-wrap items-center gap-2 text-xs">
                    {doiHref ? (
                      <a
                        href={doiHref}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1 font-medium text-indigo-700 hover:bg-indigo-50"
                      >
                        DOI: {normalizeDoiDisplay(paper.doi)}
                        <ExternalLink className="h-3 w-3" aria-hidden="true" />
                      </a>
                    ) : null}
                    {safeUrl ? (
                      <a
                        href={safeUrl}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1 font-medium text-slate-700 hover:bg-slate-50"
                      >
                        Source Link
                        <ExternalLink className="h-3 w-3" aria-hidden="true" />
                      </a>
                    ) : null}
                  </div>
                </div>

                {paper.is_abstract_only || paper.evidence_coverage === 'abstract_only' ? (
                  <div className="rounded-xl border border-amber-200 bg-amber-50/70 px-3.5 py-2 text-xs text-amber-900">
                    Analyzed from abstract fallback only (no full-text PDF sections were available).
                  </div>
                ) : null}

                <div className="grid gap-4 sm:grid-cols-2">
                  <div>
                    <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                      Objective / Focus
                    </h4>
                    <p className="mt-1 text-sm leading-relaxed text-slate-700">
                      {paper.objective_or_focus}
                    </p>
                  </div>
                  <div>
                    <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                      Methodology Summary
                    </h4>
                    <p className="mt-1 text-sm leading-relaxed text-slate-700">
                      {paper.methodology_summary}
                    </p>
                    {paper.datasets_and_domain ? (
                      <p className="mt-1.5 text-xs text-slate-500">
                        <span className="font-medium text-slate-700">Datasets & Domain:</span>{' '}
                        {paper.datasets_and_domain}
                      </p>
                    ) : null}
                  </div>
                </div>

                <div className="grid gap-4 pt-1 lg:grid-cols-2">
                  <div>
                    <h4 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
                      Key Findings
                    </h4>
                    <GroundedStatementList
                      statements={paper.key_findings}
                      sourceMap={sourceMap}
                      emptyLabel="No grounded key findings extracted."
                    />
                  </div>
                  <div>
                    <h4 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
                      Author-Reported Limitations
                    </h4>
                    <GroundedStatementList
                      statements={paper.author_reported_limitations}
                      sourceMap={sourceMap}
                      emptyLabel="No explicit author-reported limitations cited in retrieved excerpts."
                    />
                  </div>
                </div>
              </article>
            )
          })}
        </div>
      )}
    </section>
  )
}

export function MethodologyComparisonSection({ methodologyComparison, sourceMap }) {
  if (!methodologyComparison) return null
  const rows = Array.isArray(methodologyComparison.comparison_rows)
    ? methodologyComparison.comparison_rows
    : []

  return (
    <section
      aria-labelledby="section-methodology-comparison"
      className="space-y-5 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm sm:p-6"
    >
      <div>
        <h2 id="section-methodology-comparison" className="text-base font-semibold text-slate-900">
          3. Methodology Comparison
        </h2>
        <p className="mt-1.5 text-sm leading-relaxed text-slate-700">
          {methodologyComparison.overview}
        </p>
      </div>

      {rows.length > 0 ? (
        <div className="overflow-x-auto rounded-xl border border-slate-200">
          <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
            <thead className="bg-slate-50 font-semibold text-slate-700">
              <tr>
                <th className="px-4 py-3">Paper</th>
                <th className="px-4 py-3">Approach / Method</th>
                <th className="px-4 py-3">Datasets / Domain</th>
                <th className="px-4 py-3">Metrics</th>
                <th className="px-4 py-3">Strengths</th>
                <th className="px-4 py-3">Limitations</th>
                <th className="px-4 py-3">Evidence</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 bg-white align-top text-slate-700">
              {rows.map((row) => (
                <tr key={row.paper_id}>
                  <td className="min-w-[180px] px-4 py-3">
                    <p className="font-semibold text-slate-900">{row.paper_title}</p>
                    <p className="mt-0.5 text-[11px] text-slate-500">
                      {row.publication_year ? `${row.publication_year} · ` : ''}
                      {formatAuthorsList(row.paper_authors)}
                    </p>
                    <div className="mt-1.5">
                      <CoverageBadge
                        coverage={row.evidence_coverage}
                        isAbstractOnly={row.is_abstract_only}
                      />
                    </div>
                  </td>
                  <td className="min-w-[160px] px-4 py-3 leading-relaxed">
                    {row.approach_or_method}
                  </td>
                  <td className="min-w-[130px] px-4 py-3 leading-relaxed">
                    {row.datasets_or_domain || (
                      <span className="italic text-slate-400">Not specified</span>
                    )}
                  </td>
                  <td className="min-w-[120px] px-4 py-3 leading-relaxed">
                    {row.evaluation_metrics || (
                      <span className="italic text-slate-400">Not reported</span>
                    )}
                  </td>
                  <td className="min-w-[150px] px-4 py-3 leading-relaxed">{row.key_strengths}</td>
                  <td className="min-w-[150px] px-4 py-3 leading-relaxed">
                    {row.methodological_limitations}
                  </td>
                  <td className="min-w-[150px] px-4 py-3">
                    <SynthesisCitationBadges citations={row.citations} sourceMap={sourceMap} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <p className="text-xs italic text-slate-400">No methodology comparison table rows returned.</p>
      )}

      {Array.isArray(methodologyComparison.key_differences) &&
      methodologyComparison.key_differences.length > 0 ? (
        <div>
          <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
            Key Methodological Differences
          </h3>
          <GroundedStatementList
            statements={methodologyComparison.key_differences}
            sourceMap={sourceMap}
          />
        </div>
      ) : null}
    </section>
  )
}

export function FindingsComparisonSection({ findingsComparison, sourceMap }) {
  if (!findingsComparison) return null
  const rows = Array.isArray(findingsComparison.comparison_rows)
    ? findingsComparison.comparison_rows
    : []

  return (
    <section
      aria-labelledby="section-findings-comparison"
      className="space-y-5 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm sm:p-6"
    >
      <div>
        <h2 id="section-findings-comparison" className="text-base font-semibold text-slate-900">
          4. Findings and Results Comparison
        </h2>
        <p className="mt-1.5 text-sm leading-relaxed text-slate-700">
          {findingsComparison.overview}
        </p>
      </div>

      {rows.length > 0 ? (
        <div className="space-y-4">
          {rows.map((row, idx) => (
            <div
              key={`${row.theme}-${idx}`}
              className="rounded-xl border border-slate-200 bg-slate-50/40 p-4 space-y-3"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-sm font-semibold text-slate-900">{row.theme}</h3>
                <AgreementBadge level={row.agreement_level} />
              </div>
              <p className="text-sm leading-relaxed text-slate-700">{row.synthesis_summary}</p>

              {Array.isArray(row.paper_results) && row.paper_results.length > 0 ? (
                <div className="overflow-x-auto rounded-lg border border-slate-200 bg-white">
                  <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                    <thead className="bg-slate-50 font-semibold text-slate-700">
                      <tr>
                        <th className="px-3.5 py-2.5">Paper</th>
                        <th className="px-3.5 py-2.5">Reported Outcome</th>
                        <th className="px-3.5 py-2.5">Reported Metrics</th>
                        <th className="px-3.5 py-2.5">Sources</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200 align-top text-slate-700">
                      {row.paper_results.map((cell, cIdx) => (
                        <tr key={`${cell.paper_id}-${cIdx}`}>
                          <td className="min-w-[170px] px-3.5 py-2.5">
                            <p className="font-medium text-slate-900">{cell.paper_title}</p>
                            <div className="mt-1 flex flex-wrap items-center gap-1.5">
                              {cell.publication_year ? (
                                <span className="text-[11px] text-slate-500">
                                  {cell.publication_year}
                                </span>
                              ) : null}
                              <CoverageBadge
                                coverage={cell.evidence_coverage}
                                isAbstractOnly={cell.is_abstract_only}
                              />
                            </div>
                          </td>
                          <td className="min-w-[200px] px-3.5 py-2.5 leading-relaxed">
                            {cell.reported_outcome}
                          </td>
                          <td className="min-w-[120px] px-3.5 py-2.5 leading-relaxed">
                            {cell.reported_metrics || (
                              <span className="italic text-slate-400">Not reported</span>
                            )}
                          </td>
                          <td className="min-w-[150px] px-3.5 py-2.5">
                            <SynthesisCitationBadges
                              citations={cell.citations}
                              sourceMap={sourceMap}
                            />
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : null}

              <SynthesisCitationBadges citations={row.citations} sourceMap={sourceMap} />
            </div>
          ))}
        </div>
      ) : (
        <p className="text-xs italic text-slate-400">No findings comparison rows returned.</p>
      )}

      <div className="grid gap-4 lg:grid-cols-2">
        <div>
          <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
            Key Agreements
          </h3>
          <GroundedStatementList
            statements={findingsComparison.key_agreements}
            sourceMap={sourceMap}
            emptyLabel="No cross-paper agreements recorded."
          />
        </div>
        <div>
          <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
            Key Disagreements / Contrasts
          </h3>
          <GroundedStatementList
            statements={findingsComparison.key_disagreements}
            sourceMap={sourceMap}
            emptyLabel="No direct contradictions reported."
          />
        </div>
      </div>
    </section>
  )
}

export function LimitationsSection({ limitations, sourceMap }) {
  if (!limitations) return null
  const authorLimits = Array.isArray(limitations.author_reported_limitations)
    ? limitations.author_reported_limitations
    : []
  const aiNotes = Array.isArray(limitations.ai_interpretations)
    ? limitations.ai_interpretations
    : []
  const corpusLimits = Array.isArray(limitations.corpus_and_evidence_limitations)
    ? limitations.corpus_and_evidence_limitations
    : []

  return (
    <section
      aria-labelledby="section-limitations"
      className="space-y-5 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm sm:p-6"
    >
      <div>
        <h2 id="section-limitations" className="text-base font-semibold text-slate-900">
          5. Limitations
        </h2>
        <p className="mt-0.5 text-xs text-slate-500">
          Author-reported paper limitations are separated strictly from AI-generated interpretations and corpus coverage caveats.
        </p>
      </div>

      <div className="grid gap-5 lg:grid-cols-2">
        <div className="space-y-2.5 rounded-xl border border-slate-200 bg-slate-50/50 p-4">
          <div className="flex items-center gap-2">
            <FileText className="h-4 w-4 text-indigo-600" aria-hidden="true" />
            <h3 className="text-sm font-semibold text-slate-900">Author-Reported Limitations</h3>
          </div>
          <GroundedStatementList
            statements={authorLimits}
            sourceMap={sourceMap}
            emptyLabel="No explicit author-reported limitations extracted."
          />
        </div>

        <div className="space-y-2.5 rounded-xl border border-violet-200 bg-violet-50/40 p-4">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Sparkles className="h-4 w-4 text-violet-600" aria-hidden="true" />
              <h3 className="text-sm font-semibold text-slate-900">AI Interpretations & Caveats</h3>
            </div>
            <span className="rounded-full bg-violet-100 px-2.5 py-0.5 text-[11px] font-medium text-violet-800">
              AI Interpretation
            </span>
          </div>

          {aiNotes.length === 0 ? (
            <p className="text-xs italic text-slate-500">No additional AI caveats recorded.</p>
          ) : (
            <ul className="space-y-2.5">
              {aiNotes.map((note, idx) => (
                <li
                  key={idx}
                  className="rounded-xl border border-violet-200 bg-white px-3.5 py-2.5 text-sm text-slate-700"
                >
                  <p className="leading-relaxed">{note.statement}</p>
                  {Array.isArray(note.basis_citations) && note.basis_citations.length > 0 ? (
                    <SynthesisCitationBadges citations={note.basis_citations} sourceMap={sourceMap} />
                  ) : null}
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>

      {corpusLimits.length > 0 ? (
        <div className="rounded-xl border border-amber-200 bg-amber-50/60 p-4">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-amber-900">
            <AlertTriangle className="h-4 w-4 text-amber-600" aria-hidden="true" />
            Corpus & Evidence Coverage Notes
          </div>
          <ul className="mt-2 list-disc space-y-1 pl-5 text-xs leading-relaxed text-amber-900">
            {corpusLimits.map((note, idx) => (
              <li key={idx}>{note}</li>
            ))}
          </ul>
        </div>
      ) : null}
    </section>
  )
}

export function ResearchGapsSection({ gaps, sourceMap }) {
  const list = Array.isArray(gaps) ? gaps : []

  return (
    <section
      aria-labelledby="section-research-gaps"
      className="space-y-4 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm sm:p-6"
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <h2 id="section-research-gaps" className="text-base font-semibold text-slate-900">
            6. Potential Research Gaps
          </h2>
          <p className="mt-0.5 text-xs text-slate-500">
            Candidate gaps are AI-suggested hypotheses derived from retrieved literature and require empirical verification.
          </p>
        </div>
      </div>

      {list.length === 0 ? (
        <p className="text-sm italic text-slate-400">No candidate research gaps identified.</p>
      ) : (
        <div className="space-y-3">
          {list.map((gap, idx) => (
            <article
              key={`${gap.gap_id || idx}`}
              className="rounded-xl border border-amber-200/80 bg-amber-50/30 p-4 space-y-2.5"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Lightbulb className="h-4 w-4 text-amber-600" aria-hidden="true" />
                  <h3 className="text-sm font-semibold text-slate-900">
                    {gap.gap_id ? `${gap.gap_id}: ` : ''}
                    {gap.title}
                  </h3>
                </div>
                <span className="inline-flex items-center gap-1 rounded-full bg-amber-100 px-2.5 py-0.5 text-[11px] font-medium text-amber-900">
                  <FlaskConical className="h-3 w-3" aria-hidden="true" />
                  Unverified Hypothesis (Not a verified finding)
                </span>
              </div>

              <p className="text-sm leading-relaxed text-slate-700">{gap.description}</p>
              <p className="text-xs leading-relaxed text-slate-600">
                <span className="font-semibold text-slate-700">Rationale:</span> {gap.rationale}
              </p>
              {gap.verification_note ? (
                <p className="text-[11px] italic text-amber-900">{gap.verification_note}</p>
              ) : null}

              <SynthesisCitationBadges
                citations={gap.supporting_citations}
                sourceMap={sourceMap}
              />
            </article>
          ))}
        </div>
      )}
    </section>
  )
}

export function LiteratureReviewSection({ literatureReview, referencedSources, sourceMap }) {
  return (
    <div className="space-y-6">
      {literatureReview ? (
        <section
          aria-labelledby="section-literature-review"
          className="space-y-5 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm sm:p-6"
        >
          <div className="flex items-center gap-2">
            <BookOpen className="h-4 w-4 text-indigo-600" aria-hidden="true" />
            <h2 id="section-literature-review" className="text-base font-semibold text-slate-900">
              7. Structured Literature Review
            </h2>
          </div>

          <div>
            <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              Introduction & Scope
            </h3>
            <p className="mt-1.5 whitespace-pre-line text-sm leading-relaxed text-slate-700">
              {literatureReview.introduction_and_scope}
            </p>
          </div>

          {Array.isArray(literatureReview.thematic_sections) &&
          literatureReview.thematic_sections.length > 0 ? (
            <div className="space-y-4">
              <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                Thematic Synthesis
              </h3>
              {literatureReview.thematic_sections.map((block, idx) => (
                <div
                  key={`${block.heading}-${idx}`}
                  className="rounded-xl border border-slate-200 bg-slate-50/50 p-4 space-y-2"
                >
                  <h4 className="text-sm font-semibold text-slate-900">{block.heading}</h4>
                  <p className="whitespace-pre-line text-sm leading-relaxed text-slate-700">
                    {block.narrative}
                  </p>
                  <SynthesisCitationBadges citations={block.citations} sourceMap={sourceMap} />
                </div>
              ))}
            </div>
          ) : null}

          <div className="border-t border-slate-100 pt-4">
            <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              Cross-Paper Synthesis
            </h3>
            <p className="mt-1.5 whitespace-pre-line text-sm leading-relaxed text-slate-700">
              {literatureReview.cross_paper_synthesis}
            </p>
          </div>

          <div className="border-t border-slate-100 pt-4">
            <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              Conclusion
            </h3>
            <p className="mt-1.5 whitespace-pre-line text-sm leading-relaxed text-slate-700">
              {literatureReview.conclusion}
            </p>
          </div>
        </section>
      ) : null}

      <ReferencedSourcesPanel referencedSources={referencedSources} />
    </div>
  )
}

export function ReferencedSourcesPanel({ referencedSources }) {
  const sources = Array.isArray(referencedSources) ? referencedSources : []

  return (
    <section
      aria-labelledby="section-referenced-sources"
      className="space-y-4 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm sm:p-6"
    >
      <div>
        <h3 id="section-referenced-sources" className="text-sm font-semibold text-slate-900">
          Referenced Evidence & Source Excerpts ({sources.length})
        </h3>
        <p className="mt-0.5 text-xs text-slate-500">
          Exact passages retrieved from your selected papers with verified metadata and page traceability.
        </p>
      </div>

      {sources.length === 0 ? (
        <p className="text-xs italic text-slate-400">No evidence sources recorded.</p>
      ) : (
        <div className="space-y-3">
          {sources.map((src) => {
            const doiHref = formatDoiHref(src.doi)
            const pageLabel = src.is_abstract_only
              ? 'Abstract Only'
              : src.page_start != null
                ? src.page_end != null && src.page_end !== src.page_start
                  ? `pp. ${src.page_start}–${src.page_end}`
                  : `p. ${src.page_start}`
                : null
            return (
              <div
                key={src.source_id}
                className="rounded-xl border border-slate-200 bg-slate-50/60 p-4 space-y-2"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-md bg-slate-900 px-2 py-0.5 text-[11px] font-semibold text-white">
                      {src.source_id}
                    </span>
                    <CoverageBadge
                      coverage={src.evidence_kind === 'abstract' ? 'abstract_only' : 'full_text'}
                      isAbstractOnly={src.is_abstract_only}
                    />
                    {pageLabel && !src.is_abstract_only ? (
                      <span className="text-xs font-medium text-slate-600">{pageLabel}</span>
                    ) : null}
                  </div>
                  {doiHref ? (
                    <a
                      href={doiHref}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="inline-flex items-center gap-1 text-xs font-medium text-indigo-700 hover:underline"
                    >
                      DOI: {normalizeDoiDisplay(src.doi)}
                      <ExternalLink className="h-3 w-3" aria-hidden="true" />
                    </a>
                  ) : null}
                </div>

                <div>
                  <p className="text-sm font-medium text-slate-900">{src.title}</p>
                  <p className="text-xs text-slate-500">
                    {formatAuthorsList(src.authors)}
                    {src.publication_year ? ` · ${src.publication_year}` : ''}
                    {src.venue ? ` · ${src.venue}` : ''}
                  </p>
                </div>

                {src.excerpt ? (
                  <p className="whitespace-pre-line rounded-lg border border-slate-200/80 bg-white px-3 py-2 text-xs leading-relaxed text-slate-600">
                    {src.excerpt}
                  </p>
                ) : null}
              </div>
            )
          })}
        </div>
      )}
    </section>
  )
}
