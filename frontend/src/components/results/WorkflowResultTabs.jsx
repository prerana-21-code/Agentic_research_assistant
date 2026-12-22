import { formatDoiHref } from '../../utils/safety'

function CitationBadges({ citations }) {
  if (!Array.isArray(citations) || citations.length === 0) {
    return null
  }
  return (
    <div className="mt-1.5 flex flex-wrap gap-1.5">
      {citations.map((ref, idx) => {
        const pageLabel =
          ref.page_start != null
            ? ref.page_end != null && ref.page_end !== ref.page_start
              ? `pp. ${ref.page_start}–${ref.page_end}`
              : `p. ${ref.page_start}`
            : null
        const doiHref = formatDoiHref(ref.doi)
        const text = pageLabel ? `${ref.source_id} (${pageLabel})` : ref.source_id
        return doiHref ? (
          <a
            key={`${ref.source_id}-${idx}`}
            href={doiHref}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center rounded-md bg-indigo-50 px-2 py-0.5 text-[11px] font-medium text-indigo-700 hover:bg-indigo-100"
          >
            {text}
          </a>
        ) : (
          <span
            key={`${ref.source_id}-${idx}`}
            className="inline-flex items-center rounded-md bg-indigo-50 px-2 py-0.5 text-[11px] font-medium text-indigo-700"
          >
            {text}
          </span>
        )
      })}
    </div>
  )
}

function ClaimList({ claims, emptyLabel = 'None reported.' }) {
  if (!Array.isArray(claims) || claims.length === 0) {
    return <p className="text-xs italic text-slate-400">{emptyLabel}</p>
  }
  return (
    <ul className="space-y-2.5">
      {claims.map((claim, idx) => (
        <li
          key={`${claim.claim_id || idx}`}
          className="rounded-xl border border-slate-200 bg-slate-50/70 px-3.5 py-2.5 text-sm text-slate-700"
        >
          <p className="leading-relaxed">{claim.statement}</p>
          <CitationBadges citations={claim.citations} />
        </li>
      ))}
    </ul>
  )
}

export function LiteratureReviewTab({ review }) {
  if (!review) {
    return (
      <p className="rounded-2xl border border-slate-200 bg-white p-6 text-sm text-slate-500">
        No literature review output was produced for this run.
      </p>
    )
  }

  return (
    <div className="space-y-6">
      <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
        <div>
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
            Executive Summary
          </h3>
          <p className="mt-2 whitespace-pre-line text-sm leading-relaxed text-slate-700">
            {review.executive_summary}
          </p>
        </div>

        <div className="border-t border-slate-100 pt-4">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
            Research Background & Scope
          </h3>
          <p className="mt-2 whitespace-pre-line text-sm leading-relaxed text-slate-700">
            {review.research_background_and_scope}
          </p>
        </div>
      </section>

      {Array.isArray(review.thematic_sections) && review.thematic_sections.length > 0 ? (
        <section className="space-y-3">
          <h3 className="px-1 text-xs font-semibold uppercase tracking-wide text-slate-500">
            Thematic Synthesis
          </h3>
          {review.thematic_sections.map((section, idx) => (
            <article
              key={`${section.heading}-${idx}`}
              className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm"
            >
              <h4 className="text-base font-semibold text-slate-900">{section.heading}</h4>
              <p className="mt-2 whitespace-pre-line text-sm leading-relaxed text-slate-700">
                {section.narrative}
              </p>
              <CitationBadges citations={section.citations} />
            </article>
          ))}
        </section>
      ) : null}

      <section className="grid gap-4 md:grid-cols-2">
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
            Methodological & Cross-Paper Comparison
          </h3>
          <p className="mt-2 whitespace-pre-line text-sm leading-relaxed text-slate-700">
            {review.comparison_synthesis}
          </p>
        </div>
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
            Findings & Disagreements
          </h3>
          <p className="mt-2 whitespace-pre-line text-sm leading-relaxed text-slate-700">
            {review.findings_and_disagreements}
          </p>
        </div>
      </section>

      <section className="rounded-2xl border border-emerald-200 bg-emerald-50/40 p-6 space-y-3">
        <h3 className="text-sm font-semibold text-emerald-950">
          Verified Observations ({review.verified_observations?.length || 0})
        </h3>
        {Array.isArray(review.verified_observations) &&
        review.verified_observations.length > 0 ? (
          <ClaimList claims={review.verified_observations} />
        ) : (
          <p className="text-xs text-emerald-900/80">
            No claims met both provenance validation and full direct evidence verification in this
            run. Inspect Evidence & Citations for partially supported or uncertain claims.
          </p>
        )}
      </section>

      {Array.isArray(review.evidence_limitations) && review.evidence_limitations.length > 0 ? (
        <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
            Evidence Limitations
          </h3>
          <ul className="mt-2 list-disc space-y-1 pl-5 text-sm text-slate-700">
            {review.evidence_limitations.map((item, idx) => (
              <li key={idx}>{item}</li>
            ))}
          </ul>
        </section>
      ) : null}

      {Array.isArray(review.referenced_sources) && review.referenced_sources.length > 0 ? (
        <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-3">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
            Referenced Sources ({review.referenced_sources.length})
          </h3>
          <ul className="divide-y divide-slate-100">
            {review.referenced_sources.map((entry) => {
              const doiHref = formatDoiHref(entry.doi)
              return (
                <li key={entry.paper_id} className="py-3 first:pt-0 last:pb-0 text-sm">
                  <p className="font-semibold text-slate-900">{entry.title}</p>
                  <p className="mt-0.5 text-xs text-slate-600">
                    {Array.isArray(entry.authors) && entry.authors.length > 0
                      ? entry.authors.join(', ')
                      : 'Authors unlisted'}
                    {entry.publication_year ? ` (${entry.publication_year})` : ''}
                    {doiHref ? (
                      <>
                        {' · '}
                        <a
                          href={doiHref}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="text-indigo-600 hover:underline"
                        >
                          DOI: {entry.doi}
                        </a>
                      </>
                    ) : null}
                  </p>
                  {Array.isArray(entry.cited_source_ids) &&
                  entry.cited_source_ids.length > 0 ? (
                    <div className="mt-1.5 flex flex-wrap gap-1.5">
                      {entry.cited_source_ids.map((sid) => (
                        <span
                          key={sid}
                          className="rounded bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-700"
                        >
                          {sid}
                        </span>
                      ))}
                    </div>
                  ) : null}
                </li>
              )
            })}
          </ul>
        </section>
      ) : null}
    </div>
  )
}

export function PaperAnalysesTab({ analyses }) {
  if (!Array.isArray(analyses) || analyses.length === 0) {
    return (
      <p className="rounded-2xl border border-slate-200 bg-white p-6 text-sm text-slate-500">
        No individual paper analyses are available for this run.
      </p>
    )
  }

  return (
    <div className="space-y-4">
      {analyses.map((analysis) => {
        const coverageLabel =
          analysis.evidence_coverage === 'full_text'
            ? 'Full Text'
            : analysis.evidence_coverage === 'abstract_only'
              ? 'Abstract Only'
              : 'Insufficient Evidence'
        const coverageStyle =
          analysis.evidence_coverage === 'full_text'
            ? 'bg-emerald-50 text-emerald-700 ring-1 ring-inset ring-emerald-600/20'
            : analysis.evidence_coverage === 'abstract_only'
              ? 'bg-amber-50 text-amber-800 ring-1 ring-inset ring-amber-600/20'
              : 'bg-slate-100 text-slate-700'

        return (
          <article
            key={analysis.paper_id}
            className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-4"
          >
            <div className="flex flex-wrap items-start justify-between gap-3">
              <h3 className="text-base font-semibold text-slate-900">{analysis.title}</h3>
              <span
                className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-medium ${coverageStyle}`}
              >
                {coverageLabel}
              </span>
            </div>

            <div className="grid gap-4 sm:grid-cols-2 text-sm text-slate-700">
              <div>
                <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                  Objective
                </p>
                <p className="mt-1 leading-relaxed">{analysis.objective}</p>
              </div>
              <div>
                <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                  Methodology
                </p>
                <p className="mt-1 leading-relaxed">{analysis.methodology}</p>
              </div>
            </div>

            {analysis.datasets_and_benchmarks?.length > 0 ||
            analysis.metrics_and_results?.length > 0 ? (
              <div className="grid gap-4 sm:grid-cols-2 text-xs text-slate-700">
                {analysis.datasets_and_benchmarks?.length > 0 ? (
                  <div className="rounded-xl bg-slate-50 p-3.5">
                    <p className="font-semibold uppercase tracking-wide text-slate-500">
                      Datasets & Benchmarks
                    </p>
                    <ul className="mt-1.5 list-disc space-y-0.5 pl-4">
                      {analysis.datasets_and_benchmarks.map((item, i) => (
                        <li key={i}>{item}</li>
                      ))}
                    </ul>
                  </div>
                ) : null}
                {analysis.metrics_and_results?.length > 0 ? (
                  <div className="rounded-xl bg-slate-50 p-3.5">
                    <p className="font-semibold uppercase tracking-wide text-slate-500">
                      Metrics & Results
                    </p>
                    <ul className="mt-1.5 list-disc space-y-0.5 pl-4">
                      {analysis.metrics_and_results.map((item, i) => (
                        <li key={i}>{item}</li>
                      ))}
                    </ul>
                  </div>
                ) : null}
              </div>
            ) : null}

            <div className="space-y-3 border-t border-slate-100 pt-3">
              <div>
                <h4 className="mb-1.5 text-xs font-semibold uppercase tracking-wide text-slate-500">
                  Key Direct Findings
                </h4>
                <ClaimList claims={analysis.key_findings} emptyLabel="No direct findings listed." />
              </div>

              {analysis.interpretations?.length > 0 ? (
                <div>
                  <h4 className="mb-1.5 text-xs font-semibold uppercase tracking-wide text-slate-500">
                    Interpretations
                  </h4>
                  <ClaimList claims={analysis.interpretations} />
                </div>
              ) : null}

              {analysis.limitations?.length > 0 ? (
                <div>
                  <h4 className="mb-1.5 text-xs font-semibold uppercase tracking-wide text-slate-500">
                    Limitations
                  </h4>
                  <ClaimList claims={analysis.limitations} />
                </div>
              ) : null}
            </div>
          </article>
        )
      })}
    </div>
  )
}

export function ComparisonTab({ comparison, paperTitleById }) {
  if (!comparison) {
    return (
      <p className="rounded-2xl border border-slate-200 bg-white p-6 text-sm text-slate-500">
        Cross-paper comparison was skipped or unavailable in this run.
      </p>
    )
  }

  return (
    <div className="space-y-5">
      {Array.isArray(comparison.dimension_comparisons) &&
      comparison.dimension_comparisons.length > 0 ? (
        comparison.dimension_comparisons.map((dim, idx) => (
          <section
            key={`${dim.dimension}-${idx}`}
            className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-4"
          >
            <div>
              <h3 className="text-base font-semibold text-slate-900">{dim.dimension}</h3>
              <p className="mt-1.5 text-sm leading-relaxed text-slate-700">{dim.synthesis}</p>
            </div>

            {Array.isArray(dim.paper_entries) && dim.paper_entries.length > 0 ? (
              <div className="grid gap-3 sm:grid-cols-2">
                {dim.paper_entries.map((entry, entryIdx) => (
                  <div
                    key={`${entry.paper_id}-${entryIdx}`}
                    className="rounded-xl border border-slate-200 bg-slate-50/60 p-3.5 text-sm"
                  >
                    <p className="font-semibold text-slate-900">
                      {paperTitleById.get(entry.paper_id) || 'Selected paper'}
                    </p>
                    <p className="mt-1 text-slate-700">{entry.summary}</p>
                    <CitationBadges citations={entry.citations} />
                  </div>
                ))}
              </div>
            ) : null}

            {dim.agreements?.length > 0 ? (
              <div>
                <h4 className="mb-1.5 text-xs font-semibold uppercase tracking-wide text-emerald-700">
                  Agreements
                </h4>
                <ClaimList claims={dim.agreements} />
              </div>
            ) : null}

            {dim.contradictions?.length > 0 ? (
              <div>
                <h4 className="mb-1.5 text-xs font-semibold uppercase tracking-wide text-amber-800">
                  Contradictions & Differences
                </h4>
                <ClaimList claims={dim.contradictions} />
              </div>
            ) : null}
          </section>
        ))
      ) : (
        <p className="rounded-2xl border border-slate-200 bg-white p-6 text-sm text-slate-500">
          No cross-paper comparison dimensions recorded.
        </p>
      )}

      {comparison.cross_paper_themes?.length > 0 ||
      comparison.methodological_tradeoffs?.length > 0 ? (
        <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
          {comparison.cross_paper_themes?.length > 0 ? (
            <div>
              <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
                Cross-Paper Themes
              </h3>
              <ClaimList claims={comparison.cross_paper_themes} />
            </div>
          ) : null}
          {comparison.methodological_tradeoffs?.length > 0 ? (
            <div>
              <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
                Methodological Tradeoffs
              </h3>
              <ClaimList claims={comparison.methodological_tradeoffs} />
            </div>
          ) : null}
        </section>
      ) : null}
    </div>
  )
}

export function ResearchGapsTab({ researchGaps, paperTitleById }) {
  const gaps = researchGaps?.candidate_gaps || []
  const insufficiencies = researchGaps?.evidence_insufficiencies || []

  if (gaps.length === 0 && insufficiencies.length === 0) {
    return (
      <p className="rounded-2xl border border-slate-200 bg-white p-6 text-sm text-slate-500">
        No candidate research gaps were identified in this run.
      </p>
    )
  }

  return (
    <div className="space-y-4">
      {gaps.map((gap) => (
        <article
          key={gap.gap_id}
          className="rounded-2xl border border-amber-200 bg-white p-6 shadow-sm space-y-3"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="inline-flex items-center rounded-full bg-amber-50 px-2.5 py-0.5 text-xs font-medium text-amber-800 ring-1 ring-inset ring-amber-600/20">
              Candidate Hypothesis (Not Verified Finding)
            </span>
            <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-xs font-medium capitalize text-slate-700">
              {(gap.gap_category || 'other').replace(/_/g, ' ')}
            </span>
          </div>

          <h3 className="text-base font-semibold text-slate-900">{gap.title}</h3>
          <p className="text-sm leading-relaxed text-slate-700">{gap.description}</p>

          <div className="rounded-xl bg-slate-50 p-3.5 text-sm text-slate-700">
            <span className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              Suggested Direction
            </span>
            <p className="mt-1">{gap.suggested_direction}</p>
          </div>

          {Array.isArray(gap.related_paper_ids) && gap.related_paper_ids.length > 0 ? (
            <div className="text-xs text-slate-600">
              <span className="font-semibold">Related papers: </span>
              {gap.related_paper_ids
                .map((pid) => paperTitleById.get(pid) || 'Selected paper')
                .join(' · ')}
            </div>
          ) : null}

          {gap.supporting_claims?.length > 0 ? (
            <div>
              <h4 className="mb-1.5 text-xs font-semibold uppercase tracking-wide text-slate-500">
                Supporting Context Claims
              </h4>
              <ClaimList claims={gap.supporting_claims} />
            </div>
          ) : null}
        </article>
      ))}

      {insufficiencies.length > 0 ? (
        <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
            Evidence Insufficiencies
          </h3>
          <ul className="mt-2 list-disc space-y-1 pl-5 text-sm text-slate-700">
            {insufficiencies.map((note, idx) => (
              <li key={idx}>{note}</li>
            ))}
          </ul>
        </section>
      ) : null}
    </div>
  )
}

export function CitationsAuditTab({ audit, validation }) {
  if (!audit) {
    return (
      <p className="rounded-2xl border border-slate-200 bg-white p-6 text-sm text-slate-500">
        Citation audit details are unavailable for this run.
      </p>
    )
  }

  return (
    <div className="space-y-5">
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <p className="text-xs font-medium text-slate-500">Verified Claims</p>
          <p className="mt-1 text-xl font-bold text-emerald-700">
            {audit.verified_claim_ids?.length || 0}
          </p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <p className="text-xs font-medium text-slate-500">Partially Supported</p>
          <p className="mt-1 text-xl font-bold text-amber-700">
            {audit.partially_supported_claim_ids?.length || 0}
          </p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <p className="text-xs font-medium text-slate-500">Unsupported / Uncertain</p>
          <p className="mt-1 text-xl font-bold text-slate-800">
            {(audit.unsupported_claims?.length || 0) + (audit.uncertain_claims?.length || 0)}
          </p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <p className="text-xs font-medium text-slate-500">Contradicted / Invalid</p>
          <p className="mt-1 text-xl font-bold text-rose-700">
            {(audit.contradicted_claims?.length || 0) + (audit.invalid_citation_ids?.length || 0)}
          </p>
        </div>
      </div>

      {validation ? (
        <section className="rounded-2xl border border-slate-200 bg-white p-5 text-sm text-slate-700 shadow-sm">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
            Final Provenance Validation
          </h3>
          <p className="mt-1.5">
            Citations checked:{' '}
            <strong>{validation.total_cited_sources}</strong> &middot; Provenance valid:{' '}
            <strong>{validation.all_citations_valid ? 'Yes' : 'Issues detected'}</strong>
          </p>
        </section>
      ) : null}

      <section className="space-y-3">
        <h3 className="px-1 text-xs font-semibold uppercase tracking-wide text-slate-500">
          Audited Claims ({audit.audited_claims?.length || 0})
        </h3>
        {!audit.audited_claims || audit.audited_claims.length === 0 ? (
          <p className="rounded-2xl border border-slate-200 bg-white p-5 text-sm text-slate-500">
            No claims were audited in this run.
          </p>
        ) : (
          audit.audited_claims.map((claim) => (
            <article
              key={claim.claim_id}
              className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm space-y-2"
            >
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <span className="rounded-full bg-slate-100 px-2.5 py-0.5 font-medium text-slate-700">
                  Provenance: {claim.citation_validity.replace(/_/g, ' ')}
                </span>
                <span
                  className={`rounded-full px-2.5 py-0.5 font-medium ${
                    claim.support_status === 'supported'
                      ? 'bg-emerald-50 text-emerald-700'
                      : claim.support_status === 'contradicted' ||
                          claim.support_status === 'unsupported'
                        ? 'bg-rose-50 text-rose-700'
                        : 'bg-amber-50 text-amber-800'
                  }`}
                >
                  Support: {claim.support_status.replace(/_/g, ' ')}
                </span>
                <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-slate-600 capitalize">
                  {claim.origin_stage.replace(/_/g, ' ')}
                </span>
              </div>

              <p className="text-sm leading-relaxed text-slate-800">{claim.statement}</p>
              {claim.support_rationale ? (
                <p className="text-xs text-slate-600">{claim.support_rationale}</p>
              ) : null}
              {claim.issues?.length > 0 ? (
                <ul className="list-disc pl-4 text-xs text-rose-700">
                  {claim.issues.map((issue, idx) => (
                    <li key={idx}>{issue}</li>
                  ))}
                </ul>
              ) : null}
              <CitationBadges citations={claim.citations} />
            </article>
          ))
        )}
      </section>
    </div>
  )
}

export function PlanDiagnosticsTab({ plan, diagnostics }) {
  return (
    <div className="space-y-5">
      {plan ? (
        <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
          <div>
            <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              Refined Research Goal
            </h3>
            <p className="mt-1 text-sm text-slate-800">{plan.refined_goal}</p>
          </div>

          <div className="grid gap-4 sm:grid-cols-2">
            <div>
              <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                Sub-Questions
              </h4>
              <ul className="mt-1.5 list-disc space-y-1 pl-4 text-sm text-slate-700">
                {plan.sub_questions?.map((q, idx) => (
                  <li key={idx}>{q}</li>
                ))}
              </ul>
            </div>
            <div>
              <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                Comparison Dimensions
              </h4>
              <ul className="mt-1.5 list-disc space-y-1 pl-4 text-sm text-slate-700">
                {plan.comparison_dimensions?.map((dim, idx) => (
                  <li key={idx}>{dim}</li>
                ))}
              </ul>
            </div>
          </div>

          {plan.retrieval_queries?.length > 0 ? (
            <div>
              <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                Targeted Retrieval Queries
              </h4>
              <ul className="mt-1.5 space-y-2">
                {plan.retrieval_queries.map((rq, idx) => (
                  <li key={idx} className="rounded-xl bg-slate-50 px-3.5 py-2.5 text-sm">
                    <p className="font-medium text-slate-900">{rq.query}</p>
                    <p className="mt-0.5 text-xs text-slate-600">{rq.rationale}</p>
                  </li>
                ))}
              </ul>
            </div>
          ) : null}
        </section>
      ) : null}

      {diagnostics ? (
        <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
            Run Execution Diagnostics
          </h3>
          <dl className="grid gap-3 text-xs sm:grid-cols-3">
            <div className="rounded-xl bg-slate-50 px-3.5 py-2.5">
              <dt className="text-slate-500">Total Duration</dt>
              <dd className="mt-0.5 font-semibold text-slate-900">
                {(diagnostics.total_duration_ms / 1000).toFixed(2)}s
              </dd>
            </div>
            <div className="rounded-xl bg-slate-50 px-3.5 py-2.5">
              <dt className="text-slate-500">Models Observed</dt>
              <dd className="mt-0.5 font-semibold text-slate-900">
                {diagnostics.models_used?.length > 0 ? diagnostics.models_used.join(', ') : 'N/A'}
              </dd>
            </div>
            <div className="rounded-xl bg-slate-50 px-3.5 py-2.5">
              <dt className="text-slate-500">Total Tokens (LLM Calls)</dt>
              <dd className="mt-0.5 font-semibold text-slate-900">
                {diagnostics.total_tokens} ({diagnostics.total_llm_calls} calls)
              </dd>
            </div>
          </dl>

          {Array.isArray(diagnostics.stage_traces) && diagnostics.stage_traces.length > 0 ? (
            <div className="overflow-x-auto">
              <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                <thead>
                  <tr className="text-slate-500">
                    <th className="py-2 pr-4 font-medium">Stage</th>
                    <th className="py-2 pr-4 font-medium">Status</th>
                    <th className="py-2 pr-4 font-medium">Model</th>
                    <th className="py-2 pr-4 font-medium">Duration</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 text-slate-700">
                  {diagnostics.stage_traces.map((trace, idx) => (
                    <tr key={`${trace.stage_name}-${idx}`}>
                      <td className="py-2 pr-4 font-medium">{trace.stage_name}</td>
                      <td className="py-2 pr-4">{trace.status}</td>
                      <td className="py-2 pr-4">{trace.actual_model}</td>
                      <td className="py-2 pr-4">{Math.round(trace.duration_ms)} ms</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : null}
        </section>
      ) : null}
    </div>
  )
}
