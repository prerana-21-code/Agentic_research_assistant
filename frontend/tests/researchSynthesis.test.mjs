import fs from 'node:fs'
import assert from 'node:assert/strict'
import path from 'node:path'
import { after, before, describe, it } from 'node:test'
import { fileURLToPath } from 'node:url'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const FRONTEND_ROOT = path.resolve(__dirname, '..')

function makeSampleAnalysisResponse({
  status = 'completed',
  errorMessage = null,
  withBadCitationStatement = false,
} = {}) {
  const findings = [
    {
      statement: 'RRF improved recall over single-retriever baselines.',
      citations: [
        {
          source_id: 'PAPER-1-S1',
          paper_id: 1,
          chunk_id: 'paper_1_c0000_abcd1234',
          doi: '10.1000/hybrid',
          page_start: 2,
          page_end: 3,
          evidence_kind: 'chunk',
          is_abstract_only: false,
        },
      ],
    },
  ]

  if (withBadCitationStatement) {
    findings.push({
      statement: 'Unsupported edge statement without valid sources.',
      citations: [],
    })
  }

  return {
    analysis_id: 42,
    project_id: 7,
    status,
    created_at: '2026-12-12T00:00:00Z',
    error_message: errorMessage,
    result:
      status === 'completed'
        ? {
            project_id: 7,
            research_goal: 'Compare hybrid retrieval methodologies and evaluation gaps',
            status: 'completed',
            include_abstract_fallback: true,
            selected_paper_ids: [1, 2],
            synthesis: {
              research_goal: 'Compare hybrid retrieval methodologies and evaluation gaps',
              executive_summary:
                'Hybrid BM25 and vector retrieval strengthens technical term recall across academic papers.',
              paper_analyses: [
                {
                  paper_id: 1,
                  title: 'Hybrid Retrieval for Academic RAG',
                  authors: ['Dr. Ada Lovelace', 'Prof. Alan Turing'],
                  doi: '10.1000/hybrid',
                  publication_year: 2024,
                  venue: 'ACL Findings',
                  url: 'https://example.org/paper1',
                  evidence_coverage: 'full_text',
                  is_abstract_only: false,
                  evidence_source_ids: ['PAPER-1-S1'],
                  objective_or_focus: 'Evaluate BM25 + dense vector RRF fusion.',
                  methodology_summary: 'Combines lexical BM25 and MiniLM cosine search.',
                  datasets_and_domain: 'Scholarly PDF corpus',
                  key_findings: findings,
                  author_reported_limitations: [
                    {
                      statement: 'Depends on clean PDF text extraction.',
                      citations: [
                        {
                          source_id: 'PAPER-1-S1',
                          paper_id: 1,
                          doi: '10.1000/hybrid',
                          page_start: 4,
                          page_end: 4,
                          evidence_kind: 'chunk',
                          is_abstract_only: false,
                        },
                      ],
                    },
                  ],
                },
                {
                  paper_id: 2,
                  title: 'Out-of-Domain Dense Retrieval Study',
                  authors: ['Dr. Grace Hopper'],
                  doi: '10.1000/domain',
                  publication_year: 2023,
                  venue: 'SIGIR',
                  evidence_coverage: 'abstract_only',
                  is_abstract_only: true,
                  evidence_source_ids: ['PAPER-2-ABS-1'],
                  objective_or_focus: 'Measure dense ranker sensitivity to unseen terms.',
                  methodology_summary: 'Abstract summarizes benchmark evaluation.',
                  datasets_and_domain: null,
                  key_findings: [
                    {
                      statement: 'Dense retrieval degrades on rare domain acronyms.',
                      citations: [
                        {
                          source_id: 'PAPER-2-ABS-1',
                          paper_id: 2,
                          doi: '10.1000/domain',
                          evidence_kind: 'abstract',
                          is_abstract_only: true,
                        },
                      ],
                    },
                  ],
                  author_reported_limitations: [],
                },
              ],
              methodology_comparison: {
                overview: 'Paper 1 inspects full-text PDF fusion whereas Paper 2 reports abstract-only benchmark results.',
                comparison_rows: [
                  {
                    paper_id: 1,
                    paper_title: 'Hybrid Retrieval for Academic RAG',
                    paper_authors: ['Dr. Ada Lovelace', 'Prof. Alan Turing'],
                    publication_year: 2024,
                    venue: 'ACL Findings',
                    evidence_coverage: 'full_text',
                    is_abstract_only: false,
                    approach_or_method: 'BM25Okapi + MiniLM + RRF',
                    datasets_or_domain: 'Scholarly PDF corpus',
                    evaluation_metrics: 'Recall@10',
                    key_strengths: 'Preserves acronyms and semantics',
                    methodological_limitations: 'Extraction quality sensitivity',
                    citations: [
                      {
                        source_id: 'PAPER-1-S1',
                        paper_id: 1,
                        evidence_kind: 'chunk',
                        is_abstract_only: false,
                      },
                    ],
                  },
                ],
                key_differences: [
                  {
                    statement: 'Only Paper 1 evaluated RRF fusion explicitly.',
                    citations: [
                      {
                        source_id: 'PAPER-1-S1',
                        paper_id: 1,
                        evidence_kind: 'chunk',
                        is_abstract_only: false,
                      },
                    ],
                  },
                ],
              },
              findings_comparison: {
                overview: 'Both works demonstrate lexical signal utility under specialized vocabulary.',
                comparison_rows: [
                  {
                    theme: 'Terminology Robustness',
                    agreement_level: 'consistent',
                    synthesis_summary: 'Lexical cues improve recall on domain acronyms.',
                    paper_results: [
                      {
                        paper_id: 1,
                        paper_title: 'Hybrid Retrieval for Academic RAG',
                        publication_year: 2024,
                        evidence_coverage: 'full_text',
                        is_abstract_only: false,
                        reported_outcome: 'Higher recall@10 with RRF',
                        reported_metrics: 'Recall@10',
                        citations: [
                          {
                            source_id: 'PAPER-1-S1',
                            paper_id: 1,
                            evidence_kind: 'chunk',
                            is_abstract_only: false,
                          },
                        ],
                      },
                      {
                        paper_id: 2,
                        paper_title: 'Out-of-Domain Dense Retrieval Study',
                        publication_year: 2023,
                        evidence_coverage: 'abstract_only',
                        is_abstract_only: true,
                        reported_outcome: 'Dense degradation observed out-of-domain',
                        reported_metrics: null,
                        citations: [
                          {
                            source_id: 'PAPER-2-ABS-1',
                            paper_id: 2,
                            evidence_kind: 'abstract',
                            is_abstract_only: true,
                          },
                        ],
                      },
                    ],
                    citations: [
                      { source_id: 'PAPER-1-S1', paper_id: 1, evidence_kind: 'chunk', is_abstract_only: false },
                      { source_id: 'PAPER-2-ABS-1', paper_id: 2, evidence_kind: 'abstract', is_abstract_only: true },
                    ],
                  },
                ],
                key_agreements: [
                  {
                    statement: 'Exact lexical cues complement dense vectors.',
                    citations: [
                      { source_id: 'PAPER-1-S1', paper_id: 1, evidence_kind: 'chunk', is_abstract_only: false },
                      { source_id: 'PAPER-2-ABS-1', paper_id: 2, evidence_kind: 'abstract', is_abstract_only: true },
                    ],
                  },
                ],
                key_disagreements: [],
              },
              limitations: {
                author_reported_limitations: [
                  {
                    statement: 'Scanned PDFs require OCR before extraction.',
                    citations: [
                      { source_id: 'PAPER-1-S1', paper_id: 1, evidence_kind: 'chunk', is_abstract_only: false },
                    ],
                  },
                ],
                ai_interpretations: [
                  {
                    statement: 'Abstract-only coverage for Paper 2 restricts cross-paper metric comparison.',
                    related_paper_ids: [2],
                    basis_citations: [
                      { source_id: 'PAPER-2-ABS-1', paper_id: 2, evidence_kind: 'abstract', is_abstract_only: true },
                    ],
                    is_ai_interpretation: true,
                  },
                ],
                corpus_and_evidence_limitations: [
                  'Paper 2 was analyzed from abstract fallback only.',
                ],
              },
              potential_research_gaps: [
                {
                  gap_id: 'GAP-1',
                  title: 'OCR-resilient hybrid weighting',
                  description: 'No evaluated benchmark tests dynamic RRF weighting on noisy OCR chunks.',
                  rationale: 'Extraction fragility and domain drift interact in real scholarly PDFs.',
                  related_paper_ids: [1, 2],
                  supporting_citations: [
                    { source_id: 'PAPER-1-S1', paper_id: 1, evidence_kind: 'chunk', is_abstract_only: false },
                    { source_id: 'PAPER-2-ABS-1', paper_id: 2, evidence_kind: 'abstract', is_abstract_only: true },
                  ],
                  is_verified_finding: false,
                  verification_note:
                    'Candidate research gap inferred from retrieved evidence; requires empirical validation.',
                },
              ],
              literature_review: {
                introduction_and_scope: 'Reviews hybrid retrieval across scholarly corpora.',
                thematic_sections: [
                  {
                    heading: 'Lexical-Dense Fusion',
                    narrative: 'Combining sparse and dense matching avoids blind spots.',
                    citations: [
                      { source_id: 'PAPER-1-S1', paper_id: 1, evidence_kind: 'chunk', is_abstract_only: false },
                      { source_id: 'PAPER-2-ABS-1', paper_id: 2, evidence_kind: 'abstract', is_abstract_only: true },
                    ],
                  },
                ],
                cross_paper_synthesis: 'Together these studies support hybrid retrieval design.',
                conclusion: 'Controlled full-text evaluations remain needed.',
              },
            },
            referenced_sources: [
              {
                source_id: 'PAPER-1-S1',
                chunk_id: 'paper_1_c0000_abcd1234',
                paper_id: 1,
                chunk_index: 0,
                evidence_kind: 'chunk',
                is_abstract_only: false,
                title: 'Hybrid Retrieval for Academic RAG',
                authors: ['Dr. Ada Lovelace', 'Prof. Alan Turing'],
                doi: '10.1000/hybrid',
                publication_year: 2024,
                venue: 'ACL Findings',
                page_start: 2,
                page_end: 3,
                excerpt: 'Full-text evidence chunk excerpt.',
                is_truncated: false,
              },
              {
                source_id: 'PAPER-2-ABS-1',
                chunk_id: 'paper:2:abstract',
                paper_id: 2,
                chunk_index: 0,
                evidence_kind: 'abstract',
                is_abstract_only: true,
                title: 'Out-of-Domain Dense Retrieval Study',
                authors: ['Dr. Grace Hopper'],
                doi: '10.1000/domain',
                publication_year: 2023,
                venue: 'SIGIR',
                excerpt: 'Abstract fallback excerpt.',
                is_truncated: false,
              },
            ],
            citation_audit: {
              cited_source_ids: ['PAPER-1-S1', 'PAPER-2-ABS-1'],
              unknown_source_ids: [],
              paper_mismatched_source_ids: [],
              abstract_only_source_ids: ['PAPER-2-ABS-1'],
              abstract_only_paper_ids: [2],
              all_citations_valid: true,
              citations_grounded: true,
              verified_claims: false,
            },
            warnings: ['Paper 2 analyzed using abstract fallback only.'],
            diagnostics: {
              provider: 'openrouter',
              model: 'openrouter/free',
              is_mock: false,
              prompt_version: 'synthesis-v1.0',
              max_tokens_budget: 2400,
              repair_attempts_used: 0,
              usage: { prompt_tokens: 700, completion_tokens: 850, total_tokens: 1550 },
              duration_ms: 2100,
              retrieval: {
                selected_paper_count: 2,
                chunked_paper_count: 1,
                abstract_fallback_paper_count: 1,
                insufficient_paper_count: 0,
                total_retrieved_sources: 2,
                per_paper_source_counts: { 1: 1, 2: 1 },
                deduplicated_chunks_removed: 0,
                truncated_source_count: 0,
                context_char_count: 1800,
              },
            },
          }
        : null,
    warnings:
      status === 'insufficient_evidence'
        ? ['Paper 1 has no chunked PDF and include_abstract_fallback is disabled.']
        : [],
    diagnostics: {
      provider: 'openrouter',
      model: 'openrouter/free',
      is_mock: false,
      prompt_version: 'synthesis-v1.0',
      max_tokens_budget: 2400,
      repair_attempts_used: 0,
      usage: null,
      duration_ms: 500,
      retrieval: {
        selected_paper_count: 2,
        chunked_paper_count: status === 'completed' ? 1 : 0,
        abstract_fallback_paper_count: status === 'completed' ? 1 : 0,
        insufficient_paper_count: status === 'completed' ? 0 : 2,
        total_retrieved_sources: status === 'completed' ? 2 : 0,
        per_paper_source_counts: {},
        deduplicated_chunks_removed: 0,
        truncated_source_count: 0,
        context_char_count: 0,
      },
    },
  }
}

describe('Version 1.0 Phase 5 Frontend Synthesis Integration', () => {
  let viteServer

  before(async () => {
    viteServer = await createServer({
      root: FRONTEND_ROOT,
      logLevel: 'silent',
      server: { middlewareMode: true, watch: null },
      appType: 'custom',
    })
  })

  after(async () => {
    if (viteServer) {
      await viteServer.close()
    }
  })

  it('researchAnalysisApi matches exact backend contracts, timeouts, cancellation, and error normalization', async () => {
    const apiMod = await viteServer.ssrLoadModule('/src/api/researchAnalysisApi.js')
    const clientMod = await viteServer.ssrLoadModule('/src/api/client.js')
    const originalFetch = globalThis.fetch
    const recorded = []

    try {
      // 1. POST /api/v1/projects/7/research-analysis
      globalThis.fetch = async (url, init) => {
        recorded.push({ url, init })
        return new Response(JSON.stringify(makeSampleAnalysisResponse()), {
          status: 201,
          headers: { 'Content-Type': 'application/json' },
        })
      }

      const started = await apiMod.startResearchAnalysis(7, {
        research_goal: 'Evaluate hybrid retrieval',
        paper_ids: [1, 2],
        include_abstract_fallback: true,
      })
      assert.equal(started.analysis_id, 42)
      assert.equal(recorded[0].url, '/api/v1/projects/7/research-analysis')
      assert.equal(recorded[0].init.method, 'POST')
      assert.deepEqual(JSON.parse(recorded[0].init.body), {
        research_goal: 'Evaluate hybrid retrieval',
        include_abstract_fallback: true,
        paper_ids: [1, 2],
      })

      // 2. GET detail, LIST history, DELETE record
      globalThis.fetch = async (url, init) => {
        recorded.push({ url, init })
        if (init.method === 'DELETE') {
          return new Response(null, { status: 204 })
        }
        return new Response(JSON.stringify({ id: 42, items: [], total: 0 }), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        })
      }

      await apiMod.getResearchAnalysis(42)
      await apiMod.listProjectResearchAnalyses(7, { skip: 0, limit: 10 })
      const delResult = await apiMod.deleteResearchAnalysis(42)
      assert.equal(delResult, null)
      assert.equal(recorded[1].url, '/api/v1/research-analyses/42')
      assert.equal(recorded[2].url, '/api/v1/projects/7/research-analyses?skip=0&limit=10')
      assert.equal(recorded[3].url, '/api/v1/research-analyses/42')
      assert.equal(recorded[3].init.method, 'DELETE')

      // 3. Backend HTTP 504 timeout and HTTP 502 provider errors map into ApiError cleanly
      globalThis.fetch = async () =>
        new Response(
          JSON.stringify({
            detail: 'Research synthesis timed out after 60.0s waiting for LLM response.',
          }),
          { status: 504, headers: { 'Content-Type': 'application/json' } },
        )

      await assert.rejects(
        () =>
          apiMod.startResearchAnalysis(7, {
            research_goal: 'Trigger timeout',
            paper_ids: [1],
            include_abstract_fallback: false,
          }),
        (err) => err instanceof clientMod.ApiError && err.status === 504 && /timed out/.test(err.message),
      )

      globalThis.fetch = async () =>
        new Response(
          JSON.stringify({ detail: 'LLM provider failed during research synthesis.' }),
          { status: 502, headers: { 'Content-Type': 'application/json' } },
        )

      await assert.rejects(
        () => apiMod.getResearchAnalysis(999),
        (err) => err instanceof clientMod.ApiError && err.status === 502,
      )

      // 4. Caller AbortController cancellation surfaces isAborted cleanly
      const abortCtrl = new AbortController()
      abortCtrl.abort()
      await assert.rejects(
        () =>
          apiMod.startResearchAnalysis(
            7,
            { research_goal: 'Cancelled run', paper_ids: [1] },
            { signal: abortCtrl.signal },
          ),
        (err) => err instanceof clientMod.ApiError && err.isAborted === true,
      )
    } finally {
      globalThis.fetch = originalFetch
    }
  })

  it('renders all 7 synthesis sections, trusted metadata, abstract-only markers, limitation split, and unverified gaps', async () => {
    const { ResearchResultsPage } = await viteServer.ssrLoadModule('/src/pages/ResearchResultsPage.jsx')
    const { MemoryRouter, Routes, Route } = await viteServer.ssrLoadModule('react-router-dom')

    const completedPayload = makeSampleAnalysisResponse({
      status: 'completed',
      withBadCitationStatement: true,
    })

    const html = renderToStaticMarkup(
      React.createElement(
        MemoryRouter,
        {
          initialEntries: [
            {
              pathname: '/projects/7/research-analysis/42',
              state: { analysisResponse: completedPayload },
            },
          ],
        },
        React.createElement(
          Routes,
          null,
          React.createElement(Route, {
            path: '/projects/:projectId/research-analysis/:analysisId',
            element: React.createElement(ResearchResultsPage),
          }),
        ),
      ),
    )

    assert.match(html, /1\. Executive Summary/)
    assert.match(html, /2\. Individual Paper Analyses/)
    assert.match(html, /3\. Methodology Comparison/)
    assert.match(html, /4\. Findings and Results Comparison/)
    assert.match(html, /5\. Limitations/)
    assert.match(html, /6\. Potential Research Gaps/)
    assert.match(html, /7\. Structured Literature Review/)
    assert.match(html, /Referenced Evidence &amp; Source Excerpts/)

    // Trusted metadata & evidence badges
    assert.match(html, /Dr\. Ada Lovelace/)
    assert.match(html, /ACL Findings/)
    assert.match(html, /Full-text evidence/)
    assert.match(html, /Abstract-only evidence/)
    assert.match(html, /PAPER-2-ABS-1 · Abstract Only/)
    assert.match(html, /Not reported/) // null reported_metrics never fabricated

    // Author vs AI limitations + Unverified gap + Ungrounded citation guard
    assert.match(html, /Author-Reported Limitations/)
    assert.match(html, /AI Interpretations &amp; Caveats/)
    assert.match(html, /AI Interpretation/)
    assert.match(html, /Unverified Hypothesis \(Not a verified finding\)/)
    assert.match(html, /Unverified — missing source citation/)

    // Responsive containers & actions
    assert.match(html, /overflow-x-auto/)
    assert.match(html, /Delete Analysis Record/)
    assert.match(html, /Analysis History/)
  })

  it('renders insufficient_evidence, failed, reloading, and invalid analysis ID states cleanly', async () => {
    const { ResearchResultsPage } = await viteServer.ssrLoadModule('/src/pages/ResearchResultsPage.jsx')
    const { MemoryRouter, Routes, Route } = await viteServer.ssrLoadModule('react-router-dom')

    const insufficientHtml = renderToStaticMarkup(
      React.createElement(
        MemoryRouter,
        {
          initialEntries: [
            {
              pathname: '/projects/7/research-analysis/43',
              state: {
                analysisResponse: {
                  ...makeSampleAnalysisResponse({ status: 'insufficient_evidence' }),
                  analysis_id: 43,
                },
              },
            },
          ],
        },
        React.createElement(
          Routes,
          null,
          React.createElement(Route, {
            path: '/projects/:projectId/research-analysis/:analysisId',
            element: React.createElement(ResearchResultsPage),
          }),
        ),
      ),
    )
    assert.match(insufficientHtml, /Insufficient paper evidence to run synthesis/)
    assert.match(insufficientHtml, /include_abstract_fallback is disabled/)

    const failedHtml = renderToStaticMarkup(
      React.createElement(
        MemoryRouter,
        {
          initialEntries: [
            {
              pathname: '/projects/7/research-analysis/44',
              state: {
                analysisResponse: {
                  ...makeSampleAnalysisResponse({
                    status: 'failed',
                    errorMessage: 'OpenRouter rate limit exceeded (HTTP 429).',
                  }),
                  analysis_id: 44,
                },
              },
            },
          ],
        },
        React.createElement(
          Routes,
          null,
          React.createElement(Route, {
            path: '/projects/:projectId/research-analysis/:analysisId',
            element: React.createElement(ResearchResultsPage),
          }),
        ),
      ),
    )
    assert.match(failedHtml, /Research analysis could not be completed/)
    assert.match(failedHtml, /OpenRouter rate limit exceeded/)

    // Reloading direct URL without navigation state triggers loading skeleton cleanly
    const reloadHtml = renderToStaticMarkup(
      React.createElement(
        MemoryRouter,
        { initialEntries: ['/projects/7/research-analysis/42'] },
        React.createElement(
          Routes,
          null,
          React.createElement(Route, {
            path: '/projects/:projectId/research-analysis/:analysisId',
            element: React.createElement(ResearchResultsPage),
          }),
        ),
      ),
    )
    assert.match(reloadHtml, /Loading research synthesis report/)

    // Invalid analysis ID in route renders clean validation error
    const invalidIdHtml = renderToStaticMarkup(
      React.createElement(
        MemoryRouter,
        { initialEntries: ['/research-analysis/not-a-number'] },
        React.createElement(
          Routes,
          null,
          React.createElement(Route, {
            path: '/research-analysis/:analysisId',
            element: React.createElement(ResearchResultsPage),
          }),
        ),
      ),
    )
    assert.match(invalidIdHtml, /Invalid analysis link/)
  })

  it('renders synthesis progress panel, SelectedPapersPage, ProjectAnalysesHistoryPage, ConfirmDialog, and existing Discover/RecentSearches cleanly', async () => {
    const { AnalysisProgressPanel } = await viteServer.ssrLoadModule(
      '/src/components/analysis/AnalysisProgressPanel.jsx',
    )
    const { ConfirmDialog } = await viteServer.ssrLoadModule(
      '/src/components/common/ConfirmDialog.jsx',
    )
    const { ProjectAnalysesHistoryPage } = await viteServer.ssrLoadModule(
      '/src/pages/ProjectAnalysesHistoryPage.jsx',
    )
    const { SelectedPapersPage } = await viteServer.ssrLoadModule(
      '/src/pages/SelectedPapersPage.jsx',
    )
    const { DiscoverPapersPage } = await viteServer.ssrLoadModule(
      '/src/pages/DiscoverPapersPage.jsx',
    )
    const { RecentSearchesPage } = await viteServer.ssrLoadModule(
      '/src/pages/RecentSearchesPage.jsx',
    )
    const { ProjectProvider } = await viteServer.ssrLoadModule('/src/context/ProjectContext.jsx')
    const { MemoryRouter, Routes, Route } = await viteServer.ssrLoadModule('react-router-dom')

    // SelectedPapersPage Stage D wires both direct synthesis and multi-agent workflow
    const selectedPageSource = fs.readFileSync(
      path.join(FRONTEND_ROOT, 'src/pages/SelectedPapersPage.jsx'),
      'utf8',
    )
    assert.match(selectedPageSource, /startResearchAnalysis/)
    assert.match(selectedPageSource, /executeProjectWorkflow/)
    assert.match(selectedPageSource, /\/research-analysis\//)
    assert.match(selectedPageSource, /resolveWorkflowNavigation/)

    const progressHtml = renderToStaticMarkup(
      React.createElement(AnalysisProgressPanel, {
        activeStage: 'workflow',
        completedStages: { ingest: true, index: true, workflow: false },
        isRunning: true,
      }),
    )
    assert.match(progressHtml, /Synthesizing research findings and literature review/)
    assert.match(progressHtml, /Retrieving balanced paper evidence/)
    assert.doesNotMatch(progressHtml, /multi-agent/)

    const dialogHtml = renderToStaticMarkup(
      React.createElement(ConfirmDialog, {
        open: true,
        title: 'Delete saved research analysis record?',
        message:
          'This deletes only the saved research analysis record from history. Your selected papers, downloaded PDFs, and project workspace will remain intact.',
        confirmLabel: 'Delete Analysis Record',
        onConfirm: () => {},
        onCancel: () => {},
      }),
    )
    assert.match(dialogHtml, /only the saved research analysis record/)
    assert.match(dialogHtml, /selected papers, downloaded PDFs/)

    const historyHtml = renderToStaticMarkup(
      React.createElement(
        MemoryRouter,
        { initialEntries: ['/projects/7/analyses'] },
        React.createElement(
          ProjectProvider,
          null,
          React.createElement(
            Routes,
            null,
            React.createElement(Route, {
              path: '/projects/:projectId/analyses',
              element: React.createElement(ProjectAnalysesHistoryPage),
            }),
          ),
        ),
      ),
    )
    assert.match(historyHtml, /Research Analysis History/)

    const selectedHtml = renderToStaticMarkup(
      React.createElement(
        MemoryRouter,
        { initialEntries: ['/projects/7/selected-papers'] },
        React.createElement(
          ProjectProvider,
          null,
          React.createElement(
            Routes,
            null,
            React.createElement(Route, {
              path: '/projects/:projectId/selected-papers',
              element: React.createElement(SelectedPapersPage),
            }),
          ),
        ),
      ),
    )
    assert.match(selectedHtml, /Review Your Selected Papers/)
    assert.match(selectedHtml, /Analysis History/)

    const discoverNewHtml = renderToStaticMarkup(
      React.createElement(
        MemoryRouter,
        { initialEntries: ['/new-research'] },
        React.createElement(
          ProjectProvider,
          null,
          React.createElement(DiscoverPapersPage, { isNewResearch: true }),
        ),
      ),
    )
    assert.match(discoverNewHtml, /Start New Research/)
    assert.match(discoverNewHtml, /Search Academic Papers/)

    const discoverProjectHtml = renderToStaticMarkup(
      React.createElement(
        MemoryRouter,
        { initialEntries: ['/projects/7/discover'] },
        React.createElement(
          ProjectProvider,
          null,
          React.createElement(
            Routes,
            null,
            React.createElement(Route, {
              path: '/projects/:projectId/discover',
              element: React.createElement(DiscoverPapersPage),
            }),
          ),
        ),
      ),
    )
    assert.match(discoverProjectHtml, /Discover Research Papers/)

    const recentHtml = renderToStaticMarkup(
      React.createElement(
        MemoryRouter,
        { initialEntries: ['/recent-searches'] },
        React.createElement(
          ProjectProvider,
          null,
          React.createElement(RecentSearchesPage),
        ),
      ),
    )
    assert.match(recentHtml, /Recent Searches/)
  })
})
