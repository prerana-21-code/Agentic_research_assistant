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

function makeWorkflowResponse() {
  return {
    workflow_id: 12,
    project_id: 7,
    status: 'completed',
    created_at: '2026-12-17T00:00:00Z',
    result: {
      status: 'completed',
      project_id: 7,
      research_goal: 'Compare hybrid retrieval methods',
      selected_paper_ids: [1, 2],
      paper_analyses: [],
      literature_review: { title: 'Hybrid Retrieval Review' },
      registered_evidence_count: 3,
    },
  }
}

describe('Version 2.0 Multi-Agent Workflow Frontend Integration', () => {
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

  it('offers both direct synthesis and multi-agent workflow choices and preserves the direct button', async () => {
    const { AnalysisLaunchButtons } = await viteServer.ssrLoadModule(
      '/src/components/analysis/AnalysisLaunchButtons.jsx',
    )

    const html = renderToStaticMarkup(
      React.createElement(AnalysisLaunchButtons, {
        isRunning: false,
        runMode: 'direct',
        exceedsPaperLimit: false,
        onStartDirect: () => {},
        onStartWorkflow: () => {},
      }),
    )

    assert.match(html, /Start Research Analysis/)
    assert.match(html, /Multi-agent Research Workflow/)
    assert.match(html, /bg-indigo-600/)
    assert.doesNotMatch(html, /disabled=""/)
    assert.doesNotMatch(html, /Running Multi-agent Workflow/)
  })

  it('shows a loading state and disables both choices while the multi-agent workflow runs', async () => {
    const { AnalysisLaunchButtons } = await viteServer.ssrLoadModule(
      '/src/components/analysis/AnalysisLaunchButtons.jsx',
    )
    const { AnalysisProgressPanel } = await viteServer.ssrLoadModule(
      '/src/components/analysis/AnalysisProgressPanel.jsx',
    )

    const loadingHtml = renderToStaticMarkup(
      React.createElement(AnalysisLaunchButtons, {
        isRunning: true,
        runMode: 'workflow',
        exceedsPaperLimit: false,
        onStartDirect: () => {},
        onStartWorkflow: () => {},
      }),
    )

    assert.match(loadingHtml, /Running Multi-agent Workflow\.\.\./)
    assert.equal((loadingHtml.match(/disabled=""/g) || []).length, 2)
    assert.doesNotMatch(loadingHtml, /Starting Research Analysis\.\.\./)

    const panelHtml = renderToStaticMarkup(
      React.createElement(AnalysisProgressPanel, {
        activeStage: 'workflow',
        completedStages: { ingest: true, index: true, workflow: false },
        isRunning: true,
        runMode: 'workflow',
      }),
    )

    assert.match(panelHtml, /Running multi-agent research workflow/)
    assert.match(panelHtml, /Planning the research steps/)
    assert.doesNotMatch(panelHtml, /Retrieving balanced paper evidence/)
  })

  it('prevents duplicate submissions with the run lock', async () => {
    const { createRunLock } = await viteServer.ssrLoadModule('/src/utils/workflowNavigation.js')

    const lock = createRunLock()
    assert.equal(lock.isLocked(), false)
    assert.equal(lock.tryAcquire(), true)
    assert.equal(lock.tryAcquire(), false)
    assert.equal(lock.isLocked(), true)
    lock.release()
    assert.equal(lock.isLocked(), false)
    assert.equal(lock.tryAcquire(), true)
  })

  it('resolves successful multi-agent navigation using returned workflow_id and project_id', async () => {
    const { resolveWorkflowNavigation } = await viteServer.ssrLoadModule(
      '/src/utils/workflowNavigation.js',
    )
    const response = makeWorkflowResponse()
    const selectedPapers = [{ paper_id: 1 }, { paper_id: 2 }]

    const navigation = resolveWorkflowNavigation(response, {
      projectId: 7,
      selectedPapers,
    })

    assert.equal(navigation.path, '/projects/7/workflows/12')
    assert.equal(navigation.state.workflowResponse, response)
    assert.deepEqual(navigation.state.selectedPapersSnapshot, selectedPapers)

    // Uses workflow project_id when present, falls back to route project id.
    const fallbackNavigation = resolveWorkflowNavigation(
      { workflow_id: 15 },
      { projectId: 9, selectedPapers: [] },
    )
    assert.equal(fallbackNavigation.path, '/projects/9/workflows/15')

    assert.throws(
      () => resolveWorkflowNavigation({ project_id: 7 }, { projectId: 7 }),
      /did not return a valid workflow ID/,
    )
  })

  it('posts selected project and papers to the workflow endpoint and surfaces API errors', async () => {
    const apiMod = await viteServer.ssrLoadModule('/src/api/analysisApi.js')
    const clientMod = await viteServer.ssrLoadModule('/src/api/client.js')
    const originalFetch = globalThis.fetch
    const recorded = []

    try {
      globalThis.fetch = async (url, init) => {
        recorded.push({ url, init })
        return new Response(JSON.stringify(makeWorkflowResponse()), {
          status: 201,
          headers: { 'Content-Type': 'application/json' },
        })
      }

      const started = await apiMod.executeProjectWorkflow(7, {
        research_goal: 'Compare hybrid retrieval methods',
        paper_ids: [1, 2],
        include_abstract_fallback: true,
      })

      assert.equal(started.workflow_id, 12)
      assert.equal(started.project_id, 7)
      assert.equal(recorded[0].url, '/api/v1/projects/7/workflows')
      assert.equal(recorded[0].init.method, 'POST')
      assert.deepEqual(JSON.parse(recorded[0].init.body), {
        research_goal: 'Compare hybrid retrieval methods',
        paper_ids: [1, 2],
        include_abstract_fallback: true,
      })

      globalThis.fetch = async () =>
        new Response(JSON.stringify({ detail: 'The LLM provider failed during the workflow.' }), {
          status: 502,
          headers: { 'Content-Type': 'application/json' },
        })

      await assert.rejects(
        () =>
          apiMod.executeProjectWorkflow(7, {
            research_goal: 'Compare hybrid retrieval methods',
            paper_ids: [1, 2],
            include_abstract_fallback: false,
          }),
        (err) =>
          err instanceof clientMod.ApiError &&
          err.status === 502 &&
          /LLM provider failed during the workflow/.test(err.message),
      )
    } finally {
      globalThis.fetch = originalFetch
    }
  })

  it('shows a meaningful error when the multi-agent workflow fails', async () => {
    const { AnalysisProgressPanel } = await viteServer.ssrLoadModule(
      '/src/components/analysis/AnalysisProgressPanel.jsx',
    )

    const workflowErrorHtml = renderToStaticMarkup(
      React.createElement(AnalysisProgressPanel, {
        activeStage: null,
        completedStages: { ingest: true, index: true, workflow: false },
        failedStage: 'workflow',
        stageError: { message: 'The LLM provider failed during the workflow.' },
        isRunning: false,
        runMode: 'workflow',
      }),
    )
    assert.match(workflowErrorHtml, /Failed while running multi-agent workflow/)
    assert.match(workflowErrorHtml, /The LLM provider failed during the workflow\./)

    const directErrorHtml = renderToStaticMarkup(
      React.createElement(AnalysisProgressPanel, {
        activeStage: null,
        completedStages: { ingest: true, index: true, workflow: false },
        failedStage: 'workflow',
        stageError: { message: 'Direct synthesis failed.' },
        isRunning: false,
      }),
    )
    assert.match(directErrorHtml, /Failed while running research analysis/)
    assert.doesNotMatch(directErrorHtml, /multi-agent/)
  })

  it('renders clickable workflow history links and keeps direct history separate', async () => {
    const { WorkflowRunLink } = await viteServer.ssrLoadModule(
      '/src/components/workflow/WorkflowRunLink.jsx',
    )
    const { MemoryRouter } = await viteServer.ssrLoadModule('react-router-dom')

    const entry = { id: 12, project_id: 7, query_focus: 'Compare hybrid retrieval' }
    const html = renderToStaticMarkup(
      React.createElement(
        MemoryRouter,
        null,
        React.createElement(
          WorkflowRunLink,
          { projectId: 7, workflow: entry, className: 'history-row' },
          React.createElement('span', null, entry.query_focus),
        ),
      ),
    )

    assert.match(html, /href="\/projects\/7\/workflows\/12"/)
    assert.match(html, /Compare hybrid retrieval/)

    const fallbackHtml = renderToStaticMarkup(
      React.createElement(
        MemoryRouter,
        null,
        React.createElement(
          WorkflowRunLink,
          { projectId: 9, workflow: { id: 15, query_focus: 'Fallback project link' } },
          'Open',
        ),
      ),
    )
    assert.match(fallbackHtml, /href="\/projects\/9\/workflows\/15"/)

    const dashboardSource = fs.readFileSync(
      path.join(FRONTEND_ROOT, 'src/pages/DashboardPage.jsx'),
      'utf8',
    )
    const detailSource = fs.readFileSync(
      path.join(FRONTEND_ROOT, 'src/pages/ProjectDetailPage.jsx'),
      'utf8',
    )
    const directHistorySource = fs.readFileSync(
      path.join(FRONTEND_ROOT, 'src/pages/ProjectAnalysesHistoryPage.jsx'),
      'utf8',
    )

    assert.match(dashboardSource, /WorkflowRunLink/)
    assert.match(detailSource, /WorkflowRunLink/)
    assert.match(directHistorySource, /\/research-analysis\/\$\{item\.id\}/)
  })
})
