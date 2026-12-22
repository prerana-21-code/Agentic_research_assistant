import { BrowserRouter, Link, Navigate, Route, Routes, useParams } from 'react-router-dom'
import { ErrorBoundary } from './components/common/ErrorBoundary'
import { AppShell } from './components/layout/AppShell'
import { ProjectProvider } from './context/ProjectContext'
import { DiscoverPapersPage } from './pages/DiscoverPapersPage'
import { HomePage } from './pages/HomePage'
import { ProjectAnalysesHistoryPage } from './pages/ProjectAnalysesHistoryPage'
import { RecentSearchesPage } from './pages/RecentSearchesPage'
import { ResearchResultsPage } from './pages/ResearchResultsPage'
import { SelectedPapersPage } from './pages/SelectedPapersPage'
import { SettingsPage } from './pages/SettingsPage'
import { WorkflowResultsPage } from './pages/WorkflowResultsPage'

function RedirectProjectToDiscover() {
  const { projectId } = useParams()
  return <Navigate to={`/projects/${projectId}/discover`} replace />
}

function NotFoundPage() {
  return (
    <div className="mx-auto max-w-2xl rounded-2xl border border-slate-200 bg-white p-8 text-center shadow-sm">
      <h1 className="text-xl font-bold text-slate-900">Page Not Found</h1>
      <p className="mt-2 text-sm text-slate-600">
        The page you requested could not be found.
      </p>
      <Link
        to="/"
        className="mt-4 inline-block rounded-xl bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-700"
      >
        Return to Home
      </Link>
    </div>
  )
}

export default function App() {
  return (
    <ErrorBoundary>
      <BrowserRouter>
        <ProjectProvider>
          <Routes>
            <Route element={<AppShell />}>
              <Route path="/" element={<HomePage />} />
              <Route path="/new-research" element={<DiscoverPapersPage isNewResearch />} />
              <Route path="/recent-searches" element={<RecentSearchesPage />} />
              <Route path="/settings" element={<SettingsPage />} />
              <Route path="/discover" element={<DiscoverPapersPage />} />
              <Route path="/projects/:projectId/discover" element={<DiscoverPapersPage />} />
              <Route path="/projects/:projectId/selected-papers" element={<SelectedPapersPage />} />
              <Route
                path="/projects/:projectId/analyses"
                element={<ProjectAnalysesHistoryPage />}
              />
              <Route
                path="/projects/:projectId/research-analysis/:analysisId"
                element={<ResearchResultsPage />}
              />
              <Route path="/research-analysis/:analysisId" element={<ResearchResultsPage />} />
              <Route
                path="/projects/:projectId/workflows/:workflowId"
                element={<WorkflowResultsPage />}
              />
              <Route path="/workflows/:workflowId" element={<WorkflowResultsPage />} />
              <Route path="/dashboard" element={<Navigate to="/" replace />} />
              <Route path="/projects" element={<Navigate to="/new-research" replace />} />
              <Route path="/projects/:projectId" element={<RedirectProjectToDiscover />} />
              <Route path="*" element={<NotFoundPage />} />
            </Route>
          </Routes>
        </ProjectProvider>
      </BrowserRouter>
    </ErrorBoundary>
  )
}
