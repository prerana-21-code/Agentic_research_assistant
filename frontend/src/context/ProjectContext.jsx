import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { listProjects, listProjectSearchHistory } from '../api/projectsApi'
import { useApiQuery } from '../hooks/useApiQuery'
import { ProjectContext } from './projectContextObj'

const STORAGE_KEY = 'research_assistant_active_project_id'

export function ProjectProvider({ children }) {
  const [activeProjectId, setActiveProjectIdState] = useState(() => {
    try {
      const saved = window.localStorage.getItem(STORAGE_KEY)
      const parsed = saved ? Number(saved) : null
      return Number.isInteger(parsed) && parsed > 0 ? parsed : null
    } catch {
      return null
    }
  })

  const projectsQuery = useApiQuery(
    (signal) => listProjects({ skip: 0, limit: 100, signal }),
    [],
  )

  const projects = useMemo(
    () => projectsQuery.data?.items || [],
    [projectsQuery.data],
  )

  const [recentSearches, setRecentSearches] = useState([])
  const [recentSearchesLoading, setRecentSearchesLoading] = useState(false)
  const [recentSearchesError, setRecentSearchesError] = useState(null)
  const [historyRefreshTick, setHistoryRefreshTick] = useState(0)
  const historyAbortRef = useRef(null)

  const refreshRecentSearches = useCallback(() => {
    setHistoryRefreshTick((tick) => tick + 1)
  }, [])

  useEffect(() => {
    if (projectsQuery.loading) return

    if (historyAbortRef.current) {
      historyAbortRef.current.abort()
    }

    if (projects.length === 0) {
      setRecentSearches([])
      setRecentSearchesError(null)
      setRecentSearchesLoading(false)
      return undefined
    }

    const controller = new AbortController()
    historyAbortRef.current = controller
    setRecentSearchesLoading(true)
    setRecentSearchesError(null)

    const projectNameById = new Map(projects.map((p) => [p.id, p.name]))

    Promise.allSettled(
      projects.slice(0, 25).map((project) =>
        listProjectSearchHistory(project.id, {
          skip: 0,
          limit: 20,
          signal: controller.signal,
        }),
      ),
    )
      .then((results) => {
        if (controller.signal.aborted) return

        const collected = []
        let hadFailure = false

        for (const result of results) {
          if (result.status === 'fulfilled' && Array.isArray(result.value)) {
            for (const entry of result.value) {
              collected.push({
                ...entry,
                project_name: projectNameById.get(entry.project_id) || 'Research Workspace',
              })
            }
          } else if (result.status === 'rejected' && !result.reason?.isAborted) {
            hadFailure = true
          }
        }

        collected.sort((a, b) => {
          const timeA = Date.parse(a.searched_at || '') || 0
          const timeB = Date.parse(b.searched_at || '') || 0
          return timeB - timeA
        })

        setRecentSearches(collected)
        if (collected.length === 0 && hadFailure) {
          setRecentSearchesError(new Error('Could not load recent searches.'))
        }
      })
      .finally(() => {
        if (historyAbortRef.current === controller) {
          historyAbortRef.current = null
        }
        if (!controller.signal.aborted) {
          setRecentSearchesLoading(false)
        }
      })

    return () => {
      controller.abort()
    }
  }, [projects, projectsQuery.loading, historyRefreshTick])

  const setActiveProjectId = useCallback((nextId) => {
    const normalized = nextId && Number(nextId) > 0 ? Number(nextId) : null
    setActiveProjectIdState(normalized)
    try {
      if (normalized) {
        window.localStorage.setItem(STORAGE_KEY, String(normalized))
      } else {
        window.localStorage.removeItem(STORAGE_KEY)
      }
    } catch {
      // Ignore storage failures in restricted browser environments.
    }
  }, [])

  // Keep activeProjectId valid when projects load or a project is deleted.
  useEffect(() => {
    if (projectsQuery.loading || projectsQuery.error) return
    if (projects.length === 0) {
      if (activeProjectId !== null) setActiveProjectId(null)
      return
    }
    const stillExists = projects.some((p) => p.id === activeProjectId)
    if (!stillExists) {
      setActiveProjectId(projects[0].id)
    }
  }, [projects, projectsQuery.loading, projectsQuery.error, activeProjectId, setActiveProjectId])

  const activeProject = useMemo(
    () => projects.find((p) => p.id === activeProjectId) || null,
    [projects, activeProjectId],
  )

  const value = useMemo(
    () => ({
      projects,
      totalProjects: projectsQuery.data?.total ?? 0,
      projectsLoading: projectsQuery.loading,
      projectsError: projectsQuery.error,
      refreshProjects: projectsQuery.refetch,
      activeProjectId,
      activeProject,
      setActiveProjectId,
      recentSearches,
      recentSearchesLoading,
      recentSearchesError,
      refreshRecentSearches,
    }),
    [
      projects,
      projectsQuery.data,
      projectsQuery.loading,
      projectsQuery.error,
      projectsQuery.refetch,
      activeProjectId,
      activeProject,
      setActiveProjectId,
      recentSearches,
      recentSearchesLoading,
      recentSearchesError,
      refreshRecentSearches,
    ],
  )

  return <ProjectContext.Provider value={value}>{children}</ProjectContext.Provider>
}
