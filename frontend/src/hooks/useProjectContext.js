import { useContext } from 'react'
import { ProjectContext } from '../context/projectContextObj'

export function useProjectContext() {
  const ctx = useContext(ProjectContext)
  if (!ctx) {
    throw new Error('useProjectContext must be used inside ProjectProvider.')
  }
  return ctx
}
