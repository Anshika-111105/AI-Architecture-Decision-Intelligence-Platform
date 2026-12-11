import { useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { api } from '../../lib/api'

export interface Project {
  id: string
  name: string
  description?: string | null
  created_at: string
}

// Which project is "current" is a per-browser choice, so only its id is stored locally.
// The projects themselves live in the database and come from GET /projects.
const KEY = 'adip.currentProjectId'

function loadId(): string | null {
  try {
    return localStorage.getItem(KEY)
  } catch {
    return null
  }
}

function saveId(id: string) {
  try {
    localStorage.setItem(KEY, id)
  } catch {
    /* storage unavailable: the choice just won't survive a reload */
  }
}

export function useCurrentProject() {
  const queryClient = useQueryClient()
  const [currentId, setCurrentId] = useState<string | null>(loadId)
  const list = useQuery({ queryKey: ['projects'], queryFn: () => api<Project[]>('/projects') })
  const projects = list.data ?? []
  // The API lists newest first, so the fallback is the most recent project.
  const project = projects.find((p) => p.id === currentId) ?? projects[0]

  const createProject = useMutation({
    mutationFn: (v: { name: string; description?: string }) =>
      api<Project>('/projects', { method: 'POST', body: JSON.stringify({ name: v.name.trim(), description: v.description?.trim() || null }) }),
    onSuccess: (p) => {
      saveId(p.id)
      setCurrentId(p.id)
      // Put it in the cache right away so the next page does not briefly show the old list.
      queryClient.setQueryData<Project[]>(['projects'], (old) => [p, ...(old ?? [])])
      void queryClient.invalidateQueries({ queryKey: ['projects'] })
    },
  })

  function selectProject(id: string) {
    saveId(id)
    setCurrentId(id)
  }

  return { project, projects, isLoading: list.isLoading, error: list.error, createProject, selectProject }
}
