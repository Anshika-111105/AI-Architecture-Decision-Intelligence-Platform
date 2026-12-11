import { useQuery } from '@tanstack/react-query'
import { api } from '../../lib/api'
import type { PredictionResult } from '../../types'
import { useCurrentProject } from '../projects/useCurrentProject'

// TanStack Query handles caching, loading and error states for us.
export function usePredictions() {
  const { project, isLoading: projectLoading } = useCurrentProject()
  const query = useQuery({
    queryKey: ['predictions', project?.id ?? null],
    enabled: !projectLoading,
    queryFn: () =>
      api<PredictionResult[]>(project ? `/predictions?project_id=${encodeURIComponent(project.id)}` : '/predictions'),
  })
  return { ...query, isLoading: projectLoading || query.isLoading }
}
