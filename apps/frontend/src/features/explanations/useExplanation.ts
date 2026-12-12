import { useQuery } from '@tanstack/react-query'
import { api } from '../../lib/api'
import type { ExplainTarget, ExplanationResponse } from '../../types/proposed'

export function useExplanation(architectureId: string | undefined, target: ExplainTarget, projectId?: string) {
  return useQuery({
    queryKey: ['explanation', projectId, architectureId, target],
    queryFn: () =>
      api<ExplanationResponse>(`/explanations?architecture_id=${encodeURIComponent(architectureId ?? '')}&target=${target}${projectId ? `&project_id=${encodeURIComponent(projectId)}` : ''}`),
    enabled: Boolean(architectureId) && Boolean(projectId),
  })
}
