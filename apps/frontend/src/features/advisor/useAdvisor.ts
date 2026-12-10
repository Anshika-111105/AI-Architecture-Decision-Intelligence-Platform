import { useMutation } from '@tanstack/react-query'
import { api } from '../../lib/api'
import type { AdvisorResponse } from '../../types/proposed'

// POST + useMutation: asking a question is an action the user triggers, not data to keep fresh.
export const useAdvisor = () =>
  useMutation({
    mutationFn: (question: string) => api<AdvisorResponse>('/advisor', { method: 'POST', body: JSON.stringify({ question }) }),
  })