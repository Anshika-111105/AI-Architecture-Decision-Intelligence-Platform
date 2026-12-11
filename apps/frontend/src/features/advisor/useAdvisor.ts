import { useMutation } from '@tanstack/react-query'
import { api } from '../../lib/api'
import type { AdvisorResponse } from '../../types/proposed'

export interface AdvisorQuery {
  question: string
  project_id?: string
}

// POST + useMutation: asking a question is an action the user triggers, not data to keep fresh.
export const useAdvisor = () =>
  useMutation({
    mutationFn: (input: string | AdvisorQuery) => {
      const payload = typeof input === 'string' ? { question: input } : input
      return api<AdvisorResponse>('/advisor', { method: 'POST', body: JSON.stringify(payload) })
    },
  })