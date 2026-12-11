import { useQuery } from '@tanstack/react-query'
import { api } from '../../lib/api'
import type { ExperimentRun } from '../../types/proposed'

export const useExperiments = () =>
  useQuery({ queryKey: ['experiments'], queryFn: () => api<ExperimentRun[]>('/experiments') })