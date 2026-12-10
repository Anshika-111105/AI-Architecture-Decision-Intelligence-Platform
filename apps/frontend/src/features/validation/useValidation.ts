import { useQuery } from '@tanstack/react-query'
import { api } from '../../lib/api'
import type { ValidationResponse } from '../../types/proposed'

export const useValidation = () =>
  useQuery({ queryKey: ['validation'], queryFn: () => api<ValidationResponse>('/validation') })