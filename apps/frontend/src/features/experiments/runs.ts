import type { ExperimentRun, RunKind, RunStatus } from '../../types/proposed'

export interface RunFilters {
  kind: RunKind | 'all'
  status: RunStatus | 'all'
  /** Case-insensitive match on run name. */
  text: string
}

export const NO_FILTERS: RunFilters = { kind: 'all', status: 'all', text: '' }

export function filterRuns(runs: ExperimentRun[], f: RunFilters): ExperimentRun[] {
  const q = f.text.trim().toLowerCase()
  return runs.filter(
    (r) => (f.kind === 'all' || r.kind === f.kind) && (f.status === 'all' || r.status === f.status) && (q === '' || r.name.toLowerCase().includes(q)),
  )
}

export type SortKey = 'started_at' | 'name' | `metric:${string}`
export interface Sort {
  key: SortKey
  dir: 'asc' | 'desc'
}

const valueOf = (r: ExperimentRun, key: SortKey): string | number | undefined =>
  key === 'started_at' ? Date.parse(r.started_at) : key === 'name' ? r.name.toLowerCase() : r.metrics[key.slice('metric:'.length)]

/** Sorts a copy. Runs with no value for the sort key (running or failed) always go last. */
export function sortRuns(runs: ExperimentRun[], s: Sort): ExperimentRun[] {
  const sign = s.dir === 'asc' ? 1 : -1
  return [...runs].sort((a, b) => {
    const va = valueOf(a, s.key)
    const vb = valueOf(b, s.key)
    if (va === undefined && vb === undefined) return 0
    if (va === undefined) return 1
    if (vb === undefined) return -1
    return va < vb ? -sign : va > vb ? sign : 0
  })
}

export interface ParamRow {
  name: string
  a: string | number | undefined
  b: string | number | undefined
  changed: boolean
}

/** Side-by-side rows for every param or metric either run has. */
export function compareRecords(a: Record<string, string | number>, b: Record<string, string | number>): ParamRow[] {
  const names = [...new Set([...Object.keys(a), ...Object.keys(b)])].sort()
  return names.map((name) => ({ name, a: a[name], b: b[name], changed: a[name] !== b[name] }))
}

/** All metric names that appear in any run, in a stable order. */
export function metricNames(runs: ExperimentRun[]): string[] {
  return [...new Set(runs.flatMap((r) => Object.keys(r.metrics)))].sort()
}