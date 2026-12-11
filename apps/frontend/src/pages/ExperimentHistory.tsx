import { useMemo, useState } from 'react'
import DataOriginBadge from '../components/DataOriginBadge'
import { compareRecords, filterRuns, metricNames, NO_FILTERS, sortRuns, type RunFilters, type Sort, type SortKey } from '../features/experiments/runs'
import { useExperiments } from '../features/experiments/useExperiments'
import { RUN_KINDS, RUN_STATUSES, type ExperimentRun } from '../types/proposed'

const fmtDate = (iso: string) => new Date(iso).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' })
const fmtNum = (v: string | number | undefined) => (v === undefined ? 'n/a' : typeof v === 'number' ? v.toLocaleString('en-US', { maximumFractionDigits: 3 }) : v)

export default function ExperimentHistory() {
  const { data, isLoading, error } = useExperiments()
  const [filters, setFilters] = useState<RunFilters>(NO_FILTERS)
  const [sort, setSort] = useState<Sort>({ key: 'started_at', dir: 'desc' })
  const [picked, setPicked] = useState<string[]>([])

  const runs = data ?? []
  const shown = useMemo(() => sortRuns(filterRuns(runs, filters), sort), [runs, filters, sort])
  const chosen = picked.map((id) => runs.find((r) => r.run_id === id)).filter((r): r is ExperimentRun => r !== undefined)

  const toggle = (id: string) =>
    setPicked((p) => (p.includes(id) ? p.filter((x) => x !== id) : p.length >= 2 ? [p[1], id] : [...p, id]))

  const field = 'mt-1 rounded border border-slate-300 bg-white px-2 py-1.5 text-sm'

  return (
    <div className="max-w-6xl">
      <h1 className="text-2xl font-semibold">Experiment History</h1>
      <p className="mt-2 text-sm text-slate-600">
        Every training, simulation and benchmark run. Tick two runs to compare their settings and results side by side.
      </p>

      <div className="mt-6 flex flex-wrap items-end gap-4">
        <div>
          <label htmlFor="f-text" className="block text-sm font-medium">Search by name</label>
          <input id="f-text" value={filters.text} onChange={(e) => setFilters({ ...filters, text: e.target.value })} className={field} />
        </div>
        <div>
          <label htmlFor="f-kind" className="block text-sm font-medium">Type</label>
          <select id="f-kind" value={filters.kind} onChange={(e) => setFilters({ ...filters, kind: e.target.value as RunFilters['kind'] })} className={field}>
            <option value="all">All</option>
            {RUN_KINDS.map((k) => <option key={k} value={k}>{k}</option>)}
          </select>
        </div>
        <div>
          <label htmlFor="f-status" className="block text-sm font-medium">Status</label>
          <select id="f-status" value={filters.status} onChange={(e) => setFilters({ ...filters, status: e.target.value as RunFilters['status'] })} className={field}>
            <option value="all">All</option>
            {RUN_STATUSES.map((s) => <option key={s} value={s}>{s}</option>)}
          </select>
        </div>
        <div>
          <label htmlFor="f-sort" className="block text-sm font-medium">Sort by</label>
          <select id="f-sort" value={sort.key} onChange={(e) => setSort({ ...sort, key: e.target.value as SortKey })} className={field}>
            <option value="started_at">Start date</option>
            <option value="name">Name</option>
            {metricNames(runs).map((m) => <option key={m} value={`metric:${m}`}>Metric: {m}</option>)}
          </select>
        </div>
        <button type="button" onClick={() => setSort({ ...sort, dir: sort.dir === 'asc' ? 'desc' : 'asc' })} className="rounded border border-slate-300 bg-white px-3 py-1.5 text-sm">
          {sort.dir === 'asc' ? 'Ascending' : 'Descending'}
        </button>
      </div>

      {isLoading && <p className="mt-6">Loading runs...</p>}
      {error && <p role="alert" className="mt-6 text-red-600">Could not load runs: {error.message}</p>}

      {data && (
        <section className="mt-6 rounded-lg border border-slate-200 bg-white p-4">
          <table className="w-full text-left text-sm">
            <caption className="mb-2 text-left text-xs text-slate-500">{shown.length} of {runs.length} runs. Runs without a result (running or failed) are listed last when sorting by a metric.</caption>
            <thead>
              <tr className="border-b border-slate-200 text-slate-600">
                <th scope="col" className="py-2 pr-2 font-medium">Compare</th>
                <th scope="col" className="py-2 pr-2 font-medium">Run</th>
                <th scope="col" className="py-2 pr-2 font-medium">Type</th>
                <th scope="col" className="py-2 pr-2 font-medium">Status</th>
                <th scope="col" className="py-2 pr-2 font-medium">Started</th>
                <th scope="col" className="py-2 pr-2 font-medium">Data</th>
                <th scope="col" className="py-2 font-medium">Results</th>
              </tr>
            </thead>
            <tbody>
              {shown.map((r) => (
                <tr key={r.run_id} className="border-b border-slate-100 align-top">
                  <td className="py-2 pr-2">
                    <input type="checkbox" checked={picked.includes(r.run_id)} onChange={() => toggle(r.run_id)} aria-label={`Compare ${r.name}`} />
                  </td>
                  <th scope="row" className="py-2 pr-2 font-medium">{r.name}</th>
                  <td className="py-2 pr-2">{r.kind}</td>
                  <td className={`py-2 pr-2 ${r.status === 'failed' ? 'text-red-700' : ''}`}>{r.status}</td>
                  <td className="py-2 pr-2">{fmtDate(r.started_at)}</td>
                  <td className="py-2 pr-2"><DataOriginBadge origin={r.data_origin} /></td>
                  <td className="py-2 tabular-nums">
                    {Object.keys(r.metrics).length === 0 ? <span className="text-slate-500">no results</span> : Object.entries(r.metrics).map(([k, v]) => `${k} ${fmtNum(v)}`).join(' · ')}
                  </td>
                </tr>
              ))}
              {shown.length === 0 && <tr><td colSpan={7} className="py-4 text-slate-500">No runs match these filters.</td></tr>}
            </tbody>
          </table>
        </section>
      )}

      {chosen.length > 0 && (
        <section aria-label="Comparison" className="mt-6 rounded-lg border border-slate-200 bg-white p-4">
          <h2 className="font-medium">Comparison</h2>
          {chosen.length < 2 ? (
            <p className="mt-2 text-sm text-slate-600">Tick one more run to compare it with {chosen[0].name}.</p>
          ) : (
            <>
              <CompareTable title="Settings" a={chosen[0]} b={chosen[1]} pick={(r) => r.params} />
              <CompareTable title="Results" a={chosen[0]} b={chosen[1]} pick={(r) => r.metrics} />
              {chosen[0].data_origin !== chosen[1].data_origin && (
                <p className="mt-3 text-xs text-amber-800">These runs use different kinds of data ({chosen[0].data_origin} and {chosen[1].data_origin}), so their numbers are not directly comparable.</p>
              )}
            </>
          )}
        </section>
      )}
    </div>
  )
}

function CompareTable({ title, a, b, pick }: { title: string; a: ExperimentRun; b: ExperimentRun; pick: (r: ExperimentRun) => Record<string, string | number> }) {
  const rows = compareRecords(pick(a), pick(b))
  if (rows.length === 0) return null
  return (
    <table className="mt-3 w-full text-left text-sm">
      <caption className="mb-1 text-left text-xs font-medium text-slate-600">{title} (differences are marked)</caption>
      <thead>
        <tr className="border-b border-slate-200 text-slate-600">
          <th scope="col" className="py-1 pr-2 font-medium">Name</th>
          <th scope="col" className="py-1 pr-2 font-medium">{a.name}</th>
          <th scope="col" className="py-1 pr-2 font-medium">{b.name}</th>
          <th scope="col" className="py-1 font-medium"><span className="sr-only">Differs</span></th>
        </tr>
      </thead>
      <tbody>
        {rows.map((r) => (
          <tr key={r.name} className={`border-b border-slate-100 ${r.changed ? 'bg-amber-50' : ''}`}>
            <th scope="row" className="py-1 pr-2 font-normal">{r.name}</th>
            <td className="py-1 pr-2 tabular-nums">{fmtNum(r.a)}</td>
            <td className="py-1 pr-2 tabular-nums">{fmtNum(r.b)}</td>
            <td className="py-1 text-xs text-amber-900">{r.changed ? 'differs' : ''}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}