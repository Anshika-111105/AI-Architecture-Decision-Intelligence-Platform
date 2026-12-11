import { useState } from 'react'
import { api } from '../lib/api'
import DataOriginBadge from '../components/DataOriginBadge'

type Input = { rps: number; concurrency: number; replica_count: number; cpu_limit: number; memory_limit: number; service_time_ms: number; duration_seconds: number; seed: number; database: string; cache: string; messaging: string; network_overhead_ms: number; failure_rate_pct: number; autoscaling: boolean; max_replicas: number }
type Result = Input & { data_origin: 'simulated'; offered_rps: number; capacity_rps: number; completed_requests: number; dropped_requests: number; p50_latency_ms: number; p95_latency_ms: number; p99_latency_ms: number; cpu_utilization_pct: number; memory_utilization_pct: number; estimated_cost_per_hour_usd: number; scaled_replica_count: number; queue_wait_p95_ms: number; effective_failure_rate_pct: number; assumptions: string[] }
const initial: Input = { rps: 500, concurrency: 500, replica_count: 3, cpu_limit: 2, memory_limit: 4, service_time_ms: 20, duration_seconds: 60, seed: 42, database: 'postgres', cache: 'none', messaging: 'none', network_overhead_ms: 2, failure_rate_pct: 0, autoscaling: false, max_replicas: 10 }
type NumericKey = 'rps' | 'concurrency' | 'replica_count' | 'cpu_limit' | 'memory_limit' | 'service_time_ms' | 'duration_seconds' | 'seed' | 'network_overhead_ms' | 'failure_rate_pct' | 'max_replicas'
const fields: { key: NumericKey; label: string; min: number; max: number; step?: number }[] = [
  { key: 'rps', label: 'Offered requests/sec', min: 1, max: 1000000 }, { key: 'concurrency', label: 'Concurrent users', min: 1, max: 1000000 },
  { key: 'replica_count', label: 'Replicas', min: 1, max: 256 }, { key: 'cpu_limit', label: 'vCPU per replica', min: 0.1, max: 128, step: 0.1 },
  { key: 'memory_limit', label: 'Memory per replica (GB)', min: 0.1, max: 1024, step: 0.1 }, { key: 'service_time_ms', label: 'Mean service time (ms)', min: 0.1, max: 60000, step: 0.1 },
  { key: 'duration_seconds', label: 'Duration (seconds)', min: 1, max: 3600 }, { key: 'seed', label: 'Random seed', min: 0, max: 4294967295 },
  { key: 'network_overhead_ms', label: 'Network overhead (ms)', min: 0, max: 1000, step: 0.1 }, { key: 'failure_rate_pct', label: 'Base failure rate (%)', min: 0, max: 50, step: 0.1 },
  { key: 'max_replicas', label: 'Autoscaling replica limit', min: 1, max: 256 },
]

export default function SimulationConfiguration() {
  const [input, setInput] = useState(initial)
  const [result, setResult] = useState<Result | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  async function run() {
    setBusy(true); setError('')
    try { setResult(await api<Result>('/simulations/run', { method: 'POST', body: JSON.stringify(input) })) }
    catch (e) { setError(e instanceof Error ? e.message : 'Simulation failed') }
    finally { setBusy(false) }
  }
  const selectField = (key: 'database' | 'cache' | 'messaging', label: string, options: string[]) => <label key={key} className="text-sm font-medium">{label}<select aria-label={label} value={input[key]} onChange={e => setInput({ ...input, [key]: e.target.value })} className="mt-1 block w-full rounded border border-slate-300 bg-white px-2 py-1.5">{options.map(v => <option key={v}>{v}</option>)}</select></label>
  return <main className="max-w-5xl">
    <div className="flex items-center gap-3"><h1 className="text-2xl font-semibold">Simulation Configuration</h1>{result && <DataOriginBadge origin={result.data_origin} />}</div>
    <p className="mt-2 text-sm text-slate-600">Explore how a seeded queueing approximation responds to workload and capacity changes. Outputs are simulated estimates, not measured benchmarks.</p>
    <section aria-label="Simulation inputs" className="mt-6 grid gap-4 rounded-lg border border-slate-200 bg-white p-4 sm:grid-cols-2 lg:grid-cols-3">
      {fields.map(f => <label key={f.key} className="text-sm font-medium">{f.label}<input aria-label={f.label} type="number" min={f.min} max={f.max} step={f.step ?? 1} value={input[f.key]} onChange={e => setInput({ ...input, [f.key]: Number(e.target.value) })} className="mt-1 block w-full rounded border border-slate-300 px-2 py-1.5" /></label>)}
      {selectField('database', 'Database', ['postgres','mysql','mongodb','dynamodb','cassandra','redis_only','none'])}{selectField('cache', 'Cache', ['none','redis','memcached','hazelcast'])}{selectField('messaging', 'Messaging', ['none','kafka','rabbitmq','aws_sqs','nats'])}
      <label className="flex items-center gap-2 text-sm font-medium"><input type="checkbox" checked={input.autoscaling} onChange={e => setInput({ ...input, autoscaling: e.target.checked })} />Enable instant autoscaling</label>
      <div className="flex items-end"><button type="button" disabled={busy} onClick={run} className="rounded bg-teal-700 px-4 py-2 text-sm font-medium text-white disabled:opacity-50">{busy ? 'Running…' : 'Run simulation'}</button></div>
    </section>
    {error && <p role="alert" className="mt-4 text-sm text-red-700">Could not run simulation: {error}</p>}
    {result && <section aria-label="Simulation results" className="mt-6 rounded-lg border border-slate-200 bg-white p-4"><h2 className="font-semibold">Results</h2><dl className="mt-3 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">{[
      ['Capacity', `${result.capacity_rps.toFixed(1)} req/s`], ['Completed', result.completed_requests.toLocaleString()], ['Dropped', result.dropped_requests.toLocaleString()], ['p50 latency', `${result.p50_latency_ms.toFixed(1)} ms`], ['p95 latency', `${result.p95_latency_ms.toFixed(1)} ms`], ['p99 latency', `${result.p99_latency_ms.toFixed(1)} ms`], ['Queue wait p95', `${result.queue_wait_p95_ms.toFixed(1)} ms`], ['CPU utilization', `${result.cpu_utilization_pct.toFixed(1)}%`], ['Memory utilization', `${result.memory_utilization_pct.toFixed(1)}%`], ['Estimated cost', `$${result.estimated_cost_per_hour_usd.toFixed(2)}/hr`], ['Replicas used', result.scaled_replica_count], ['Effective failure rate', `${result.effective_failure_rate_pct.toFixed(2)}%`], ['Seed / duration', `${result.seed} / ${result.duration_seconds}s`],
    ].map(([k,v]) => <div key={k}><dt className="text-xs text-slate-500">{k}</dt><dd className="text-lg font-medium">{v}</dd></div>)}</dl><h3 className="mt-5 font-medium">Assumptions</h3><ul className="mt-2 list-disc pl-5 text-sm text-slate-600">{result.assumptions.map(a => <li key={a}>{a}</li>)}</ul></section>}
  </main>
}
