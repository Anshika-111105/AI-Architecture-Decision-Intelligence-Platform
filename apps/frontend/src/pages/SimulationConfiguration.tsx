import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { api } from '../lib/api'
import DataOriginBadge from '../components/DataOriginBadge'
import { useCurrentProject } from '../features/projects/useCurrentProject'

type Architecture = { id: string; project_id: string; architecture: { architecture_id: string; architecture_pattern: string } }
type SimulationResult = {
  run_id: string; architecture_id: string; scenario: string; engine_version: string; data_origin: 'simulated'; is_simulated: boolean
  seed: number; replications: number; duration_sec: number; target_rps: number; scale_factor: number
  metrics: Record<string, number>
  uncertainty: Record<string, { mean: number; std: number; ci_lower: number; ci_upper: number; min_val: number; max_val: number }>
  bottleneck: { primary_bottleneck_id?: string | null; primary_bottleneck_type?: string | null; saturation_reason: string; max_utilization_pct: number }
  assumptions: string[]
}

const SCENARIOS = [
  ['steady', 'Steady traffic'], ['gradual_growth', 'Gradual growth'], ['traffic_spike', 'Traffic spike'], ['peak_hour', 'Peak hour'], ['diurnal', 'Daily traffic cycle'],
]
const LABELS: Record<string, string> = {
  p50: 'p50 latency', p95: 'p95 latency', p99: 'p99 latency', throughput: 'Throughput', cpu_utilization: 'CPU utilization',
  memory_utilization: 'Memory utilization', error_rate: 'Error rate', failed_requests: 'Failed requests', completed_requests: 'Completed requests',
  avg_queue_length: 'Average queue length', avg_wait_ms: 'Average queue wait',
}
const fmt = (key: string, value: number) => `${value.toLocaleString('en-US', { maximumFractionDigits: 2 })}${key.match(/p\d+|wait_ms/) ? ' ms' : key.includes('utilization') || key === 'error_rate' ? '%' : ''}`

export default function SimulationConfiguration() {
  const { project, projects, isLoading: projectsLoading, error: projectsError, selectProject } = useCurrentProject()
  const [architectureId, setArchitectureId] = useState('')
  const [scenario, setScenario] = useState('steady')
  const [duration, setDuration] = useState(30)
  const [replications, setReplications] = useState(5)
  const [seed, setSeed] = useState(42)
  const [spike, setSpike] = useState(2.5)
  const [growth, setGrowth] = useState(0.5)
  const [result, setResult] = useState<SimulationResult | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const architectures = useQuery({
    queryKey: ['simulation-architectures', project?.id],
    enabled: Boolean(project),
    queryFn: () => api<Architecture[]>(`/architectures?project_id=${encodeURIComponent(project!.id)}`),
  })
  const options = architectures.data ?? []
  const selected = options.find(a => a.id === architectureId) ?? options[0]

  async function run() {
    if (!project || !selected) return
    setBusy(true); setError('')
    try {
      const data = await api<SimulationResult>('/simulation/run', { method: 'POST', body: JSON.stringify({
        project_id: project.id, architecture_id: selected.id, scenario_type: scenario,
        duration_sec: duration, replications, random_seed: seed, spike_multiplier: spike, growth_rate: growth,
      }) })
      setResult(data)
    } catch (e) { setError(e instanceof Error ? e.message : 'Simulation failed') }
    finally { setBusy(false) }
  }

  return <main className="max-w-5xl">
    <div className="flex flex-wrap items-center gap-3"><h1 className="text-2xl font-semibold">Simulation Configuration</h1>{result && <DataOriginBadge origin={result.data_origin} />}</div>
    <p className="mt-2 text-sm text-slate-600">Run the Phase 7 discrete-event simulator against a saved architecture and its project workload. Results are simulated estimates with replication uncertainty, not measured benchmarks.</p>
    {projectsLoading && <p className="mt-5">Loading projects…</p>}
    {(projectsError || architectures.error) && <p role="alert" className="mt-4 text-red-700">Could not load project data: {(projectsError ?? architectures.error)?.message}</p>}
    {!projectsLoading && projects.length === 0 && <p className="mt-5 rounded border border-amber-300 bg-amber-50 p-3 text-sm">Create a project, save its requirements, and add an architecture before running a simulation.</p>}
    {projects.length > 0 && <section aria-label="Simulation inputs" className="mt-6 grid gap-4 rounded-lg border border-slate-200 bg-white p-4 sm:grid-cols-2 lg:grid-cols-3">
      <label className="text-sm font-medium">Project<select aria-label="Project" value={project?.id ?? ''} onChange={e => { selectProject(e.target.value); setArchitectureId(''); setResult(null) }} className="mt-1 block w-full rounded border border-slate-300 bg-white px-2 py-1.5">{projects.map(p => <option key={p.id} value={p.id}>{p.name}</option>)}</select></label>
      <label className="text-sm font-medium">Saved architecture<select aria-label="Saved architecture" value={selected?.id ?? ''} onChange={e => { setArchitectureId(e.target.value); setResult(null) }} disabled={!options.length} className="mt-1 block w-full rounded border border-slate-300 bg-white px-2 py-1.5">{options.map(a => <option key={a.id} value={a.id}>{a.architecture.architecture_id} · {a.architecture.architecture_pattern}</option>)}</select></label>
      <label className="text-sm font-medium">Traffic scenario<select aria-label="Traffic scenario" value={scenario} onChange={e => setScenario(e.target.value)} className="mt-1 block w-full rounded border border-slate-300 bg-white px-2 py-1.5">{SCENARIOS.map(([v,l]) => <option key={v} value={v}>{l}</option>)}</select></label>
      <label className="text-sm font-medium">Duration (seconds)<input aria-label="Duration (seconds)" type="number" min={1} max={300} value={duration} onChange={e => setDuration(Number(e.target.value))} className="mt-1 block w-full rounded border border-slate-300 px-2 py-1.5" /></label>
      <label className="text-sm font-medium">Replications<input aria-label="Replications" type="number" min={1} max={20} value={replications} onChange={e => setReplications(Number(e.target.value))} className="mt-1 block w-full rounded border border-slate-300 px-2 py-1.5" /></label>
      <label className="text-sm font-medium">Random seed<input aria-label="Random seed" type="number" min={0} value={seed} onChange={e => setSeed(Number(e.target.value))} className="mt-1 block w-full rounded border border-slate-300 px-2 py-1.5" /></label>
      {(scenario === 'traffic_spike' || scenario === 'peak_hour') && <label className="text-sm font-medium">Spike multiplier<input aria-label="Spike multiplier" type="number" min={1} max={20} step={0.1} value={spike} onChange={e => setSpike(Number(e.target.value))} className="mt-1 block w-full rounded border border-slate-300 px-2 py-1.5" /></label>}
      {scenario === 'gradual_growth' && <label className="text-sm font-medium">Growth fraction<input aria-label="Growth fraction" type="number" min={0} max={5} step={0.1} value={growth} onChange={e => setGrowth(Number(e.target.value))} className="mt-1 block w-full rounded border border-slate-300 px-2 py-1.5" /></label>}
      <div className="flex items-end"><button type="button" disabled={busy || !selected} onClick={run} className="rounded bg-teal-700 px-4 py-2 text-sm font-medium text-white disabled:opacity-50">{busy ? 'Running simulation…' : 'Run full simulation'}</button></div>
      {architectures.isLoading && <p>Loading architectures…</p>}
      {!architectures.isLoading && !options.length && <p className="text-sm text-amber-800">This project has no saved architectures yet.</p>}
    </section>}
    {error && <p role="alert" className="mt-4 text-sm text-red-700">Could not run simulation: {error}</p>}
    {result && <>
      <section aria-label="Simulation results" className="mt-6 rounded-lg border border-slate-200 bg-white p-4">
        <div className="flex flex-wrap items-baseline justify-between gap-2"><h2 className="font-semibold">Simulation results</h2><p className="text-xs text-slate-500">{result.scenario} · {result.replications} replications · seed {result.seed} · engine {result.engine_version}</p></div>
        <p className="mt-1 text-sm text-slate-600">{result.architecture_id} · target {result.target_rps.toLocaleString()} req/s{result.scale_factor < 1 ? ` · event-rate scale factor ${result.scale_factor.toFixed(2)}` : ''}</p>
        <dl className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">{Object.entries(result.metrics).map(([key,value]) => <div key={key}><dt className="text-xs text-slate-500">{LABELS[key] ?? key.replaceAll('_',' ')}</dt><dd className="text-lg font-medium">{fmt(key,value)}</dd></div>)}</dl>
      </section>
      <section aria-label="Bottleneck analysis" className="mt-4 rounded-lg border border-slate-200 bg-white p-4"><h2 className="font-semibold">Bottleneck analysis</h2><p className="mt-2 text-sm">{result.bottleneck.saturation_reason}</p>{result.bottleneck.primary_bottleneck_type && <p className="mt-1 text-sm text-slate-600">Primary bottleneck: {result.bottleneck.primary_bottleneck_type} ({result.bottleneck.primary_bottleneck_id}) · peak utilization {result.bottleneck.max_utilization_pct.toFixed(1)}%</p>}</section>
      {Object.keys(result.uncertainty).length > 0 && <section aria-label="Uncertainty intervals" className="mt-4 overflow-x-auto rounded-lg border border-slate-200 bg-white p-4"><h2 className="font-semibold">Replication uncertainty (95% interval)</h2><table className="mt-3 w-full text-left text-sm"><thead><tr><th className="py-1">Metric</th><th>Mean</th><th>95% interval</th><th>Std. dev.</th></tr></thead><tbody>{Object.entries(result.uncertainty).map(([key,u]) => <tr key={key} className="border-t border-slate-100"><td className="py-1">{LABELS[key] ?? key.replaceAll('_',' ')}</td><td>{fmt(key,u.mean)}</td><td>{fmt(key,u.ci_lower)} – {fmt(key,u.ci_upper)}</td><td>{fmt(key,u.std)}</td></tr>)}</tbody></table></section>}
      <section className="mt-4 rounded-lg border border-slate-200 bg-white p-4"><h2 className="font-semibold">Assumptions</h2><ul className="mt-2 list-disc space-y-1 pl-5 text-sm text-slate-600">{result.assumptions.map((a,i) => <li key={`${i}-${a}`}>{a}</li>)}</ul></section>
    </>}
  </main>
}
