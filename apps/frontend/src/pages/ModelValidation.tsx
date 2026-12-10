import { useState } from 'react'
import { CartesianGrid, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from 'recharts'
import ChartCard from '../components/ChartCard'
import DataOriginBadge from '../components/DataOriginBadge'
import { TARGETS } from '../features/explanations/explain'
import { axisRange, HIGHER_IS_BETTER, METRIC_HELP, METRIC_LABEL, niceMax, shareWithin } from '../features/validation/metrics'
import { useValidation } from '../features/validation/useValidation'
import { MODEL_METRICS, type ExplainTarget, type ModelMetric } from '../types/proposed'

const fmtMetric = (m: ModelMetric, v: number) => (m === 'r2' ? v.toFixed(2) : m === 'mape' ? `${v.toFixed(1)}%` : v.toLocaleString('en-US', { maximumFractionDigits: 1 }))

export default function ModelValidation() {
  const { data, isLoading, error } = useValidation()
  const [target, setTarget] = useState<ExplainTarget | undefined>()
  const current = data?.targets.find((t) => t.target === (target ?? data.targets[0]?.target))
  const selected = current?.candidates.find((c) => c.selected)
  const baseline = current?.candidates.find((c) => c.model_name === 'Linear Regression')
  const tgt = current ? TARGETS[current.target] : undefined

  const [lo, hi] = current ? axisRange(current.points) : [0, 1]
  const max = niceMax(hi)
  const min = lo >= 0 ? 0 : -niceMax(-lo)

  return (
    <div className="max-w-5xl">
      <div className="flex flex-wrap items-center gap-3">
        <h1 className="text-2xl font-semibold">Model / Validation Results</h1>
        {current && <DataOriginBadge origin={current.observed_origin} />}
      </div>
      <p className="mt-2 text-sm text-slate-600">How close the model&apos;s predictions are to the values it was checked against, on data it never saw while training.</p>

      {isLoading && <p className="mt-6">Loading validation results...</p>}
      {error && <p role="alert" className="mt-6 text-red-600">Could not load validation results: {error.message}</p>}

      {data && current && selected && tgt && (
        <>
          <div className="mt-6">
            <label htmlFor="v-target" className="block text-sm font-medium">What the model predicts</label>
            <select id="v-target" value={current.target} onChange={(e) => setTarget(e.target.value as ExplainTarget)} className="mt-1 rounded border border-slate-300 bg-white px-2 py-1.5 text-sm">
              {data.targets.map((t) => <option key={t.target} value={t.target}>{TARGETS[t.target].label}</option>)}
            </select>
          </div>

          {(current.observed_origin === 'simulated' || current.observed_origin === 'synthetic') && (
            <p role="note" className="mt-4 rounded border border-amber-300 bg-amber-50 px-3 py-2 text-sm text-amber-900">
              The &quot;observed&quot; values here are {current.observed_origin}, not real-world measurements. A good score means the model matches this data, not that it matches production.
            </p>
          )}

          <section aria-label="Selected model" className="mt-6">
            <h2 className="font-medium">{selected.model_name} (selected on lowest RMSE), {current.n_samples} test samples</h2>
            <dl className="mt-3 grid grid-cols-2 gap-3 sm:grid-cols-4">
              {MODEL_METRICS.map((m) => {
                const better = baseline && baseline !== selected ? (HIGHER_IS_BETTER[m] ? selected.metrics[m] > baseline.metrics[m] : selected.metrics[m] < baseline.metrics[m]) : undefined
                return (
                  <div key={m} className="rounded-lg border border-slate-200 bg-white p-3">
                    <dt className="text-xs text-slate-500">{METRIC_LABEL[m]}</dt>
                    <dd className="mt-1 text-xl font-semibold tabular-nums">{fmtMetric(m, selected.metrics[m])}</dd>
                    <dd className="mt-1 text-xs text-slate-500">{METRIC_HELP[m]}</dd>
                    {baseline && better !== undefined && (
                      <dd className={`mt-1 text-xs ${better ? 'text-green-700' : 'text-red-700'}`}>
                        {better ? 'Better' : 'Worse'} than {baseline.model_name} ({fmtMetric(m, baseline.metrics[m])})
                      </dd>
                    )}
                  </div>
                )
              })}
            </dl>
            <p className="mt-2 text-sm">
              {Math.round(shareWithin(current.points, 10) * 100)}% of predictions land within 10% of the observed {tgt.noun}.
            </p>
          </section>

          <div className="mt-6">
            <ChartCard title="Predicted against observed" caption="Each dot is one test sample. Dots on the dashed line are perfect predictions; above it the model over-predicts, below it under-predicts." heightClass="h-96">
              <ResponsiveContainer>
                <ScatterChart margin={{ top: 10, right: 20, bottom: 30, left: 10 }}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis type="number" dataKey="observed" name="Observed" domain={[min, max]} tickFormatter={tgt.format} label={{ value: `Observed ${tgt.noun}`, position: 'insideBottom', offset: -15 }} />
                  <YAxis type="number" dataKey="predicted" name="Predicted" domain={[min, max]} tickFormatter={tgt.format} width={80} label={{ value: `Predicted ${tgt.noun}`, angle: -90, position: 'insideLeft', style: { textAnchor: 'middle' } }} />
                  <Tooltip formatter={(v) => (typeof v === 'number' ? tgt.format(v) : String(v))} cursor={{ strokeDasharray: '3 3' }} />
                  <ReferenceLine segment={[{ x: min, y: min }, { x: max, y: max }]} stroke="#64748b" strokeDasharray="6 4" />
                  <Scatter name="Test samples" data={current.points} fill="#0f766e" fillOpacity={0.6} isAnimationActive={false} />
                </ScatterChart>
              </ResponsiveContainer>
            </ChartCard>
          </div>

          <section aria-label="Candidate models" className="mt-6 rounded-lg border border-slate-200 bg-white p-4">
            <h2 className="font-medium">All candidate models</h2>
            <table className="mt-2 w-full text-left text-sm">
              <thead>
                <tr className="border-b border-slate-200 text-slate-600">
                  <th scope="col" className="py-2 pr-2 font-medium">Model</th>
                  {MODEL_METRICS.map((m) => <th key={m} scope="col" className="py-2 pr-2 text-right font-medium">{METRIC_LABEL[m]}</th>)}
                  <th scope="col" className="py-2 font-medium">Chosen</th>
                </tr>
              </thead>
              <tbody>
                {current.candidates.map((c) => (
                  <tr key={c.model_name} className={`border-b border-slate-100 ${c.selected ? 'bg-teal-50' : ''}`}>
                    <th scope="row" className="py-2 pr-2 font-medium">{c.model_name}</th>
                    {MODEL_METRICS.map((m) => <td key={m} className="py-2 pr-2 text-right tabular-nums">{fmtMetric(m, c.metrics[m])}</td>)}
                    <td className="py-2">{c.selected ? 'Yes' : ''}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="mt-3 text-xs text-slate-500">The model is chosen by measured performance on held-out data, not because of its name (README section 16).</p>
          </section>
        </>
      )}
    </div>
  )
}