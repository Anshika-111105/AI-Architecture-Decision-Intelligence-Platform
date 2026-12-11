import { computeMetrics } from '../features/validation/metrics'
import type { CandidateModel, ExplainTarget, TargetValidation, ValidationPoint, ValidationResponse } from '../types/proposed'

// MOCK validation results. The points are invented: observed values are drawn from a seeded
// random generator and each model "predicts" them with noise of a chosen size. They are NOT
// results of a trained model, and the observed values are labelled synthetic, never real.

/** Small deterministic random generator (mulberry32) so the page looks the same on every load. */
function rng(seed: number) {
  let a = seed
  return () => {
    a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

/** Roughly normal noise: sum of three uniform draws, centred. */
const noise = (r: () => number) => (r() + r() + r() - 1.5) / 0.75

function points(seed: number, n: number, lo: number, hi: number, relNoise: number, bias = 0): ValidationPoint[] {
  const r = rng(seed)
  return Array.from({ length: n }, () => {
    const observed = lo + r() * (hi - lo)
    return { observed, predicted: Math.max(0, observed * (1 + bias + relNoise * noise(r))) }
  })
}

function target(t: ExplainTarget, seed: number, lo: number, hi: number, noises: [string, number, number][]): TargetValidation {
  const candidates: CandidateModel[] = noises.map(([model_name, rel, bias], i) => ({
    model_name,
    metrics: computeMetrics(points(seed + i, 80, lo, hi, rel, bias)),
    selected: false,
  }))
  // Select the candidate with the lowest RMSE: model selection should follow measured performance.
  const best = candidates.reduce((b, c) => (c.metrics.rmse < b.metrics.rmse ? c : b))
  best.selected = true
  const idx = candidates.indexOf(best)
  const [, rel, bias] = noises[idx]
  return { target: t, observed_origin: 'synthetic', n_samples: 80, points: points(seed + idx, 80, lo, hi, rel, bias), candidates }
}

export const MOCK_VALIDATION: ValidationResponse = {
  model_version: 'mock-0.1',
  targets: [
    target('latency_p95_ms', 11, 60, 500, [['Linear Regression', 0.24, 0.03], ['Random Forest', 0.12, 0.01], ['Gradient Boosting', 0.1, 0], ['XGBoost', 0.08, 0.005]]),
    target('monthly_cost_usd', 29, 800, 9000, [['Linear Regression', 0.14, -0.02], ['Random Forest', 0.07, 0], ['Gradient Boosting', 0.06, 0], ['XGBoost', 0.05, 0.002]]),
  ],
}