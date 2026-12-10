import type { MetricSet, ValidationPoint } from '../../types/proposed'

/** Standard regression error metrics, computed from predicted/observed pairs. */
export function computeMetrics(points: ValidationPoint[]): MetricSet {
  if (points.length === 0) throw new Error('Cannot compute metrics from zero points')
  const n = points.length
  const err = points.map((p) => p.predicted - p.observed)
  const mae = err.reduce((s, e) => s + Math.abs(e), 0) / n
  const rmse = Math.sqrt(err.reduce((s, e) => s + e * e, 0) / n)
  const mean = points.reduce((s, p) => s + p.observed, 0) / n
  const ssTot = points.reduce((s, p) => s + (p.observed - mean) ** 2, 0)
  const ssRes = err.reduce((s, e) => s + e * e, 0)
  // R2 is undefined when every observation is identical.
  const r2 = ssTot === 0 ? 0 : 1 - ssRes / ssTot
  // MAPE skips observed = 0 (division by zero).
  const nonZero = points.filter((p) => p.observed !== 0)
  const mape = nonZero.length === 0 ? 0 : (nonZero.reduce((s, p) => s + Math.abs(p.predicted - p.observed) / Math.abs(p.observed), 0) / nonZero.length) * 100
  return { mae, rmse, r2, mape }
}

/** For error metrics lower is better; for R2 higher is better. */
export const HIGHER_IS_BETTER = { mae: false, rmse: false, r2: true, mape: false } as const

export const METRIC_LABEL = {
  mae: 'MAE',
  rmse: 'RMSE',
  r2: 'R²',
  mape: 'MAPE',
} as const

export const METRIC_HELP = {
  mae: 'Average size of the error, in the target unit.',
  rmse: 'Like MAE but big misses count more.',
  r2: '1 is perfect; 0 is no better than always guessing the average.',
  mape: 'Average error as a percentage of the true value.',
} as const

/** Smallest and largest value over both axes, so the diagonal "perfect prediction" line fits. */
export function axisRange(points: ValidationPoint[]): [number, number] {
  const all = points.flatMap((p) => [p.predicted, p.observed])
  return [Math.min(...all), Math.max(...all)]
}

/** Rounds up to two significant digits (437 -> 440, 8210 -> 8300) for a tidy axis end. */
export function niceMax(v: number): number {
  if (v <= 0) return 1
  const mag = 10 ** (Math.floor(Math.log10(v)) - 1)
  return Math.ceil(v / mag) * mag
}

/** How many points sit within `pct` percent of the observed value. */
export function shareWithin(points: ValidationPoint[], pct: number): number {
  if (points.length === 0) return 0
  return points.filter((p) => p.observed !== 0 && Math.abs(p.predicted - p.observed) / Math.abs(p.observed) <= pct / 100).length / points.length
}