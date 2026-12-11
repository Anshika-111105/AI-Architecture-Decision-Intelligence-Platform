import type { AdvisorResponse, Citation } from '../types/proposed'

// MOCK RAG advisor. The "evidence" below is short, generic, invented text written for UI
// development; it is NOT a real document and must not be quoted as a source. The real
// advisor retrieves from the curated knowledge base (README section 21) and an LLM writes
// the answer (section 22). Retrieval here is plain keyword overlap, only to exercise the UI.

interface Chunk extends Omit<Citation, 'score'> {
  keywords: string[]
  /** One sentence the mock answer can say, backed by this chunk. */
  claim: string
}import type { ExperimentRun } from '../types/proposed'

// MOCK MLflow-style run history: invented names, params and metrics for UI development.
const run = (
  n: number, name: string, kind: ExperimentRun['kind'], status: ExperimentRun['status'], day: number,
  params: ExperimentRun['params'], metrics: ExperimentRun['metrics'], origin: ExperimentRun['data_origin'] = 'synthetic',
): ExperimentRun => ({
  run_id: `run-${String(n).padStart(3, '0')}`, name, kind, status,
  started_at: `2026-11-${String(day).padStart(2, '0')}T09:${String(n % 60).padStart(2, '0')}:00Z`,
  params, metrics, data_origin: origin,
})

export const MOCK_RUNS: ExperimentRun[] = [
  run(1, 'baseline-linear-p95', 'training', 'finished', 3, { model: 'linear_regression', target: 'latency_p95_ms' }, { mae: 31.2, rmse: 44.8, r2: 0.62 }),
  run(2, 'rf-p95', 'training', 'finished', 4, { model: 'random_forest', n_estimators: 200, max_depth: 8, target: 'latency_p95_ms' }, { mae: 17.9, rmse: 26.1, r2: 0.84 }),
  run(3, 'xgb-p95-depth6', 'training', 'finished', 5, { model: 'xgboost', n_estimators: 300, max_depth: 6, learning_rate: 0.1, target: 'latency_p95_ms' }, { mae: 14.3, rmse: 21.7, r2: 0.89 }),
  run(4, 'xgb-p95-depth10', 'training', 'finished', 6, { model: 'xgboost', n_estimators: 300, max_depth: 10, learning_rate: 0.1, target: 'latency_p95_ms' }, { mae: 15.8, rmse: 24.0, r2: 0.87 }),
  run(5, 'xgb-cost', 'training', 'finished', 7, { model: 'xgboost', n_estimators: 300, max_depth: 6, learning_rate: 0.1, target: 'monthly_cost_usd' }, { mae: 112, rmse: 164, r2: 0.93 }),
  run(6, 'sim-monolith-5k', 'simulation', 'finished', 8, { architecture: 'monolith', rps: 5000, seed: 42 }, { p95_ms: 163, error_rate_pct: 0.3 }, 'simulated'),
  run(7, 'sim-microservices-5k', 'simulation', 'finished', 8, { architecture: 'microservices', rps: 5000, seed: 42 }, { p95_ms: 115, error_rate_pct: 0.15 }, 'simulated'),
  run(8, 'sim-microservices-20k', 'simulation', 'failed', 9, { architecture: 'microservices', rps: 20000, seed: 42 }, {}, 'simulated'),
  run(9, 'bench-online-boutique', 'benchmark', 'finished', 10, { suite: 'online_boutique', duration_s: 600, users: 200 }, { p95_ms: 188, throughput_rps: 410 }, 'benchmark'),
  run(10, 'xgb-p95-tuned', 'training', 'running', 11, { model: 'xgboost', n_estimators: 500, max_depth: 6, learning_rate: 0.05, target: 'latency_p95_ms' }, {}),
]

const KB: Chunk[] = [
  {
    id: 'kb-1', title: 'Monolith vs microservices (mock)', source_type: 'architecture pattern', source: 'mock://patterns/monolith-vs-microservices',
    excerpt: 'A monolith has fewer network hops, so it usually has lower latency and lower operating cost at small scale. Microservices let teams scale parts independently.',
    keywords: ['monolith', 'microservices', 'latency', 'cost', 'scale', 'scalability'],
    claim: 'A monolith avoids network hops between services, which tends to help latency and cost at small scale, while microservices let you scale parts independently.',
  },
  {
    id: 'kb-2', title: 'Caching in front of a database (mock)', source_type: 'database guidance', source: 'mock://database/caching',
    excerpt: 'A cache such as Redis can absorb repeated reads and reduce database load. It adds a consistency question: cached data can be stale.',
    keywords: ['cache', 'redis', 'database', 'reads', 'read', 'stale', 'latency'],
    claim: 'A cache can absorb repeated reads and take load off the database, at the price of possibly serving stale data.',
  },
  {
    id: 'kb-3', title: 'Horizontal scaling and replicas (mock)', source_type: 'reliability guidance', source: 'mock://reliability/replicas',
    excerpt: 'More replicas add capacity and let the system survive one instance failing. Gains flatten when a shared resource, such as the database, becomes the bottleneck.',
    keywords: ['replica', 'replicas', 'scaling', 'scale', 'reliability', 'throughput', 'bottleneck', 'failure'],
    claim: 'Adding replicas adds capacity and tolerance to a single instance failing, but the gain flattens once a shared resource like the database is the bottleneck.',
  },
  {
    id: 'kb-4', title: 'Message brokers and asynchronous work (mock)', source_type: 'messaging guidance', source: 'mock://messaging/brokers',
    excerpt: 'A broker such as Kafka decouples producers from consumers and smooths traffic spikes, but adds operational complexity and end-to-end delay.',
    keywords: ['kafka', 'broker', 'messaging', 'queue', 'async', 'spikes', 'rabbitmq'],
    claim: 'A message broker smooths traffic spikes by decoupling producers from consumers, but it adds operational complexity and delay.',
  },
  {
    id: 'kb-5', title: 'Benchmark methodology (mock)', source_type: 'benchmark methodology', source: 'mock://benchmarks/methodology',
    excerpt: 'Latency should be reported as percentiles (p50, p95, p99), not only the average, and a benchmark must state its load, hardware and duration.',
    keywords: ['benchmark', 'percentile', 'p95', 'p99', 'latency', 'average', 'load'],
    claim: 'Latency is best judged by percentiles such as p95 and p99 rather than the average, and a benchmark should state its load and hardware.',
  },
]

const words = (s: string) => s.toLowerCase().match(/[a-z0-9]+/g) ?? []

export function mockAdvise(question: string): AdvisorResponse {
  const q = new Set(words(question))
  const scored = KB.map((c) => ({ c, hits: c.keywords.filter((k) => q.has(k)).length }))
    .filter((s) => s.hits > 0)
    .sort((a, b) => b.hits - a.hits)
    .slice(0, 3)

  if (scored.length === 0) {
    return {
      question,
      grounded: false,
      segments: [{ text: 'I could not find evidence in the knowledge base that answers this, so I will not guess.', citation_ids: [] }],
      citations: [],
      data_origin: 'synthetic',
      model_version: 'mock-advisor',
    }
  }
  return {
    question,
    grounded: true,
    segments: [
      ...scored.map(({ c }) => ({ text: c.claim, citation_ids: [c.id] })),
      { text: 'Check these points against your own measured numbers before deciding.', citation_ids: [] },
    ],
    citations: scored.map(({ c, hits }) => ({
      id: c.id, title: c.title, source_type: c.source_type, source: c.source, excerpt: c.excerpt,
      score: Math.min(0.95, 0.4 + hits * 0.15),
    })),
    data_origin: 'synthetic',
    model_version: 'mock-advisor',
  }
}