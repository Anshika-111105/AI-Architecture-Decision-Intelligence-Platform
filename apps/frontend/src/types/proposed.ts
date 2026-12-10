import type { DataOrigin, PredictionResult } from './index'

// PROPOSED API contracts for /recommendations, /explanations and /what-if.
// The shared JSON schemas (packages/shared-schemas) do not define these yet, and the
// backend routes are still empty. These shapes were designed from README sections
// 19, 20 and 23 so the screens can be built now. Agree them with the backend owner,
// then move them into packages/shared-schemas and generate the types from there.
// See apps/frontend/API_CONTRACT.md.

// ---------- Recommendation (README section 19) ----------
export const CRITERIA_KEYS = ['latency', 'cost', 'scalability', 'reliability'] as const
export type CriterionKey = (typeof CRITERIA_KEYS)[number]
/** Importance of each criterion. Any positive scale; the backend normalizes them to sum to 1. */
export type Weights = Record<CriterionKey, number>

export interface RankedArchitecture {
  architecture_id: string
  /** 1 = best. */
  rank: number
  /** TOPSIS relative closeness to the ideal solution, 0 to 1. */
  closeness: number
  /** The raw numbers the ranking was computed from (null = not available). */
  values: Record<CriterionKey, number | null>
  /** Whether the option meets the latency SLA and the budget. */
  feasible: boolean
  violations: string[]
}

export interface RecommendationResponse {
  method: 'topsis'
  weights_used: Weights
  /** Criteria with a weight above 0 that were left out because some architecture has no value for them. */
  excluded_criteria: CriterionKey[]
  ranking: RankedArchitecture[]
  /** Best-ranked option that satisfies the constraints, or null when none does. */
  recommended_id: string | null
  data_origin: DataOrigin
}

// ---------- SHAP explanation (README section 20) ----------
export const EXPLAIN_TARGETS = ['latency_p95_ms', 'monthly_cost_usd'] as const
export type ExplainTarget = (typeof EXPLAIN_TARGETS)[number]

export interface FeatureContribution {
  feature: string
  feature_value: string | number | boolean | null
  /** In the unit of the target. Positive raises the prediction, negative lowers it. */
  shap_value: number
}

export interface ExplanationResponse {
  architecture_id: string
  target: ExplainTarget
  /** The model's average prediction; base_value + all shap values = prediction. */
  base_value: number
  prediction: number
  contributions: FeatureContribution[]
  data_origin: DataOrigin
  model_version?: string
}

// ---------- What-if (README section 23) ----------
export const DATABASES = ['postgres', 'mysql', 'mongodb', 'dynamodb', 'cassandra', 'redis_only', 'none'] as const
export const CACHES = ['none', 'redis', 'memcached', 'hazelcast'] as const
export const BROKERS = ['none', 'kafka', 'rabbitmq', 'aws_sqs', 'nats'] as const
export const CLOUDS = ['aws', 'gcp', 'azure', 'on_premise'] as const

export interface Scenario {
  rps: number
  concurrency: number
  /** GB. */
  data_size: number
  /** Share of reads, 0 to 1. */
  read_write_ratio: number
  replica_count: number
  /** vCPU per replica. */
  cpu_limit: number
  /** GB per replica. */
  memory_limit: number
  database: (typeof DATABASES)[number]
  cache: (typeof CACHES)[number]
  messaging: (typeof BROKERS)[number]
  cloud: (typeof CLOUDS)[number]
}

export interface WhatIfResponse {
  scenario: Scenario
  predictions: PredictionResult['predictions']
  data_origin: DataOrigin
}

// ---------- RAG / LLM advisor (README sections 21 and 22) ----------
export interface Citation {
  id: string
  title: string
  /** Kind of document, for example "architecture pattern" or "benchmark report". */
  source_type: string
  /** Where it came from (URL or document name): provenance must be kept (README section 21). */
  source: string
  /** The retrieved passage the answer relies on. */
  excerpt: string
  /** Retriever similarity, 0 to 1. */
  score: number
}

export interface AnswerSegment {
  text: string
  /** Citation ids that support this sentence. An empty list means "not backed by retrieved evidence". */
  citation_ids: string[]
}

export interface AdvisorResponse {
  question: string
  /** False when retrieval found nothing relevant; the advisor then says so instead of guessing. */
  grounded: boolean
  segments: AnswerSegment[]
  citations: Citation[]
  data_origin: DataOrigin
  model_version?: string
}

// ---------- Experiment history (README section 18, MLflow) ----------
export const RUN_KINDS = ['training', 'simulation', 'benchmark'] as const
export type RunKind = (typeof RUN_KINDS)[number]
export const RUN_STATUSES = ['finished', 'running', 'failed'] as const
export type RunStatus = (typeof RUN_STATUSES)[number]

export interface ExperimentRun {
  run_id: string
  name: string
  kind: RunKind
  status: RunStatus
  /** ISO 8601 timestamp. */
  started_at: string
  params: Record<string, string | number>
  /** Empty while running or after a failure. */
  metrics: Record<string, number>
  data_origin: DataOrigin
}

// ---------- Model validation (README sections 16 and 24) ----------
export const MODEL_METRICS = ['mae', 'rmse', 'r2', 'mape'] as const
export type ModelMetric = (typeof MODEL_METRICS)[number]
export type MetricSet = Record<ModelMetric, number>

export interface ValidationPoint {
  predicted: number
  observed: number
}

export interface CandidateModel {
  model_name: string
  metrics: MetricSet
  selected: boolean
}

export interface TargetValidation {
  target: ExplainTarget
  /** Where the observed values came from. Simulated data must never be called ground truth. */
  observed_origin: DataOrigin
  n_samples: number
  /** Held-out test points for the selected model. */
  points: ValidationPoint[]
  candidates: CandidateModel[]
}

export interface ValidationResponse {
  model_version?: string
  targets: TargetValidation[]
}