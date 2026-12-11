import { useState } from 'react'
import DataOriginBadge from '../components/DataOriginBadge'
import { groundedShare, numberedCitations } from '../features/advisor/citations'
import { useAdvisor } from '../features/advisor/useAdvisor'
import { useCurrentProject } from '../features/projects/useCurrentProject'

const EXAMPLES = [
  'Why might a monolith have lower latency than microservices?',
  'Does adding a Redis cache help with read-heavy traffic?',
  'What happens if I add more replicas?',
]

export default function RagAdvisor() {
  const [question, setQuestion] = useState('')
  const { project } = useCurrentProject()
  const ask = useAdvisor()
  const data = ask.data
  const numbered = data ? numberedCitations(data) : []
  const numberOf = (id: string) => numbered.find((n) => n.citation.id === id)?.number

  const submit = (q: string) => {
    const trimmed = q.trim()
    if (trimmed.length >= 3) {
      ask.mutate(project ? { question: trimmed, project_id: project.id } : { question: trimmed })
    }
  }

  return (
    <div className="max-w-4xl">
      <div className="flex flex-wrap items-center gap-3">
        <h1 className="text-2xl font-semibold">RAG / LLM Advisor</h1>
        {data && <DataOriginBadge origin={data.data_origin} />}
        {data?.model_version && (
          <span className="rounded bg-slate-100 px-2 py-0.5 text-xs text-slate-700">
            Model: {data.model_version}
          </span>
        )}
      </div>
      <p className="mt-2 text-sm text-slate-600">
        Ask about an architecture decision. Every statement should point to the evidence it came from; a statement with no source is marked.
        {project && (
          <>
            {' '}Using project context: <strong>{project.name}</strong>.
          </>
        )}
      </p>

      <form
        className="mt-6"
        onSubmit={(e) => {
          e.preventDefault()
          submit(question)
        }}
      >
        <label htmlFor="advisor-q" className="block text-sm font-medium">Your question</label>
        <textarea
          id="advisor-q"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          rows={3}
          className="mt-1 w-full rounded border border-slate-300 bg-white p-2 text-sm"
          placeholder="For example: why is the monolith faster at this load?"
        />
        <div className="mt-2 flex flex-wrap items-center gap-2">
          <button type="submit" disabled={ask.isPending || question.trim().length < 3} className="rounded bg-slate-900 px-4 py-2 text-sm text-white disabled:opacity-50">
            {ask.isPending ? 'Asking...' : 'Ask'}
          </button>
          <span className="text-xs text-slate-500">Try:</span>
          {EXAMPLES.map((ex) => (
            <button
              key={ex}
              type="button"
              onClick={() => {
                setQuestion(ex)
                submit(ex)
              }}
              className="rounded border border-slate-300 bg-white px-2 py-1 text-xs hover:bg-slate-50"
            >
              {ex}
            </button>
          ))}
        </div>
      </form>

      {ask.error && <p role="alert" className="mt-6 text-red-600">Could not get an answer: {ask.error.message}</p>}

      {data && (
        <>
          {!data.grounded && (
            <p role="status" className="mt-6 rounded border border-amber-300 bg-amber-50 px-3 py-2 text-sm text-amber-900">
              No supporting evidence was found, so nothing below is backed by a source.
            </p>
          )}
          <section aria-label="Answer" className="mt-6 rounded-lg border border-slate-200 bg-white p-4">
            <h2 className="font-medium">Answer</h2>
            <p className="mt-2 text-sm leading-relaxed">
              {data.segments.map((s, i) => (
                <span key={i} className={s.citation_ids.length === 0 ? 'text-slate-500' : undefined}>
                  {s.text}
                  {s.citation_ids.map((id) => (
                    <a key={id} href={`#cite-${id}`} className="ml-0.5 align-super text-xs text-teal-800 underline" aria-label={`Source ${numberOf(id)}`}>
                      [{numberOf(id)}]
                    </a>
                  ))}
                  {s.citation_ids.length === 0 && data.grounded && <span className="text-xs"> (no source)</span>}{' '}
                </span>
              ))}
            </p>
            <p className="mt-3 text-xs text-slate-500">
              {Math.round(groundedShare(data) * 100)}% of statements cite a source.{' '}
              {data.model_version === 'mock-advisor'
                ? 'This is a mock advisor: the answer is assembled from invented sample passages, not written by a language model.'
                : data.model_version === 'offline-rag'
                  ? 'Generated offline from the ADIP knowledge base (enable Gemini in backend settings for synthesized advice).'
                  : `Synthesized with ${data.model_version ?? 'Gemini'} from retrieved ADIP evidence.`}
            </p>
          </section>

          {numbered.length > 0 && (
            <section aria-label="Sources" className="mt-6 rounded-lg border border-slate-200 bg-white p-4">
              <h2 className="font-medium">Sources</h2>
              <ol className="mt-2 space-y-3 text-sm">
                {numbered.map(({ number, citation: c }) => (
                  <li key={c.id} id={`cite-${c.id}`} className="scroll-mt-4">
                    <p>
                      <span className="font-medium">[{number}] {c.title}</span>{' '}
                      <span className="text-xs text-slate-500">({c.source_type}, relevance {c.score.toFixed(2)})</span>
                    </p>
                    <blockquote className="mt-1 border-l-2 border-slate-300 pl-3 text-slate-700">{c.excerpt}</blockquote>
                    <p className="mt-1 text-xs text-slate-500">From: {c.source}</p>
                  </li>
                ))}
              </ol>
            </section>
          )}
        </>
      )}
    </div>
  )
}