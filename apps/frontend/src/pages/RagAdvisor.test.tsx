import { fireEvent, render, screen } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { MemoryRouter } from 'react-router-dom'
import { setupServer } from 'msw/node'
import { afterAll, afterEach, beforeAll, describe, expect, it } from 'vitest'
import { http, HttpResponse } from 'msw'
import { handlers } from '../mocks/handlers'
import RagAdvisor from './RagAdvisor'

const server = setupServer(
  http.get('/api/v1/projects', () => HttpResponse.json([{ id: 'p-1', name: 'Checkout Service', created_at: '2026-01-01T00:00:00Z' }])),
  ...handlers,
)

beforeAll(() => server.listen())
afterEach(() => server.resetHandlers())
afterAll(() => server.close())

function renderPage() {
  return render(
    <MemoryRouter>
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <RagAdvisor />
      </QueryClientProvider>
    </MemoryRouter>,
  )
}

describe('RagAdvisor', () => {
  it('sends project context and renders Gemini-synthesized citations', async () => {
    let seenBody: { question?: string; project_id?: string } | undefined
    server.use(
      http.post('/api/v1/advisor', async ({ request }) => {
        seenBody = (await request.json()) as { question?: string; project_id?: string }
        return HttpResponse.json({
          question: seenBody.question ?? '',
          grounded: true,
          segments: [{ text: 'Redis reduces database read load.', citation_ids: ['adip-kb-2'] }],
          citations: [
            {
              id: 'adip-kb-2',
              title: 'Read-Through Caching with Redis',
              source_type: 'database guidance',
              source: 'docs/architecture/system-design.md#caching-redis',
              excerpt: 'Placing Redis in front of a relational database absorbs repeated read traffic.',
              score: 0.91,
            },
          ],
          data_origin: 'synthetic',
          model_version: 'gemini-4-hydrogen',
        })
      }),
    )

    renderPage()
    await screen.findByText('Checkout Service')
    fireEvent.change(screen.getByLabelText('Your question'), { target: { value: 'Should we add Redis?' } })
    fireEvent.click(screen.getByRole('button', { name: 'Ask' }))

    expect(await screen.findByText(/Redis reduces database read load\./)).toBeInTheDocument()
    expect(screen.getByText('Model: gemini-4-hydrogen')).toBeInTheDocument()
    expect(screen.getByText(/Synthesized with gemini-4-hydrogen/)).toBeInTheDocument()
    expect(seenBody).toEqual({ question: 'Should we add Redis?', project_id: 'p-1' })
  })
})
