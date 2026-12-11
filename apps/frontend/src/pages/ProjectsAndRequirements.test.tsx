import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import { setupServer } from 'msw/node'
import { http, HttpResponse } from 'msw'
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from 'vitest'
import { handlers } from '../mocks/handlers'
import { resetMockProjects } from '../mocks/auth'
import ProjectCreation from './ProjectCreation'
import RequirementInput from './RequirementInput'

const server = setupServer(...handlers)
beforeAll(() => server.listen())
afterEach(() => server.resetHandlers())
afterAll(() => server.close())
beforeEach(() => {
  localStorage.clear()
  resetMockProjects()
})

function renderAt(path: string) {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <Routes>
          <Route path="/projects/new" element={<ProjectCreation />} />
          <Route path="/requirements" element={<RequirementInput />} />
        </Routes>
      </QueryClientProvider>
    </MemoryRouter>,
  )
}

const VALID: Record<string, string> = {
  Users: '100000', 'Concurrent users': '5000', 'Baseline RPS': '500', 'Peak RPS': '2000', 'Data size (GB)': '200',
  'Read ratio (0 to 1)': '0.8', 'Latency SLA (ms)': '200', 'Availability SLA (%)': '99.9', 'Monthly budget (USD)': '5000',
}

describe('ProjectCreation (real project API)', () => {
  it('creates a project through the API and moves on to requirements', async () => {
    renderAt('/projects/new')
    expect(await screen.findByText(/Demo Project \(mock\)/)).toBeInTheDocument()
    fireEvent.change(screen.getByLabelText('Project name'), { target: { value: 'Brand New Shop' } })
    fireEvent.click(screen.getByRole('button', { name: 'Create project' }))
    expect(await screen.findByRole('heading', { name: 'Requirement Input' })).toBeInTheDocument()
    expect(screen.getByText('Brand New Shop')).toBeInTheDocument()
    expect(localStorage.getItem('adip.currentProjectId')).toBe('mock-project-2')
  })

  it('shows the server error and stays on the page when creation fails', async () => {
    server.use(http.post('/api/v1/projects', () => HttpResponse.json({ detail: 'Your role is not allowed to do this' }, { status: 403 })))
    renderAt('/projects/new')
    await screen.findByText(/Demo Project/)
    fireEvent.change(screen.getByLabelText('Project name'), { target: { value: 'Blocked' } })
    fireEvent.click(screen.getByRole('button', { name: 'Create project' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('Your role is not allowed to do this')
  })

  it('lets you switch between existing projects', async () => {
    const two = [
      { id: 'p-new', name: 'Newest', description: null, created_at: '2026-02-01T00:00:00Z' },
      { id: 'p-old', name: 'Older', description: null, created_at: '2026-01-01T00:00:00Z' },
    ]
    server.use(http.get('/api/v1/projects', () => HttpResponse.json(two)))
    renderAt('/projects/new')
    const picker = await screen.findByLabelText('Switch to another project')
    expect(picker).toHaveValue('p-new') // newest is the default
    fireEvent.change(picker, { target: { value: 'p-old' } })
    expect(picker).toHaveValue('p-old')
    expect(localStorage.getItem('adip.currentProjectId')).toBe('p-old')
    expect(screen.getByText(/Current project:/)).toHaveTextContent('Older')
  })
})

describe('RequirementInput (real project API)', () => {
  it('asks for a project first when the user has none', async () => {
    server.use(http.get('/api/v1/projects', () => HttpResponse.json([])))
    renderAt('/requirements')
    expect(await screen.findByText(/Create a project first/)).toBeInTheDocument()
  })

  it('shows an error if projects cannot be loaded', async () => {
    server.use(http.get('/api/v1/projects', () => HttpResponse.json({ detail: 'Not authenticated' }, { status: 401 })))
    renderAt('/requirements')
    expect(await screen.findByRole('alert')).toHaveTextContent('Not authenticated')
  })

  it('saves requirements together with the current project id', async () => {
    let sent: Record<string, unknown> | undefined
    server.use(http.post('/api/v1/requirements', async ({ request }) => {
      sent = (await request.json()) as Record<string, unknown>
      return HttpResponse.json(sent, { status: 201 })
    }))
    renderAt('/requirements')
    await screen.findByText(/Demo Project/)
    for (const [label, value] of Object.entries(VALID)) fireEvent.change(screen.getByLabelText(label), { target: { value } })
    fireEvent.click(screen.getByRole('button', { name: 'Save requirements' }))
    expect(await screen.findByText(/Requirements saved/)).toBeInTheDocument()
    expect(sent?.project_id).toBe('mock-project-1')
    expect(sent?.users).toBe(100000)
  })

  it('shows the server message when saving is refused', async () => {
    server.use(http.post('/api/v1/requirements', () => HttpResponse.json({ detail: [{ loc: ['body'], msg: 'Value error, peak_rps cannot be lower than rps' }] }, { status: 422 })))
    renderAt('/requirements')
    await screen.findByText(/Demo Project/)
    for (const [label, value] of Object.entries(VALID)) fireEvent.change(screen.getByLabelText(label), { target: { value } })
    fireEvent.click(screen.getByRole('button', { name: 'Save requirements' }))
    expect(await screen.findByText(/peak_rps cannot be lower than rps/)).toBeInTheDocument()
  })

  it('analyzes free text and fills only what was found', async () => {
    renderAt('/requirements')
    await screen.findByText(/Demo Project/)
    fireEvent.change(screen.getByLabelText('Describe your system'), { target: { value: 'An online shop with 100k users' } })
    fireEvent.click(screen.getByRole('button', { name: 'Analyze text' }))
    await waitFor(() => expect(screen.getByLabelText('Users')).toHaveValue(100000))
    expect(screen.getByLabelText('Data size (GB)')).toHaveValue(null)
    expect(within(document.body).getByText(/MOCK RESPONSE/)).toBeInTheDocument()
  })
})
