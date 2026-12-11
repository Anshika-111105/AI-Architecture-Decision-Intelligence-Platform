import { http, HttpResponse } from 'msw'

// MOCK accounts and projects, kept in memory. Any well-formed email and password signs in.
// The real rules (password length, roles, ownership) live in apps/api.
interface MockProject {
  id: string
  name: string
  description: string | null
  created_at: string
}

const seed = (): MockProject[] => [{ id: 'mock-project-1', name: 'Demo Project (mock)', description: null, created_at: '2026-01-01T00:00:00Z' }]
let projects = seed()
export const resetMockProjects = () => {
  projects = seed()
}

const user = { id: 'mock-user', email: 'demo@example.com', role: 'engineer', created_at: '2026-01-01T00:00:00Z' }

export const authHandlers = [
  http.post('/api/v1/auth/register', async ({ request }) => {
    const { email, password } = (await request.json()) as { email?: string; password?: string }
    if (!email?.includes('@') || (password ?? '').length < 10) {
      return HttpResponse.json({ detail: [{ loc: ['body', 'password'], msg: 'String should have at least 10 characters' }] }, { status: 422 })
    }
    return HttpResponse.json({ ...user, email: email.toLowerCase() }, { status: 201 })
  }),
  http.post('/api/v1/auth/login', async ({ request }) => {
    const { email, password } = (await request.json()) as { email?: string; password?: string }
    if (!email || !password) return HttpResponse.json({ detail: 'Invalid email or password' }, { status: 401 })
    return HttpResponse.json({ access_token: 'mock-token', token_type: 'bearer' })
  }),
  http.get('/api/v1/auth/me', () => HttpResponse.json(user)),

  http.get('/api/v1/projects', () => HttpResponse.json(projects)),
  http.post('/api/v1/projects', async ({ request }) => {
    const { name, description } = (await request.json()) as { name?: string; description?: string | null }
    if (!name?.trim()) return HttpResponse.json({ detail: 'Name cannot be blank' }, { status: 422 })
    const p: MockProject = { id: `mock-project-${projects.length + 1}`, name: name.trim(), description: description ?? null, created_at: new Date().toISOString() }
    projects = [p, ...projects]
    return HttpResponse.json(p, { status: 201 })
  }),
]
