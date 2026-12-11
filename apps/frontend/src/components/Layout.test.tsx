import { fireEvent, render, screen } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import { setupServer } from 'msw/node'
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from 'vitest'
import { clearToken, getToken, setToken } from '../features/auth/session'
import { handlers } from '../mocks/handlers'
import Layout from './Layout'

const server = setupServer(...handlers)
beforeAll(() => server.listen())
afterEach(() => server.resetHandlers())
afterAll(() => server.close())
beforeEach(() => clearToken())

function renderApp() {
  return render(
    <MemoryRouter initialEntries={['/']}>
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <Routes>
          <Route path="/login" element={<p>LOGIN PAGE</p>} />
          <Route element={<Layout />}>
            <Route path="/" element={<p>SECRET CONTENT</p>} />
          </Route>
        </Routes>
      </QueryClientProvider>
    </MemoryRouter>,
  )
}

describe('Layout sign-in guard', () => {
  it('sends signed-out visitors to the login page without showing the app', () => {
    renderApp()
    expect(screen.getByText('LOGIN PAGE')).toBeInTheDocument()
    expect(screen.queryByText('SECRET CONTENT')).not.toBeInTheDocument()
  })

  it('shows the app and who is signed in', async () => {
    setToken('mock-token')
    localStorage.setItem('adip.currentProjectId', 'p1')
    renderApp()
    expect(screen.getByText('SECRET CONTENT')).toBeInTheDocument()
    expect(await screen.findByText(/demo@example.com/)).toBeInTheDocument()
  })

  it('signs out: clears the token and the remembered project, and returns to login', async () => {
    setToken('mock-token')
    localStorage.setItem('adip.currentProjectId', 'p1')
    renderApp()
    fireEvent.click(screen.getByRole('button', { name: 'Sign out' }))
    expect(await screen.findByText('LOGIN PAGE')).toBeInTheDocument()
    expect(getToken()).toBeNull()
    expect(localStorage.getItem('adip.currentProjectId')).toBeNull()
  })
})
