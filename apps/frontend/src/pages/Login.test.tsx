import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import { setupServer } from 'msw/node'
import { http, HttpResponse } from 'msw'
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from 'vitest'
import { clearToken, getToken } from '../features/auth/session'
import { handlers } from '../mocks/handlers'
import Login from './Login'

const server = setupServer(...handlers)
beforeAll(() => server.listen())
afterEach(() => server.resetHandlers())
afterAll(() => server.close())
beforeEach(() => clearToken())

function renderLogin() {
  return render(
    <MemoryRouter initialEntries={['/login']}>
      <QueryClientProvider client={new QueryClient()}>
        <Routes>
          <Route path="/login" element={<Login />} />
          <Route path="/" element={<p>HOME</p>} />
        </Routes>
      </QueryClientProvider>
    </MemoryRouter>,
  )
}

const fill = (email: string, password: string) => {
  fireEvent.change(screen.getByLabelText('Email'), { target: { value: email } })
  fireEvent.change(screen.getByLabelText('Password'), { target: { value: password } })
}

describe('Login', () => {
  it('signs in, keeps the token and goes to the app', async () => {
    renderLogin()
    fill('me@example.com', 'whatever-password')
    fireEvent.click(screen.getByRole('button', { name: 'Sign in' }))
    expect(await screen.findByText('HOME')).toBeInTheDocument()
    expect(getToken()).toBe('mock-token')
  })

  it('shows the server message for a wrong password and stays signed out', async () => {
    server.use(http.post('/api/v1/auth/login', () => HttpResponse.json({ detail: 'Invalid email or password' }, { status: 401 })))
    renderLogin()
    fill('me@example.com', 'wrong-password')
    fireEvent.click(screen.getByRole('button', { name: 'Sign in' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('Invalid email or password')
    expect(getToken()).toBeNull()
  })

  it('checks the email format before calling the server', () => {
    renderLogin()
    fill('not-an-email', 'whatever-password')
    fireEvent.click(screen.getByRole('button', { name: 'Sign in' }))
    expect(screen.getByRole('alert')).toHaveTextContent('valid email')
  })

  it('asks for a long password when creating an account, then signs in', async () => {
    renderLogin()
    fireEvent.click(screen.getByRole('button', { name: /Create an account/ }))
    fill('new@example.com', 'short')
    fireEvent.click(screen.getByRole('button', { name: 'Create account' }))
    expect(screen.getByRole('alert')).toHaveTextContent('at least 10 characters')
    fill('new@example.com', 'a-much-longer-passphrase')
    fireEvent.click(screen.getByRole('button', { name: 'Create account' }))
    expect(await screen.findByText('HOME')).toBeInTheDocument()
    await waitFor(() => expect(getToken()).toBe('mock-token'))
  })

  it('shows a registration error from the server (email taken)', async () => {
    server.use(http.post('/api/v1/auth/register', () => HttpResponse.json({ detail: 'That email is already registered' }, { status: 409 })))
    renderLogin()
    fireEvent.click(screen.getByRole('button', { name: /Create an account/ }))
    fill('taken@example.com', 'a-much-longer-passphrase')
    fireEvent.click(screen.getByRole('button', { name: 'Create account' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('already registered')
    expect(getToken()).toBeNull()
  })
})
