import { useState, type FormEvent } from 'react'
import { Navigate, useLocation, useNavigate } from 'react-router-dom'
import { useQueryClient } from '@tanstack/react-query'
import { api, USE_MOCKS } from '../lib/api'
import { setToken, useSession } from '../features/auth/session'

export default function Login() {
  const [mode, setMode] = useState<'signin' | 'register'>('signin')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const { isAuthed } = useSession()
  const navigate = useNavigate()
  const location = useLocation()
  const queryClient = useQueryClient()
  const from = (location.state as { from?: string } | null)?.from ?? '/'

  if (isAuthed) return <Navigate to={from} replace />

  async function submit(e: FormEvent) {
    e.preventDefault()
    setError(null)
    if (!/^\S+@\S+\.\S+$/.test(email.trim())) return setError('Enter a valid email address')
    if (mode === 'register' && password.length < 10) return setError('Use a password of at least 10 characters')
    setBusy(true)
    try {
      const creds = { email: email.trim(), password }
      if (mode === 'register') await api('/auth/register', { method: 'POST', body: JSON.stringify(creds) })
      const { access_token } = await api<{ access_token: string }>('/auth/login', { method: 'POST', body: JSON.stringify(creds) })
      queryClient.clear() // never show a previous user's cached data
      setToken(access_token)
      navigate(from, { replace: true })
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Something went wrong')
    } finally {
      setBusy(false)
    }
  }

  const field = 'mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2'
  return (
    <div className="mx-auto mt-24 max-w-sm px-4">
      <div className="mb-6 text-lg font-bold">ADIP</div>
      <h1 className="text-2xl font-semibold">{mode === 'signin' ? 'Sign in' : 'Create an account'}</h1>
      {USE_MOCKS && <p className="mt-2 rounded border border-amber-300 bg-amber-50 px-3 py-2 text-xs text-amber-900">Mock mode: any email and password signs you in.</p>}

      <form onSubmit={submit} noValidate className="mt-6 space-y-4">
        <div>
          <label htmlFor="email" className="block text-sm font-medium">Email</label>
          <input id="email" type="email" autoComplete="username" value={email} onChange={(e) => setEmail(e.target.value)} className={field} />
        </div>
        <div>
          <label htmlFor="password" className="block text-sm font-medium">Password</label>
          <input id="password" type="password" autoComplete={mode === 'signin' ? 'current-password' : 'new-password'} value={password} onChange={(e) => setPassword(e.target.value)} className={field} />
          {mode === 'register' && <p className="mt-1 text-xs text-slate-500">At least 10 characters. A few random words make a good passphrase.</p>}
        </div>
        {error && <p role="alert" className="text-sm text-red-600">{error}</p>}
        <button type="submit" disabled={busy} className="w-full rounded bg-slate-900 px-4 py-2 text-white hover:bg-slate-700 disabled:opacity-50">
          {busy ? 'Please wait...' : mode === 'signin' ? 'Sign in' : 'Create account'}
        </button>
      </form>

      <button
        type="button"
        onClick={() => {
          setMode(mode === 'signin' ? 'register' : 'signin')
          setError(null)
        }}
        className="mt-4 text-sm underline"
      >
        {mode === 'signin' ? 'New here? Create an account' : 'Already have an account? Sign in'}
      </button>
    </div>
  )
}
