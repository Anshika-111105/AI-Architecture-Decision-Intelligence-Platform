import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { clearToken, getToken, setToken } from '../features/auth/session'
import { api, ApiError } from './api'

// A fresh Response per call: a body can only be read once.
const reply = (status: number, body?: unknown) =>
  vi.fn().mockImplementation(() => Promise.resolve(new Response(body === undefined ? null : JSON.stringify(body), { status, statusText: 'Status text' })))

beforeEach(() => clearToken())
afterEach(() => vi.unstubAllGlobals())

describe('api()', () => {
  it('sends the token as a bearer header, and nothing when signed out', async () => {
    const f = reply(200, { ok: true })
    vi.stubGlobal('fetch', f)
    await api('/x')
    expect((f.mock.calls[0][1].headers as Record<string, string>).Authorization).toBeUndefined()
    setToken('tok')
    await api('/x')
    expect((f.mock.calls[1][1].headers as Record<string, string>).Authorization).toBe('Bearer tok')
  })

  it('turns FastAPI error details into readable messages', async () => {
    vi.stubGlobal('fetch', reply(409, { detail: 'That email is already registered' }))
    await expect(api('/x')).rejects.toThrow('That email is already registered')
    vi.stubGlobal('fetch', reply(422, { detail: [{ loc: ['body'], msg: 'Value error, peak_rps cannot be lower than rps' }] }))
    await expect(api('/x')).rejects.toThrow('peak_rps cannot be lower than rps')
    vi.stubGlobal('fetch', reply(422, { detail: [{ loc: ['body', 'users'], msg: 'Input should be greater than or equal to 1' }] }))
    await expect(api('/x')).rejects.toThrow('users: Input should be greater than or equal to 1')
  })

  it('falls back to the status line when the body is not JSON', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response('<html>', { status: 502, statusText: 'Bad Gateway' })))
    const err = (await api('/x').catch((e: unknown) => e)) as ApiError
    expect(err).toBeInstanceOf(ApiError)
    expect(err.message).toBe('502 Bad Gateway')
  })

  it('forgets an expired token on 401, but not after a wrong password at login', async () => {
    setToken('old')
    vi.stubGlobal('fetch', reply(401, { detail: 'Not authenticated' }))
    await expect(api('/projects')).rejects.toThrow()
    expect(getToken()).toBeNull()

    setToken('still-good')
    vi.stubGlobal('fetch', reply(401, { detail: 'Invalid email or password' }))
    await expect(api('/auth/login', { method: 'POST' })).rejects.toThrow('Invalid email or password')
    expect(getToken()).toBe('still-good')
  })

  it('handles an empty 204 response', async () => {
    vi.stubGlobal('fetch', reply(204))
    expect(await api('/x', { method: 'DELETE' })).toBeUndefined()
  })
})
