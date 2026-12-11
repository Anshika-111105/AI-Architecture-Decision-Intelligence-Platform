// Tiny typed fetch wrapper. Every call goes to /api/v1/..., which Vite proxies
// to FastAPI in dev (see vite.config.ts) and which MSW intercepts when mocks are on.
import { clearToken, getToken } from '../features/auth/session'

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

/** FastAPI sends `detail` as a string, or as a list of {loc, msg} for validation errors. */
export async function readError(res: Response): Promise<string> {
  try {
    const body = (await res.json()) as { detail?: unknown }
    const d = body?.detail
    if (typeof d === 'string') return d
    if (Array.isArray(d)) {
      const parts = d
        .map((item: { loc?: unknown[]; msg?: string }) => {
          const field = (item.loc ?? []).filter((p) => p !== 'body').join('.')
          const msg = (item.msg ?? '').replace(/^Value error, /, '')
          return field && !msg.includes(field) ? `${field}: ${msg}` : msg
        })
        .filter(Boolean)
      if (parts.length) return parts.join('; ')
    }
  } catch {
    /* not JSON */
  }
  return `${res.status} ${res.statusText}`.trim()
}

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const token = getToken()
  const res = await fetch(`/api/v1${path}`, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
      ...init?.headers,
    },
  })
  if (!res.ok) {
    // An expired or revoked token: forget it, and the app sends the user back to the login page.
    // A wrong password on the login form is also a 401, and must not do that.
    if (res.status === 401 && token && !path.startsWith('/auth/login')) clearToken()
    throw new ApiError(res.status, await readError(res))
  }
  if (res.status === 204) return undefined as T
  return (await res.json()) as T
}

// Flip to false once the real FastAPI routes exist.
export const USE_MOCKS = import.meta.env.DEV && import.meta.env.VITE_USE_MOCKS !== 'false'
