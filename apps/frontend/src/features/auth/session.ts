import { useSyncExternalStore } from 'react'

// The login token lives in sessionStorage: it disappears when the tab closes and is not shared
// between tabs. (A script injected into the page could read it; the usual defence is a strict
// Content-Security-Policy plus escaping all output, and httpOnly cookies are a later option.)
const KEY = 'adip.token'
let memory: string | null = null // used when storage is blocked (private mode, tests)
const listeners = new Set<() => void>()
const notify = () => listeners.forEach((l) => l())

export function getToken(): string | null {
  try {
    return sessionStorage.getItem(KEY) ?? memory
  } catch {
    return memory
  }
}

export function setToken(token: string): void {
  memory = token
  try {
    sessionStorage.setItem(KEY, token)
  } catch {
    /* kept in memory only */
  }
  notify()
}

export function clearToken(): void {
  memory = null
  try {
    sessionStorage.removeItem(KEY)
  } catch {
    /* nothing stored */
  }
  notify()
}

function subscribe(l: () => void) {
  listeners.add(l)
  return () => listeners.delete(l)
}

export function useSession() {
  const token = useSyncExternalStore(subscribe, getToken, () => null)
  return { token, isAuthed: token !== null }
}
