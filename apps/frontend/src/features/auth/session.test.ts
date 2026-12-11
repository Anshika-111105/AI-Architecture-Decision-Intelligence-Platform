import { afterEach, describe, expect, it, vi } from 'vitest'
import { clearToken, getToken, setToken } from './session'

afterEach(() => {
  clearToken()
  vi.restoreAllMocks()
})

describe('session token', () => {
  it('stores, reads and clears the token', () => {
    expect(getToken()).toBeNull()
    setToken('abc')
    expect(getToken()).toBe('abc')
    expect(sessionStorage.getItem('adip.token')).toBe('abc')
    clearToken()
    expect(getToken()).toBeNull()
    expect(sessionStorage.getItem('adip.token')).toBeNull()
  })

  it('never writes the token to localStorage', () => {
    setToken('abc')
    expect(localStorage.getItem('adip.token')).toBeNull()
  })

  it('keeps working in memory when storage is blocked', () => {
    vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new Error('blocked')
    })
    vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => {
      throw new Error('blocked')
    })
    setToken('mem')
    expect(getToken()).toBe('mem')
  })
})
