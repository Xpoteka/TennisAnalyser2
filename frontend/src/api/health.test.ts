import { afterEach, describe, expect, it, vi } from 'vitest'
import { fetchBackendHealth } from './health'

afterEach(() => vi.unstubAllGlobals())

describe('fetchBackendHealth', () => {
  it('returns the parsed health response', async () => {
    const body = { status: 'UP', service: 'backend', database: 'UP' }
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify(body))))

    await expect(fetchBackendHealth()).resolves.toEqual(body)
    expect(fetch).toHaveBeenCalledWith('/api/health')
  })

  it('throws on a non-OK response', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response('', { status: 502 })))

    await expect(fetchBackendHealth()).rejects.toThrow('HTTP 502')
  })
})
