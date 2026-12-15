import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen, within } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { HomePage } from './HomePage'

function renderPage() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <HomePage />
    </QueryClientProvider>,
  )
}

const row = (name: string) => screen.getByText(name).closest('li') as HTMLElement

afterEach(() => vi.unstubAllGlobals())

describe('HomePage', () => {
  it('shows backend and database status', async () => {
    const body = { status: 'UP', service: 'backend', database: 'DOWN' }
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify(body))))

    renderPage()

    expect(await within(row('Database')).findByText('DOWN')).toBeInTheDocument()
    expect(within(row('Backend')).getByText('UP')).toBeInTheDocument()
  })

  it('shows the backend as down when it cannot be reached', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Failed to fetch')))

    renderPage()

    expect(await within(row('Backend')).findByText('DOWN')).toBeInTheDocument()
    expect(within(row('Database')).getByText('UNKNOWN')).toBeInTheDocument()
  })
})
