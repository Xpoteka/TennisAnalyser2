import { useQuery } from '@tanstack/react-query'

export type Status = 'UP' | 'DOWN'

export interface BackendHealth {
  status: Status
  service: string
  database: Status
}

export async function fetchBackendHealth(): Promise<BackendHealth> {
  const response = await fetch('/api/health')
  if (!response.ok) {
    throw new Error(`Backend health check failed: HTTP ${response.status}`)
  }
  return (await response.json()) as BackendHealth
}

export function useBackendHealth() {
  return useQuery({
    queryKey: ['health', 'backend'],
    queryFn: fetchBackendHealth,
    refetchInterval: 10_000,
    retry: false,
  })
}
