import { useBackendHealth, type Status } from '../api/health'

function StatusRow({ label, status }: { label: string; status: Status | 'UNKNOWN' }) {
  const colour =
    status === 'UP' ? 'bg-emerald-500' : status === 'DOWN' ? 'bg-red-500' : 'bg-slate-400'
  return (
    <li className="flex items-center justify-between py-3">
      <span>{label}</span>
      <span className="flex items-center gap-2 font-medium">
        <span className={`size-2.5 rounded-full ${colour}`} aria-hidden />
        {status}
      </span>
    </li>
  )
}

export function HomePage() {
  const health = useBackendHealth()
  const backend: Status | 'UNKNOWN' = health.isError ? 'DOWN' : (health.data?.status ?? 'UNKNOWN')
  const database: Status | 'UNKNOWN' = health.isError ? 'UNKNOWN' : (health.data?.database ?? 'UNKNOWN')

  return (
    <main className="mx-auto max-w-md px-4 py-8">
      <h1 className="text-2xl font-semibold">Tennis Analyser</h1>
      <p className="mt-1 text-sm text-slate-500">System status</p>
      <ul className="mt-6 divide-y divide-slate-200 rounded-xl bg-white px-4 shadow-sm">
        <StatusRow label="Backend" status={backend} />
        <StatusRow label="Database" status={database} />
      </ul>
      {health.isPending && <p className="mt-4 text-sm text-slate-500">Checking…</p>}
    </main>
  )
}
