import { Navigate, NavLink, Outlet, useLocation } from 'react-router-dom'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { appRoutes } from '../routes'
import { api, USE_MOCKS } from '../lib/api'
import { clearToken, useSession } from '../features/auth/session'

interface Me {
  email: string
  role: string
}

export default function Layout() {
  const { isAuthed } = useSession()
  const location = useLocation()
  const queryClient = useQueryClient()
  const me = useQuery({ queryKey: ['me'], queryFn: () => api<Me>('/auth/me'), enabled: isAuthed })

  // Everything inside the app needs a login. api() clears the token on a 401, which lands here.
  if (!isAuthed) return <Navigate to="/login" replace state={{ from: location.pathname }} />

  function signOut() {
    clearToken()
    queryClient.clear() // drop cached data so the next person on this browser sees none of it
    try {
      localStorage.removeItem('adip.currentProjectId')
    } catch {
      /* nothing to remove */
    }
  }

  return (
    <div className="flex min-h-screen">
      <aside className="w-64 shrink-0 border-r border-slate-200 bg-white p-4">
        <div className="mb-6 text-lg font-bold">ADIP</div>
        <nav className="flex flex-col gap-1">
          {appRoutes.map((r) => (
            <NavLink
              key={r.path}
              to={r.path}
              end
              className={({ isActive }) =>
                `rounded px-3 py-2 text-sm ${isActive ? 'bg-slate-900 text-white' : 'text-slate-700 hover:bg-slate-100'}`
              }
            >
              {r.label}
            </NavLink>
          ))}
        </nav>
        <div className="mt-8 border-t border-slate-200 pt-4 text-sm">
          {me.data && (
            <p className="break-all text-slate-600">
              {me.data.email} <span className="text-xs">({me.data.role})</span>
            </p>
          )}
          <button type="button" onClick={signOut} className="mt-2 rounded border border-slate-300 px-3 py-1.5 hover:bg-slate-100">
            Sign out
          </button>
        </div>
      </aside>
      <main className="flex-1 p-8">
        {USE_MOCKS && (
          <div className="mb-6 rounded border border-amber-300 bg-amber-50 px-4 py-2 text-sm text-amber-900">
            Mock data: values are invented for UI development, not model output.
          </div>
        )}
        <Outlet />
      </main>
    </div>
  )
}
