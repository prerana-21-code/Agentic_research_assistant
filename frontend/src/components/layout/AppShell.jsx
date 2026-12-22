import { useState } from 'react'
import { Link, NavLink, Outlet, useNavigate } from 'react-router-dom'
import {
  BookOpenCheck,
  History,
  Home,
  Menu,
  PlusCircle,
  Search,
  Settings,
  X,
} from 'lucide-react'
import { useProjectContext } from '../../hooks/useProjectContext'

function NavItem({ to, icon: Icon, label, end = false, onNavigate = null }) {
  return (
    <NavLink
      to={to}
      end={end}
      onClick={() => {
        if (onNavigate) onNavigate()
      }}
      className={({ isActive }) =>
        `flex items-center gap-3 rounded-xl px-3.5 py-2.5 text-sm font-medium transition-colors ${
          isActive
            ? 'bg-indigo-50 text-indigo-700 ring-1 ring-inset ring-indigo-600/15'
            : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
        }`
      }
    >
      <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
      <span>{label}</span>
    </NavLink>
  )
}

export function AppShell() {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false)
  const navigate = useNavigate()
  const { recentSearches, recentSearchesLoading } = useProjectContext()

  const closeMobile = () => setMobileMenuOpen(false)
  const sidebarRecentItems = recentSearches.slice(0, 8)

  const handleOpenRecentSearch = (entry) => {
    closeMobile()
    navigate(`/projects/${entry.project_id}/discover`, {
      state: { reopenedHistory: entry },
    })
  }

  const sidebarContent = (
    <div className="flex h-full flex-col justify-between bg-white px-3.5 py-5">
      <div className="flex min-h-0 flex-1 flex-col gap-6">
        <div className="flex items-center justify-between px-1.5">
          <Link
            to="/"
            onClick={closeMobile}
            className="flex items-center gap-2.5 rounded-xl focus:outline-none focus:ring-2 focus:ring-indigo-500/30"
          >
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-indigo-600 text-white shadow-sm">
              <BookOpenCheck className="h-5 w-5" aria-hidden="true" />
            </div>
            <div>
              <p className="text-sm font-semibold leading-tight text-slate-900">
                Research Assistant
              </p>
              <p className="text-[11px] font-medium text-slate-500">
                AI Literature Workspace
              </p>
            </div>
          </Link>
          <button
            type="button"
            aria-label="Close navigation menu"
            onClick={closeMobile}
            className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-100 lg:hidden"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <nav className="space-y-1" aria-label="Primary navigation">
          <NavItem to="/" icon={Home} label="Home" end onNavigate={closeMobile} />
          <NavItem
            to="/new-research"
            icon={PlusCircle}
            label="New Research"
            end
            onNavigate={closeMobile}
          />
          <NavItem
            to="/recent-searches"
            icon={History}
            label="Recent Searches"
            end
            onNavigate={closeMobile}
          />
          <NavItem
            to="/settings"
            icon={Settings}
            label="Settings"
            end
            onNavigate={closeMobile}
          />
        </nav>

        <div className="flex min-h-0 flex-1 flex-col border-t border-slate-100 pt-4">
          <div className="mb-2 flex items-center justify-between px-2">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Recent Searches
            </span>
            {recentSearches.length > 8 ? (
              <Link
                to="/recent-searches"
                onClick={closeMobile}
                className="text-[11px] font-medium text-indigo-600 hover:text-indigo-700"
              >
                All
              </Link>
            ) : null}
          </div>

          <div className="min-h-0 flex-1 space-y-1 overflow-y-auto pr-1">
            {recentSearchesLoading && sidebarRecentItems.length === 0 ? (
              <p className="px-2 py-2 text-xs text-slate-400">Loading recent searches...</p>
            ) : sidebarRecentItems.length === 0 ? (
              <p className="px-2 py-2 text-xs text-slate-400">No recent paper searches yet.</p>
            ) : (
              sidebarRecentItems.map((entry) => (
                <button
                  key={`${entry.project_id}-${entry.id}`}
                  type="button"
                  onClick={() => handleOpenRecentSearch(entry)}
                  title={entry.query}
                  className="flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-xs text-slate-600 transition-colors hover:bg-slate-100 hover:text-slate-900"
                >
                  <Search className="h-3.5 w-3.5 shrink-0 text-slate-400" aria-hidden="true" />
                  <span className="min-w-0 flex-1 truncate font-medium">{entry.query}</span>
                </button>
              ))
            )}
          </div>
        </div>
      </div>
    </div>
  )

  return (
    <div className="flex min-h-screen bg-slate-50 text-slate-900">
      {/* Desktop Sidebar */}
      <aside className="hidden w-64 shrink-0 border-r border-slate-200 bg-white lg:block">
        <div className="sticky top-0 h-screen overflow-hidden">{sidebarContent}</div>
      </aside>

      {/* Mobile Drawer */}
      {mobileMenuOpen ? (
        <div className="fixed inset-0 z-40 flex lg:hidden">
          <div
            className="fixed inset-0 bg-slate-900/40"
            onClick={closeMobile}
            aria-hidden="true"
          />
          <aside className="relative z-10 w-72 max-w-[85vw] border-r border-slate-200 bg-white shadow-xl">
            {sidebarContent}
          </aside>
        </div>
      ) : null}

      {/* Main Content Shell */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-20 border-b border-slate-200 bg-white/95 backdrop-blur lg:hidden">
          <div className="flex items-center justify-between px-4 py-3">
            <div className="flex items-center gap-3">
              <button
                type="button"
                aria-label="Open navigation menu"
                onClick={() => setMobileMenuOpen(true)}
                className="rounded-lg border border-slate-200 p-2 text-slate-600 hover:bg-slate-100"
              >
                <Menu className="h-5 w-5" />
              </button>
              <Link to="/" className="text-sm font-semibold text-slate-900">
                Research Assistant
              </Link>
            </div>
            <Link
              to="/new-research"
              className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-700"
            >
              <PlusCircle className="h-3.5 w-3.5" aria-hidden="true" />
              New Research
            </Link>
          </div>
        </header>

        <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-6 sm:px-6 sm:py-8 lg:px-10">
          <Outlet />
        </main>
      </div>
    </div>
  )
}
