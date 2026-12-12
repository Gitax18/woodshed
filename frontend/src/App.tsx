import { Link, NavLink, Route, Routes } from 'react-router'
import { AddPage } from './pages/AddPage'
import { HelpPage } from './pages/HelpPage'
import { JobPage } from './pages/JobPage'
import { LibraryPage } from './pages/LibraryPage'
import { Mark } from './ui/brand'
import { PlusIcon } from './ui/icons'

export function App() {
  return (
    <>
      <header className="topbar">
        <div className="wrap">
          <Link to="/" className="brand">
            <Mark />
            <span>Woodshed</span>
          </Link>
          <nav aria-label="Main">
            <NavLink to="/" end>
              Songs
            </NavLink>
            <NavLink to="/help">Help</NavLink>
          </nav>
          <Link to="/add" className="add-link">
            <PlusIcon />
            Add a song
          </Link>
        </div>
      </header>
      <main className="wrap">
        <Routes>
          <Route path="/" element={<LibraryPage />} />
          <Route path="/add" element={<AddPage />} />
          <Route path="/help" element={<HelpPage />} />
          <Route path="/jobs/:id" element={<JobPage />} />
          <Route
            path="*"
            element={
              <p className="page">
                Page not found. <Link to="/">Back to your songs</Link>
              </p>
            }
          />
        </Routes>
      </main>
    </>
  )
}
