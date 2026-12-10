import { Link, Route, Routes } from 'react-router'
import { JobPage } from './pages/JobPage'
import { UploadPage } from './pages/UploadPage'

export function App() {
  return (
    <div className="app">
      <header className="topbar">
        <Link to="/" className="brand">
          <img src="/favicon.svg" alt="" width={24} height={24} />
          Guitar Isolator
        </Link>
        <span className="tagline">guitar &amp; ukulele stems to practise with</span>
      </header>
      <main>
        <Routes>
          <Route path="/" element={<UploadPage />} />
          <Route path="/jobs/:id" element={<JobPage />} />
          <Route
            path="*"
            element={
              <p>
                Page not found. <Link to="/">Back to the start</Link>
              </p>
            }
          />
        </Routes>
      </main>
    </div>
  )
}
