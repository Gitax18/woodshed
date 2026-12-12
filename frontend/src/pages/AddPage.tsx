import { useLocation } from 'react-router'
import { AddSong } from '../components/AddSong'
import { Notices } from '../components/Notices'
import { useModels } from '../hooks/useModels'

export function AddPage() {
  const { models, error } = useModels()
  const dropped = (useLocation().state as { file?: File } | null)?.file ?? null
  return (
    <div className="page narrow">
      <h1>Add a song</h1>
      <Notices models={models} />
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      <AddSong models={models} initialFile={dropped} />
    </div>
  )
}
