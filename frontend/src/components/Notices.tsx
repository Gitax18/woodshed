import type { ModelsInfo } from '../api'

export function Notices({ models }: { models: ModelsInfo | null }) {
  if (!models) return null
  return (
    <>
      {models.fake && (
        <p className="notice" role="status">
          Stand-in models are running (<code>make dev-fake</code>): the stems are simple filters, good for trying the app, not
          for practice.
        </p>
      )}
      {models.missing_weights.length > 0 && !models.fake && (
        <p className="notice notice-warn" role="status">
          Model weights are missing ({models.missing_weights.join(', ')}): run <code>make fetch-models</code>
          {models.guitar_only ? '.' : ', or separate on Colab and import the zip.'}
        </p>
      )}
    </>
  )
}
