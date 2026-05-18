import { useState, useEffect } from 'react'
import { toast } from 'react-hot-toast'
import { useStore } from '../../hooks/useStore'
import { usePipelineStep } from '../../hooks/usePipelineStep'
import { api } from '../../services/api'
import type { EmbeddingSpaceMeta } from '../../types'
import '../ControlPanel.css'

const DEFAULT_EMBEDDING_SPACE = 'input_embeddings'

export function Step2_EmbeddingSpace() {
  const modelProvider = useStore((s) => s.modelProvider)
  const invalidatePipelineSteps = useStore((s) => s.invalidatePipelineSteps)
  const setVocabularyPositions = useStore((s) => s.setVocabularyPositions)
  const { config, updateConfig, complete } = usePipelineStep(1)

  const [spaces, setSpaces] = useState<EmbeddingSpaceMeta[]>([])
  const [fetchError, setFetchError] = useState<string | null>(null)

  useEffect(() => {
    api.getEmbeddingSpaces(modelProvider || undefined)
      .then((data) => {
        setSpaces(data)
        setFetchError(null)
      })
      .catch((err) => {
        const msg = (err as { response?: { data?: { detail?: string } } }).response?.data?.detail
          ?? 'Failed to load embedding spaces'
        setFetchError(msg)
      })
  }, [modelProvider])

  const embeddingSpace = config.embeddingSpace ?? DEFAULT_EMBEDDING_SPACE
  const useBosPrefix = config.useBosPrefix ?? false

  const activeSpace = spaces.find((s) => s.key === embeddingSpace)

  const handleContinue = () => {
    updateConfig({ embeddingSpace, useBosPrefix })
    invalidatePipelineSteps(2)
    setVocabularyPositions(null)
    complete()
    toast.success('Embedding space configured')
  }

  if (fetchError) {
    return (
      <div>
        <h4>Step 2: Embedding Space</h4>
        <p className="pipeline-error">{fetchError}</p>
      </div>
    )
  }

  return (
    <div>
      <h4>Step 2: Embedding Space</h4>

      <div className="pipeline-field">
        <label className="section-sublabel">Embedding Source</label>
        <select
          value={embeddingSpace}
          onChange={(e) => updateConfig({ embeddingSpace: e.target.value })}
          disabled={spaces.length === 0}
        >
          {spaces.length === 0 && (
            <option value={embeddingSpace}>Loading…</option>
          )}
          {spaces.map((s) => (
            <option key={s.key} value={s.key} disabled={!s.available}>
              {s.label}{!s.available ? ' — unavailable' : s.requiresForwardPass ? ' — requires forward pass' : ''}
            </option>
          ))}
        </select>
        {activeSpace && (
          <p className="pipeline-hint">{activeSpace.description}</p>
        )}
      </div>

      {embeddingSpace === 'last_hidden_states' && (
        <div className="pipeline-field">
          <label className="pipeline-toggle">
            <input
              type="checkbox"
              checked={useBosPrefix}
              onChange={(e) => updateConfig({ useBosPrefix: e.target.checked })}
            />
            Prepend BOS token
          </label>
          <p className="pipeline-hint">Adds a beginning-of-sequence token before each single-token forward pass.</p>
        </div>
      )}

      <div className="pipeline-actions">
        <button className="pipeline-btn primary" onClick={handleContinue}>
          Continue
        </button>
      </div>
    </div>
  )
}
