import { toast } from 'react-hot-toast'
import { usePipelineStep } from '../../hooks/usePipelineStep'
import { DEFAULT_EMBEDDING_SPACE, EMBEDDING_SPACE_OPTIONS } from '../../constants/pipeline'
import '../ControlPanel.css'

export function Step2_EmbeddingSpace() {
  const { config, updateConfig, complete } = usePipelineStep(1)

  const embeddingSpace = config.embeddingSpace ?? DEFAULT_EMBEDDING_SPACE
  const useBosPrefix = config.useBosPrefix ?? false

  const handleContinue = () => {
    updateConfig({ embeddingSpace, useBosPrefix })
    complete()
    toast.success('Embedding space configured')
  }

  return (
    <div>
      <h4>Step 2: Embedding Space</h4>

      <div className="pipeline-field">
        <label>Embedding Source</label>
        <div className="pipeline-radio-group">
          {EMBEDDING_SPACE_OPTIONS.map((opt) => (
            <label key={opt.value} className="pipeline-radio">
              <input
                type="radio"
                name="embeddingSpace"
                value={opt.value}
                checked={embeddingSpace === opt.value}
                onChange={(e) => updateConfig({ embeddingSpace: e.target.value as typeof opt.value })}
                disabled={!opt.available}
              />
              {opt.label} {!opt.available && '— coming soon'}
            </label>
          ))}
        </div>
        <p className="pipeline-hint">
          Input embeddings are the model&apos;s token lookup table — fast and stable.
          Last hidden states require a forward pass through the model.
        </p>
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
          <p className="pipeline-hint">Adds a beginning-of-sequence token before extraction.</p>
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
