import { toast } from 'react-hot-toast'
import { useStore } from '../../hooks/useStore'
import '../ControlPanel.css'

export function Step2_EmbeddingSpace() {
  const pipeline = useStore((s) => s.pipeline)
  const setPipelineStepStatus = useStore((s) => s.setPipelineStepStatus)
  const setPipelineStepConfig = useStore((s) => s.setPipelineStepConfig)
  const invalidatePipelineSteps = useStore((s) => s.invalidatePipelineSteps)

  const config = pipeline.steps[1].config
  const embeddingSpace = config.embeddingSpace ?? 'input_embeddings'
  const useBosPrefix = config.useBosPrefix ?? false

  const handleContinue = () => {
    setPipelineStepConfig(1, { embeddingSpace, useBosPrefix })
    setPipelineStepStatus(1, 'complete')
    invalidatePipelineSteps(2)
    toast.success('Embedding space configured')
  }

  return (
    <div>
      <h4>Step 2: Embedding Space</h4>

      <div className="pipeline-field">
        <label>Embedding Source</label>
        <div className="pipeline-radio-group">
          <label className="pipeline-radio">
            <input
              type="radio"
              name="embeddingSpace"
              value="input_embeddings"
              checked={embeddingSpace === 'input_embeddings'}
              onChange={(e) => setPipelineStepConfig(1, { embeddingSpace: e.target.value as 'input_embeddings' })}
            />
            Input Embeddings (token lookup table)
          </label>
          <label className="pipeline-radio">
            <input
              type="radio"
              name="embeddingSpace"
              value="last_hidden_states"
              checked={embeddingSpace === 'last_hidden_states'}
              onChange={(e) => setPipelineStepConfig(1, { embeddingSpace: e.target.value as 'last_hidden_states' })}
              disabled
            />
            Last Hidden States (forward pass) — coming soon
          </label>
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
              onChange={(e) => setPipelineStepConfig(1, { useBosPrefix: e.target.checked })}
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
