import { useState } from 'react'
import { toast } from 'react-hot-toast'
import { useStore } from '../../hooks/useStore'
import { usePipelineStep } from '../../hooks/usePipelineStep'
import { api } from '../../services/api'
import { ModelSelector } from '../ModelSelector'

export function Step1_ModelLoad() {
  const modelProvider = useStore((s) => s.modelProvider)
  const modelName = useStore((s) => s.modelName)
  const setModelProvider = useStore((s) => s.setModelProvider)
  const setModelName = useStore((s) => s.setModelName)
  const invalidatePipelineSteps = useStore((s) => s.invalidatePipelineSteps)
  const setVocabularyPositions = useStore((s) => s.setVocabularyPositions)

  const { status, updateConfig, activate, complete, fail } = usePipelineStep(0)

  const [error, setError] = useState<string | null>(null)

  const handleLoad = async () => {
    if (!modelName) {
      toast.error('Please select a model first')
      return
    }
    activate()
    setError(null)
    try {
      await api.loadModel(modelProvider, modelName)
      updateConfig({ provider: modelProvider, modelName })
      invalidatePipelineSteps(1)
      setVocabularyPositions(null)
      complete()
      toast.success(`Model ${modelName} loaded`)
    } catch (err) {
      fail()
      const msg = (err as { response?: { data?: { detail?: string } } }).response?.data?.detail
        ?? (err instanceof Error ? err.message : 'Failed to load model')
      setError(msg)
      toast.error(msg)
    }
  }

  const isComplete = status === 'complete'

  return (
    <div>
      <h4>Step 1: Load Model</h4>

      <ModelSelector
        provider={modelProvider}
        modelName={modelName}
        onProviderChange={(p) => { setModelProvider(p); setModelName('') }}
        onModelChange={setModelName}
      />

      {error && <p className="hint" style={{ color: '#ef4444', marginTop: '0.5rem' }}>{error}</p>}

      <div className="pipeline-actions">
        <button
          className="pipeline-btn primary"
          onClick={handleLoad}
          disabled={!modelName}
        >
          {isComplete ? 'Reload Model' : 'Load Model'}
        </button>
      </div>
    </div>
  )
}
