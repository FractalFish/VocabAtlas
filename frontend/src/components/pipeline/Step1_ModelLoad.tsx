import { useState } from 'react'
import { toast } from 'react-hot-toast'
import { useStore } from '../../hooks/useStore'
import { api } from '../../services/api'
import { ModelSelector } from '../ModelSelector'

export function Step1_ModelLoad() {
  const modelProvider = useStore((s) => s.modelProvider)
  const modelName = useStore((s) => s.modelName)
  const setModelProvider = useStore((s) => s.setModelProvider)
  const setModelName = useStore((s) => s.setModelName)
  const setPipelineStepStatus = useStore((s) => s.setPipelineStepStatus)
  const setPipelineStepConfig = useStore((s) => s.setPipelineStepConfig)
  const invalidatePipelineSteps = useStore((s) => s.invalidatePipelineSteps)
  const pipeline = useStore((s) => s.pipeline)

  const [error, setError] = useState<string | null>(null)

  const handleLoad = async () => {
    if (!modelName) {
      toast.error('Please select a model first')
      return
    }
    setPipelineStepStatus(0, 'active')
    setError(null)
    try {
      await api.loadModel(modelProvider, modelName)
      setPipelineStepConfig(0, { provider: modelProvider, modelName })
      setPipelineStepStatus(0, 'complete')
      invalidatePipelineSteps(1)
      toast.success(`Model ${modelName} loaded`)
    } catch (err) {
      setPipelineStepStatus(0, 'error')
      const msg = err instanceof Error ? err.message : 'Failed to load model'
      setError(msg)
      toast.error(msg)
    }
  }

  const isComplete = pipeline.steps[0].status === 'complete'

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
