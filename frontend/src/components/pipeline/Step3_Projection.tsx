import { useState, useEffect } from 'react'
import { toast } from 'react-hot-toast'
import { useStore } from '../../hooks/useStore'
import { usePipelineStep } from '../../hooks/usePipelineStep'
import { api } from '../../services/api'
import { Slider } from '../Slider'
import type { ProjectionMethodMeta } from '../../types'
import '../ControlPanel.css'

// n_components is always 3 for 3D visualization; random_state is fixed for reproducibility
const HIDDEN_PARAMS = new Set(['random_state', 'n_components'])

const METRIC_DESCRIPTIONS: Record<string, string> = {
  cosine: 'Angle between vectors, independent of magnitude. Recommended for token embeddings where direction encodes meaning.',
  euclidean: 'Straight-line distance. Works well when all embedding dimensions have comparable scale.',
  manhattan: 'Sum of absolute per-axis differences. More robust to outliers than euclidean.',
}

export function Step3_Projection() {
  const modelProvider = useStore((s) => s.modelProvider)
  const modelName = useStore((s) => s.modelName)
  const embeddingSpace = useStore((s) => (s.pipeline.steps[1].config.embeddingSpace as string | undefined) ?? 'input_embeddings')
  const setVocabularyPositions = useStore((s) => s.setVocabularyPositions)
  const clearVocabularyPositions = useStore((s) => s.clearVocabularyPositions)
  const setVocabularyLoading = useStore((s) => s.setVocabularyLoading)
  const setVocabularyError = useStore((s) => s.setVocabularyError)
  const invalidatePipelineSteps = useStore((s) => s.invalidatePipelineSteps)
  const vocabularyPositions = useStore((s) => s.vocabularyPositions)

  const { config, updateConfig, activate, complete, fail } = usePipelineStep(2)

  const [methods, setMethods] = useState<ProjectionMethodMeta[]>([])
  const [fetchError, setFetchError] = useState<string | null>(null)
  const [computing, setComputing] = useState(false)

  useEffect(() => {
    api.getProjectionMethods()
      .then((data) => setMethods(data))
      .catch(() => setFetchError('Failed to load projection methods'))
  }, [])

  const projectionMethod = config.projectionMethod ?? (methods[0]?.key ?? 'umap')
  const activeMethod = methods.find((m) => m.key === projectionMethod)
  const visibleParams = (activeMethod?.parameters ?? []).filter((p) => !HIDDEN_PARAMS.has(p.key))

  const getParamValue = (key: string, defaultVal: number | string): number | string =>
    ((config.projectionParams as Record<string, number | string> | undefined)?.[key]) ?? defaultVal

  const handleMethodChange = (method: string) => {
    updateConfig({ projectionMethod: method, projectionParams: {} })
  }

  const handleParamChange = (key: string, value: number | string) => {
    updateConfig({ projectionParams: { ...(config.projectionParams as Record<string, unknown> | undefined) ?? {}, [key]: value } })
  }

  const handleCompute = async () => {
    if (!modelName) {
      toast.error('Please complete Step 1 (Model Load) first')
      return
    }

    const params: Record<string, unknown> = {}
    for (const p of visibleParams) {
      params[p.key] = getParamValue(p.key, p.default)
    }

    setComputing(true)
    setVocabularyLoading(true)
    setVocabularyError(null)
    activate()

    try {
      const positions = await api.getVocabularyPositions(
        modelProvider,
        modelName,
        projectionMethod,
        embeddingSpace,
        Object.keys(params).length > 0 ? params : undefined
      )
      setVocabularyPositions(positions)
      updateConfig({ projectionMethod, projectionParams: params })
      invalidatePipelineSteps(3)
      complete()
      toast.success(
        `Projected ${positions.vocabSize.toLocaleString()} tokens via ${positions.projectionMethod ?? projectionMethod}${positions.isCached ? ' (cached)' : ''}`
      )
    } catch (error) {
      console.error('Projection failed:', error)
      const detail = (error as { response?: { data?: { detail?: string } } }).response?.data?.detail
        ?? (error instanceof Error ? error.message : '')
      setVocabularyError(detail || 'Projection failed')
      fail()
      toast.error(detail || 'Projection failed')
    } finally {
      setComputing(false)
      setVocabularyLoading(false)
    }
  }

  if (fetchError) {
    return (
      <div>
        <h4>Step 3: Projection</h4>
        <p className="pipeline-error">{fetchError}</p>
      </div>
    )
  }

  if (methods.length === 0) {
    return (
      <div>
        <h4>Step 3: Projection</h4>
        <p className="pipeline-hint">Loading projection methods...</p>
      </div>
    )
  }

  return (
    <div>
      <h4>Step 3: Projection</h4>

      <div className="pipeline-field">
        <label className="section-sublabel">Method</label>
        <select
          value={projectionMethod}
          onChange={(e) => handleMethodChange(e.target.value)}
        >
          {methods.map((m) => (
            <option key={m.key} value={m.key}>{m.label}</option>
          ))}
        </select>
      </div>

      {visibleParams.length === 0 && (
        <p className="pipeline-hint">No configurable parameters for this method.</p>
      )}

      {visibleParams.map((p) => {
        if (p.type === 'choice' && p.options) {
          const selectedVal = String(getParamValue(p.key, p.default))
          const optionDescriptions: Record<string, string> = p.key === 'metric' ? METRIC_DESCRIPTIONS : {}
          const selectedDesc = optionDescriptions[selectedVal]
          return (
            <div key={p.key} className="pipeline-field">
              <label className="section-sublabel">{p.label}</label>
              <select
                value={selectedVal}
                onChange={(e) => handleParamChange(p.key, e.target.value)}
              >
                {p.options.map((opt) => (
                  <option key={opt} value={opt} title={optionDescriptions[opt]}>{opt}</option>
                ))}
              </select>
              {selectedDesc && <p className="pipeline-hint">{selectedDesc}</p>}
              {!selectedDesc && p.hint && <p className="pipeline-hint">{p.hint}</p>}
            </div>
          )
        }

        return (
          <Slider
            key={p.key}
            label={p.label}
            min={p.min!}
            max={p.max!}
            step={p.step!}
            value={Number(getParamValue(p.key, p.default))}
            onChange={(v) => handleParamChange(p.key, v)}
            formatValue={p.type === 'float' ? (v) => v.toFixed(2) : undefined}
            hint={p.hint}
          />
        )
      })}

      <div className="pipeline-actions">
        <button
          className="pipeline-btn primary"
          onClick={handleCompute}
          disabled={computing || !modelName}
        >
          {computing ? 'Computing...' : 'Compute Projection'}
        </button>
        {vocabularyPositions && (
          <button
            className="pipeline-btn danger"
            onClick={clearVocabularyPositions}
            title="Clear vocabulary projection"
          >
            Clear
          </button>
        )}
      </div>
    </div>
  )
}
