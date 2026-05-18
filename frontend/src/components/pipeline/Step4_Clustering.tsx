import { useState, useEffect } from 'react'
import { toast } from 'react-hot-toast'
import { useStore } from '../../hooks/useStore'
import { usePipelineStep } from '../../hooks/usePipelineStep'
import { api } from '../../services/api'
import { Slider } from '../Slider'
import type { ClusteringMethodMeta } from '../../types'
import '../ControlPanel.css'

const SKIP_KEY = 'none'

export function Step4_Clustering() {
  const setClusterResult = useStore((s) => s.setClusterResult)
  const setClusterLoading = useStore((s) => s.setClusterLoading)
  const setClusterError = useStore((s) => s.setClusterError)
  const clusterResult = useStore((s) => s.clusterResult)

  const { config, status, updateConfig, activate, complete, fail } = usePipelineStep(3)

  const [methods, setMethods] = useState<ClusteringMethodMeta[]>([])
  const [fetchError, setFetchError] = useState<string | null>(null)
  const [computing, setComputing] = useState(false)

  useEffect(() => {
    api.getClusteringMethods()
      .then((data) => setMethods(data))
      .catch(() => setFetchError('Failed to load clustering methods'))
  }, [])

  const clusteringMethod = (config.clusteringMethod as string) ?? SKIP_KEY
  const activeMethod = methods.find((m) => m.key === clusteringMethod)
  const visibleParams = activeMethod?.parameters ?? []

  const getParamValue = (key: string, defaultVal: number | string): number | string =>
    ((config.clusteringParams as Record<string, number | string> | undefined)?.[key]) ?? defaultVal

  const handleMethodChange = (method: string) => {
    updateConfig({ clusteringMethod: method, clusteringParams: {} })
  }

  const handleParamChange = (key: string, value: number | string) => {
    updateConfig({ clusteringParams: { ...(config.clusteringParams as Record<string, unknown> | undefined) ?? {}, [key]: value } })
  }

  const handleCompute = async () => {
    if (clusteringMethod === SKIP_KEY) {
      updateConfig({ clusteringMethod: SKIP_KEY })
      setClusterResult(null)
      complete()
      toast.success('Skipped clustering')
      return
    }

    const params: Record<string, unknown> = {}
    for (const p of visibleParams) {
      params[p.key] = getParamValue(p.key, p.default)
    }

    setComputing(true)
    setClusterLoading(true)
    setClusterError(null)
    activate()

    try {
      const result = await api.clusterVocabulary(params)
      setClusterResult(result)
      updateConfig({ clusteringMethod, clusteringParams: params })
      complete()
      toast.success(
        `Found ${result.nClusters} clusters (${(result.noiseFraction * 100).toFixed(1)}% noise)`
      )
    } catch (error) {
      console.error('Clustering failed:', error)
      const detail = (error as { response?: { data?: { detail?: string } } }).response?.data?.detail
        ?? (error instanceof Error ? error.message : '')
      setClusterError(detail || 'Clustering failed')
      fail()
      toast.error(detail || 'Clustering failed')
    } finally {
      setComputing(false)
      setClusterLoading(false)
    }
  }

  const isComplete = status === 'complete'
  const isSkipping = clusteringMethod === SKIP_KEY

  if (fetchError) {
    return (
      <div>
        <h4>Step 4: Clustering</h4>
        <p className="pipeline-error">{fetchError}</p>
      </div>
    )
  }

  if (methods.length === 0) {
    return (
      <div>
        <h4>Step 4: Clustering</h4>
        <p className="pipeline-hint">Loading clustering methods...</p>
      </div>
    )
  }

  return (
    <div>
      <h4>Step 4: Clustering</h4>

      <div className="pipeline-field">
        <label className="section-sublabel">Method</label>
        <select
          value={clusteringMethod}
          onChange={(e) => handleMethodChange(e.target.value)}
        >
          <option value={SKIP_KEY}>None (skip clustering)</option>
          {methods.map((m) => (
            <option key={m.key} value={m.key}>{m.label}</option>
          ))}
        </select>
      </div>

      {!isSkipping && visibleParams.length === 0 && (
        <p className="pipeline-hint">No configurable parameters for this method.</p>
      )}

      {!isSkipping && visibleParams.map((p) => {
        if (p.type === 'choice' && p.options) {
          const selectedVal = String(getParamValue(p.key, p.default))
          return (
            <div key={p.key} className="pipeline-field">
              <label className="section-sublabel">{p.label}</label>
              <select
                value={selectedVal}
                onChange={(e) => handleParamChange(p.key, e.target.value)}
              >
                {p.options.map((opt) => (
                  <option key={opt} value={opt}>{opt}</option>
                ))}
              </select>
              {p.hint && <p className="pipeline-hint">{p.hint}</p>}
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
          disabled={computing}
        >
          {computing ? 'Computing...' : isComplete ? (isSkipping ? 'Skip' : 'Recompute Clusters') : (isSkipping ? 'Skip' : 'Compute Clusters')}
        </button>
      </div>

      {isComplete && clusterResult && !isSkipping && (
        <div className="pipeline-result">
          <div className="pipeline-result-row">
            <span>Clusters</span>
            <span>{clusterResult.nClusters}</span>
          </div>
          <div className="pipeline-result-row">
            <span>Noise</span>
            <span>{(clusterResult.noiseFraction * 100).toFixed(1)}%</span>
          </div>
          <div className="pipeline-result-row">
            <span>Total tokens</span>
            <span>{clusterResult.totalTokens.toLocaleString()}</span>
          </div>
        </div>
      )}
    </div>
  )
}
