import { useState, useEffect, useRef, useMemo } from 'react'
import { toast } from 'react-hot-toast'
import { useStore } from '../../hooks/useStore'
import { api, type ModelMeta } from '../../services/api'

interface ModelOption {
  value: string
  label: string
  description?: string
  downloads: number | null
  likes: number | null
  used_storage: number | null
  num_parameters: number | null
}

function formatParamCount(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(1)}B`
  if (n >= 1e6) return `${(n / 1e6).toFixed(0)}M`
  if (n >= 1e3) return `${(n / 1e3).toFixed(0)}K`
  return n.toLocaleString()
}

const FETCH_LIMIT = 100
const PAGE_SIZE = 15

export function Step1_ModelLoad() {
  const modelProvider = useStore((s) => s.modelProvider)
  const modelName = useStore((s) => s.modelName)
  const setModelProvider = useStore((s) => s.setModelProvider)
  const setModelName = useStore((s) => s.setModelName)
  const setPipelineStepStatus = useStore((s) => s.setPipelineStepStatus)
  const setPipelineStepConfig = useStore((s) => s.setPipelineStepConfig)
  const invalidatePipelineSteps = useStore((s) => s.invalidatePipelineSteps)
  const pipeline = useStore((s) => s.pipeline)

  const [providers, setProviders] = useState<Array<{ value: string; label: string }>>([])
  const [models, setModels] = useState<ModelOption[]>([])
  const [modelMeta, setModelMeta] = useState<ModelMeta | null>(null)
  const [loadingProviders, setLoadingProviders] = useState(false)
  const [loadingModels, setLoadingModels] = useState(false)
  const [loadingMeta, setLoadingMeta] = useState(false)
  const [modelSearch, setModelSearch] = useState('')
  const [page, setPage] = useState(0)
  const [error, setError] = useState<string | null>(null)

  const searchDebounceRef = useRef<ReturnType<typeof setTimeout> | null>(null)

  const filteredModels = useMemo(() => {
    const start = page * PAGE_SIZE
    return models.slice(start, start + PAGE_SIZE)
  }, [models, page])

  const totalPages = Math.ceil(models.length / PAGE_SIZE)

  useEffect(() => {
    setLoadingProviders(true)
    api.listProvidersWithInfo()
      .then(setProviders)
      .catch(() => setProviders([]))
      .finally(() => setLoadingProviders(false))
  }, [])

  useEffect(() => {
    if (!modelProvider) return
    setLoadingModels(true)
    setPage(0)
    api.listModels(modelProvider, 0, FETCH_LIMIT, modelSearch || undefined)
      .then((data) => {
        setModels(data.map((m) => ({
          value: m.value,
          label: m.label,
          description: m.description,
          downloads: m.downloads,
          likes: m.likes,
          used_storage: m.used_storage,
          num_parameters: m.num_parameters,
        })))
      })
      .catch(() => setModels([]))
      .finally(() => setLoadingModels(false))
  }, [modelProvider])

  useEffect(() => {
    if (searchDebounceRef.current) clearTimeout(searchDebounceRef.current)
    searchDebounceRef.current = setTimeout(() => {
      if (!modelProvider) return
      setLoadingModels(true)
      setPage(0)
      api.listModels(modelProvider, 0, FETCH_LIMIT, modelSearch || undefined)
        .then((data) => {
          setModels(data.map((m) => ({
            value: m.value,
            label: m.label,
            description: m.description,
            downloads: m.downloads,
            likes: m.likes,
            used_storage: m.used_storage,
            num_parameters: m.num_parameters,
          })))
        })
        .catch(() => setModels([]))
        .finally(() => setLoadingModels(false))
    }, 300)
    return () => { if (searchDebounceRef.current) clearTimeout(searchDebounceRef.current) }
  }, [modelSearch, modelProvider])

  useEffect(() => {
    if (!modelName || !modelProvider) {
      setModelMeta(null)
      return
    }
    setLoadingMeta(true)
    api.getModelInfo(modelProvider, modelName)
      .then((info) => {
        setModelMeta(info)
        if (info && !info.compatible) {
          setError(`Model may be incompatible: ${info.compat_warnings.join(', ')}`)
        } else {
          setError(null)
        }
      })
      .catch(() => setModelMeta(null))
      .finally(() => setLoadingMeta(false))
  }, [modelName, modelProvider])

  const handleLoad = async () => {
    if (!modelName) {
      toast.error('Please select a model first')
      return
    }
    setPipelineStepStatus(0, 'active')
    setError(null)
    try {
      await api.loadModel(modelProvider)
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

      <div className="pipeline-field">
        <label>Provider</label>
        <select
          value={modelProvider}
          onChange={(e) => {
            setModelProvider(e.target.value)
            setModelName('')
            setModelMeta(null)
          }}
          disabled={loadingProviders}
        >
          {providers.map((p) => (
            <option key={p.value} value={p.value}>{p.label}</option>
          ))}
        </select>
      </div>

      <div className="pipeline-field">
        <label>Model</label>
        <input
          type="text"
          value={modelSearch}
          onChange={(e) => setModelSearch(e.target.value)}
          placeholder="Search models..."
          className="pipeline-field"
          style={{ background: '#0f172a', border: '1px solid #334155', borderRadius: 6, padding: '0.4rem 0.6rem', color: '#e2e8f0', fontSize: '0.8rem' }}
        />
        <select
          value={modelName}
          onChange={(e) => setModelName(e.target.value)}
          disabled={loadingModels}
          size={Math.min(5, filteredModels.length + 1)}
          style={{ marginTop: '0.35rem' }}
        >
          <option value="">{loadingModels ? 'Loading...' : 'Select a model'}</option>
          {filteredModels.map((m) => (
            <option key={m.value} value={m.value}>
              {m.label}
              {m.num_parameters ? ` (${formatParamCount(m.num_parameters)})` : ''}
            </option>
          ))}
        </select>
        {totalPages > 1 && (
          <div style={{ display: 'flex', gap: '0.5rem', marginTop: '0.35rem' }}>
            <button className="pipeline-btn" disabled={page <= 0} onClick={() => setPage((p) => p - 1)}>Prev</button>
            <span style={{ fontSize: '0.75rem', color: '#94a3b8', alignSelf: 'center' }}>{page + 1} / {totalPages}</span>
            <button className="pipeline-btn" disabled={page >= totalPages - 1} onClick={() => setPage((p) => p + 1)}>Next</button>
          </div>
        )}
      </div>

      {modelMeta && (
        <div className="pipeline-result">
          <div className="pipeline-result-row"><span>Architecture</span><span>{modelMeta.architecture ?? 'Unknown'}</span></div>
          <div className="pipeline-result-row"><span>Vocab Size</span><span>{modelMeta.vocab_size?.toLocaleString() ?? 'Unknown'}</span></div>
          <div className="pipeline-result-row"><span>Params</span><span>{modelMeta.num_parameters ? formatParamCount(modelMeta.num_parameters) : 'Unknown'}</span></div>
          <div className="pipeline-result-row"><span>Status</span><span>{modelMeta.compatible ? 'Compatible' : 'Warning'}</span></div>
        </div>
      )}

      {error && <p className="pipeline-hint" style={{ color: '#ef4444' }}>{error}</p>}

      <div className="pipeline-actions">
        <button
          className="pipeline-btn primary"
          onClick={handleLoad}
          disabled={!modelName || loadingMeta}
        >
          {isComplete ? 'Reload Model' : 'Load Model'}
        </button>
      </div>
    </div>
  )
}
