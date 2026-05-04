import { useState, useEffect, useRef, useMemo } from 'react'
import './ControlPanel.css'
import { api, type ModelMeta } from '../services/api'

interface ControlPanelProps {
  onGenerate: (prompt: string) => void
  onGenerateBatch: (prompts: string[]) => void
  onGenerateTrajectory: (prompt: string) => void
  onCluster: () => void
  onReduce: () => void
  onClearEmbeddings: () => void
  onLoadVocabulary: () => void
  embeddingCount: number
  loading: boolean
  isGeneratingTrajectory: boolean
  vocabularyLoading: boolean
  provider: string
  modelName: string
  onProviderChange: (provider: string) => void
  onModelChange: (model: string) => void
}

interface ModelOption {
  value: string
  label: string
  description?: string
}

interface ProviderOption {
  value: string
  label: string
}

type SortKey = 'name' | 'vocab_size' | 'compat'
type SortDir = 'asc' | 'desc'
interface SortEntry { key: SortKey; dir: SortDir }

const MODEL_LIMIT = 15

export default function ControlPanel({
  onGenerate,
  onGenerateBatch,
  onGenerateTrajectory,
  onCluster,
  onReduce,
  onClearEmbeddings,
  onLoadVocabulary,
  embeddingCount,
  loading,
  isGeneratingTrajectory,
  vocabularyLoading,
  provider,
  modelName,
  onProviderChange,
  onModelChange,
}: ControlPanelProps) {
  const [prompt, setPrompt] = useState('')
  const [trajectoryPrompt, setTrajectoryPrompt] = useState('The meaning of life is')
  const [providers, setProviders] = useState<ProviderOption[]>([])
  const [models, setModels] = useState<ModelOption[]>([])
  const [isLoadingModels, setIsLoadingModels] = useState(false)
  const [selectedMeta, setSelectedMeta] = useState<ModelMeta | null>(null)
  const [modelMetas, setModelMetas] = useState<Map<string, ModelMeta>>(new Map())
  const [sortStack, setSortStack] = useState<SortEntry[]>([])
  const [hideIncompatible, setHideIncompatible] = useState(false)
  const fetchedKeysRef = useRef<Set<string>>(new Set())

  // Pagination and search state
  const [offset, setOffset] = useState(0)
  const [search, setSearch] = useState('')
  const [searchInput, setSearchInput] = useState('')

  // Reset metadata cache when provider changes
  useEffect(() => {
    fetchedKeysRef.current = new Set()
    setModelMetas(new Map())
    setSortStack([])
  }, [provider])

  // Fetch providers on mount
  useEffect(() => {
    api.listProvidersWithInfo().then((providerList) => {
      setProviders(providerList)
    }).catch(console.error)
  }, [])

  // Fetch models with pagination and search
  const fetchModels = (newOffset: number = 0, newSearch: string = search) => {
    if (!provider) return
    setIsLoadingModels(true)
    api.listModels(provider, newOffset, MODEL_LIMIT, newSearch || undefined).then((modelList) => {
      setModels(modelList.map(m => ({ value: m.value, label: m.label, description: m.description })))
      setOffset(newOffset)
      setSearch(newSearch)
    }).catch(console.error).finally(() => setIsLoadingModels(false))
  }

  // Initial fetch and when provider changes
  useEffect(() => {
    if (!provider) return
    setOffset(0)
    setSearch('')
    setSearchInput('')
    setIsLoadingModels(true)
    api.listModels(provider, 0, MODEL_LIMIT).then((modelList) => {
      setModels(modelList.map(m => ({ value: m.value, label: m.label, description: m.description })))
    }).catch(console.error).finally(() => setIsLoadingModels(false))
  }, [provider])

  // Fetch metadata for all visible models (for sorting and compat display)
  useEffect(() => {
    if (!provider || models.length === 0) return
    const toFetch = models.filter(m => {
      if (!m.value) return false
      const key = `${provider}:${m.value}`
      if (fetchedKeysRef.current.has(key)) return false
      fetchedKeysRef.current.add(key)
      return true
    })
    if (toFetch.length === 0) return
    Promise.allSettled(
      toFetch.map(m =>
        api.getModelInfo(provider, m.value).then(meta => {
          if (meta) setModelMetas(prev => new Map(prev).set(m.value, meta))
        })
      )
    )
  }, [models, provider])

  // Fetch metadata for the selected model (drives the Selected display)
  useEffect(() => {
    if (!provider || !modelName) { setSelectedMeta(null); return }
    const cached = modelMetas.get(modelName)
    if (cached) { setSelectedMeta(cached); return }
    api.getModelInfo(provider, modelName).then(setSelectedMeta)
  }, [provider, modelName, modelMetas])

  const handleSearch = () => { fetchModels(0, searchInput) }

  const handleSearchKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter') handleSearch()
  }

  const handlePrev = () => { if (offset > 0) fetchModels(offset - MODEL_LIMIT) }
  const handleNext = () => { if (models.length === MODEL_LIMIT) fetchModels(offset + MODEL_LIMIT) }

  const toggleSort = (key: SortKey) => {
    setSortStack(prev => {
      const existing = prev.find(s => s.key === key)
      if (!existing) return [...prev, { key, dir: 'asc' }]
      if (existing.dir === 'asc') return prev.map(s => s.key === key ? { ...s, dir: 'desc' } : s)
      return prev.filter(s => s.key !== key)
    })
  }

  const getSortIndicator = (key: SortKey): string => {
    const idx = sortStack.findIndex(s => s.key === key)
    if (idx === -1) return ''
    const arrow = sortStack[idx].dir === 'asc' ? '▲' : '▼'
    return sortStack.length > 1 ? `${arrow}${idx + 1}` : arrow
  }

  const displayModels = useMemo(() => {
    let list = hideIncompatible
      ? models.filter(m => modelMetas.get(m.value)?.compatible !== false)
      : models

    if (sortStack.length === 0) return list

    return [...list].sort((a, b) => {
      for (const { key, dir } of sortStack) {
        let cmp = 0
        if (key === 'name') {
          cmp = a.label.localeCompare(b.label)
        } else if (key === 'vocab_size') {
          const va = modelMetas.get(a.value)?.vocab_size ?? -1
          const vb = modelMetas.get(b.value)?.vocab_size ?? -1
          cmp = va - vb
        } else if (key === 'compat') {
          const ca = modelMetas.get(a.value)?.compatible === false ? 0 : 1
          const cb = modelMetas.get(b.value)?.compatible === false ? 0 : 1
          cmp = ca - cb
        }
        if (cmp !== 0) return dir === 'asc' ? cmp : -cmp
      }
      return 0
    })
  }, [models, modelMetas, sortStack, hideIncompatible])

  const isBatchMode = prompt.includes('\n')
  const selectedModelLabel = models.find(m => m.value === modelName)?.label ?? modelName

  const handleProviderChange = (newProvider: string) => {
    onProviderChange(newProvider)
    onModelChange('')
  }

  return (
    <div className="control-panel">
      <section className="control-section">
        <h3>Model Provider</h3>
        <select
          value={provider}
          onChange={(e) => handleProviderChange(e.target.value)}
          className="provider-select"
        >
          {providers.map(p => (
            <option key={p.value} value={p.value}>{p.label}</option>
          ))}
        </select>
      </section>

      <section className="control-section">
        <h3>Model</h3>

        {/* Selected model display */}
        <div className="selected-display">
          <span className="selected-label">Selected:</span>
          <span className="selected-model">{selectedModelLabel || 'None'}</span>
          {selectedMeta?.vocab_size != null && (
            <span className="vocab-badge">{selectedMeta.vocab_size.toLocaleString()} tokens</span>
          )}
        </div>
        {selectedMeta && !selectedMeta.compatible && selectedMeta.compat_warnings.length > 0 && (
          <div className="compat-warning" title={selectedMeta.compat_warnings.join(' • ')}>
            ⚠ {selectedMeta.compat_warnings[0]}
          </div>
        )}

        {/* Search and filter row */}
        <div className="model-search">
          <input
            type="text"
            value={searchInput}
            onChange={(e) => setSearchInput(e.target.value)}
            onKeyDown={handleSearchKeyDown}
            placeholder="Search models..."
            className="search-input"
          />
          <button type="button" onClick={handleSearch} className="search-btn">
            Search
          </button>
        </div>

        <label className="filter-toggle">
          <input
            type="checkbox"
            checked={hideIncompatible}
            onChange={(e) => setHideIncompatible(e.target.checked)}
          />
          Hide incompatible
        </label>

        {/* Model list */}
        <div className="model-list-container">
          <table className="model-list">
            <thead>
              <tr>
                <th>
                  <button type="button" className="sort-btn" onClick={() => toggleSort('name')}>
                    Name <span className="sort-indicator">{getSortIndicator('name')}</span>
                  </button>
                </th>
                <th>Stats</th>
                <th>
                  <button type="button" className="sort-btn" onClick={() => toggleSort('vocab_size')}>
                    Vocab <span className="sort-indicator">{getSortIndicator('vocab_size')}</span>
                  </button>
                </th>
                <th>
                  <button type="button" className="sort-btn" onClick={() => toggleSort('compat')}>
                    Compat <span className="sort-indicator">{getSortIndicator('compat')}</span>
                  </button>
                </th>
              </tr>
            </thead>
            <tbody>
              {displayModels.length === 0 ? (
                <tr>
                  <td colSpan={4} className="loading">
                    {!provider ? 'Select a provider first' : isLoadingModels ? 'Loading...' : 'No results'}
                  </td>
                </tr>
              ) : (
                displayModels.map(m => {
                  const meta = modelMetas.get(m.value)
                  return (
                    <tr
                      key={m.value}
                      className={m.value && modelName === m.value ? 'selected' : ''}
                      onClick={() => m.value && onModelChange(m.value)}
                    >
                      <td className="model-name">{m.label}</td>
                      <td className="model-desc">{m.description}</td>
                      <td className="model-vocab">
                        {meta ? (meta.vocab_size != null ? meta.vocab_size.toLocaleString() : '—') : '…'}
                      </td>
                      <td className="model-compat">
                        {meta ? (meta.compatible ? '✓' : '⚠') : '…'}
                      </td>
                    </tr>
                  )
                })
              )}
            </tbody>
          </table>
        </div>

        {/* Pagination controls */}
        <div className="pagination">
          <button
            type="button"
            onClick={handlePrev}
            disabled={offset === 0}
            className="pagination-btn"
          >
            ← Prev
          </button>
          <span className="pagination-info">
            {displayModels.length > 0 ? `${offset + 1}–${offset + displayModels.length}` : '—'}
          </span>
          <button
            type="button"
            onClick={handleNext}
            disabled={models.length < MODEL_LIMIT}
            className="pagination-btn"
          >
            Next →
          </button>
        </div>
      </section>

      <section className="control-section">
        <h3>Load Vocabulary</h3>
        <button
          type="button"
          onClick={onLoadVocabulary}
          disabled={vocabularyLoading || loading || !modelName}
          className={vocabularyLoading ? 'loading' : ''}
        >
          {vocabularyLoading ? 'Loading...' : 'Load Vocabulary'}
        </button>
        <p className="hint">Load model and compute UMAP for 3D visualization</p>
      </section>

      <section className="control-section">
        <h3>Generate Trajectory</h3>
        <form
          onSubmit={(e) => {
            e.preventDefault()
            if (trajectoryPrompt.trim()) onGenerateTrajectory(trajectoryPrompt.trim())
          }}
          className="generate-form"
        >
          <input
            type="text"
            value={trajectoryPrompt}
            onChange={(e) => setTrajectoryPrompt(e.target.value)}
            placeholder="Enter prompt..."
            disabled={isGeneratingTrajectory}
          />
          <button
            type="submit"
            disabled={loading || isGeneratingTrajectory || !trajectoryPrompt.trim()}
            className={isGeneratingTrajectory ? 'generating' : ''}
          >
            {isGeneratingTrajectory ? 'Generating...' : 'Generate Trajectory'}
          </button>
        </form>
      </section>

      <section className="control-section">
        <h3>Generate Embedding</h3>
        <form onSubmit={(e) => {
          e.preventDefault()
          if (isBatchMode) {
            const lines = prompt.split('\n').filter(l => l.trim())
            if (lines.length > 0) { onGenerateBatch(lines); setPrompt('') }
          } else {
            if (prompt.trim()) { onGenerate(prompt.trim()); setPrompt('') }
          }
        }} className="generate-form">
          <textarea
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder={isBatchMode
              ? 'Multiple lines — one text per line'
              : 'Enter text to embed…\n(Multiple lines = batch)'}
            rows={isBatchMode ? 5 : 3}
          />
          <button type="submit" disabled={loading || !prompt.trim()}>
            {loading
              ? 'Processing…'
              : isBatchMode
                ? `Generate All (${prompt.split('\n').filter(l => l.trim()).length})`
                : 'Generate'}
          </button>
        </form>
      </section>

      <section className="control-section">
        <h3>Analysis</h3>
        <div className="analysis-buttons">
          <button
            type="button"
            onClick={onReduce}
            disabled={loading || embeddingCount === 0}
            title={embeddingCount === 0 ? 'Generate embeddings first' : 'Run UMAP dimensionality reduction'}
          >
            UMAP Reduce
          </button>
          <button
            type="button"
            onClick={onCluster}
            disabled={loading || embeddingCount === 0}
            title={embeddingCount === 0 ? 'Generate embeddings first' : 'Run HDBSCAN clustering'}
          >
            HDBSCAN Cluster
          </button>
        </div>
        <button
          type="button"
          className="clear-btn"
          onClick={onClearEmbeddings}
          disabled={embeddingCount === 0}
          title={embeddingCount === 0 ? 'No embeddings to clear' : `Remove all ${embeddingCount} embedding${embeddingCount === 1 ? '' : 's'} from the scene`}
        >
          {embeddingCount > 0 ? `Clear Embeddings (${embeddingCount})` : 'Clear Embeddings'}
        </button>
      </section>
    </div>
  )
}
