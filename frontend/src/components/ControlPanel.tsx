import { useState, useEffect, useRef, useMemo } from 'react'
import './ControlPanel.css'
import { api, type ModelMeta } from '../services/api'
import { useStore } from '../hooks/useStore'
import { DEFAULT_UMAP_PARAMS } from '../hooks/useStore'

interface ControlPanelProps {
  onGenerateTrajectory: (prompt: string) => void
  onCluster: () => void
  onReduce: () => void
  onClearEmbeddings: () => void
  onLoadVocabulary: (forceRefit?: boolean) => void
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
  downloads: number | null
  likes: number | null
  used_storage: number | null
}

interface ProviderOption {
  value: string
  label: string
}

type SortKey = 'name' | 'downloads' | 'storage' | 'vocab_size'
type SortDir = 'asc' | 'desc'
interface SortEntry { key: SortKey; dir: SortDir }

// Fetch this many models from the server at once so sorting spans the full set
const FETCH_LIMIT = 100
const PAGE_SIZE = 15

function formatStorageSize(bytes: number): string {
  const units = ['B', 'KB', 'MB', 'GB', 'TB']
  let value = bytes
  let unitIndex = 0

  while (value >= 1000 && unitIndex < units.length - 1) {
    value /= 1000
    unitIndex += 1
  }

  const precision = value >= 100 ? 0 : 1
  const formatted = value.toFixed(precision).replace(/\.0$/, '')
  return `${formatted} ${units[unitIndex]}`
}

/**
 * Sub-component for trajectory generation token limit controls.
 * Reads/writes directly to the Zustand store's generationParams.
 */
function TrajectoryTokenControls() {
  const generationParams = useStore(state => state.generationParams)
  const setGenerationParams = useStore(state => state.setGenerationParams)
  const setTrajectoryMaxTokens = useStore(state => state.setTrajectoryMaxTokens)
  const setUseCustomTokenLimit = useStore(state => state.setUseCustomTokenLimit)

  const [stopSeqInput, setStopSeqInput] = useState(generationParams.stopSequences.join(', '))

  // Keep local input state in sync with the store if it changes elsewhere
  useEffect(() => {
    setStopSeqInput(generationParams.stopSequences.join(', '))
  }, [generationParams.stopSequences])

  const handleStopSeqBlur = () => {
    const sequences = stopSeqInput
      .split(',')
      .map(s => s.trim())
      .filter(s => s.length > 0)
      // Unescape common patterns: \n → newline, \t → tab
      .map(s => s.replace(/\\n/g, '\n').replace(/\\t/g, '\t'))
    setGenerationParams({ stopSequences: sequences })
  }

  return (
    <div className="trajectory-token-controls">
      <label className="token-toggle" id="token-limit-toggle">
        <span className="token-toggle-label">
          {generationParams.useCustomTokenLimit ? 'Custom token limit' : 'Dynamic (stop at completion)'}
        </span>
        <input
          type="checkbox"
          checked={generationParams.useCustomTokenLimit}
          onChange={(e) => setUseCustomTokenLimit(e.target.checked)}
          className="toggle-input"
        />
        <span className="toggle-switch" />
      </label>
      {generationParams.useCustomTokenLimit && (
        <div className="token-slider" id="max-tokens-slider">
          <div className="token-slider-header">
            <span className="token-slider-label">Max Tokens</span>
            <span className="token-slider-value">{generationParams.trajectoryMaxTokens}</span>
          </div>
          <input
            type="range"
            min={1}
            max={500}
            step={1}
            value={generationParams.trajectoryMaxTokens}
            onChange={(e) => setTrajectoryMaxTokens(parseInt(e.target.value, 10))}
            className="slider-input"
            aria-label="Max tokens for trajectory generation"
          />
          <div className="token-slider-range">
            <span>1</span>
            <span>500</span>
          </div>
        </div>
      )}

      <div className="stop-conditions">
        <span className="stop-conditions-label">Stop Conditions</span>

        <label className="token-toggle" id="repetition-toggle">
          <span className="token-toggle-label">Repetition detection</span>
          <input
            type="checkbox"
            checked={generationParams.enableRepetitionDetection}
            onChange={(e) => setGenerationParams({ enableRepetitionDetection: e.target.checked })}
            className="toggle-input"
          />
          <span className="toggle-switch" />
        </label>

        <div className="stop-seq-input" id="stop-sequences-input">
          <label className="token-slider-label" htmlFor="stop-seq-field">Stop sequences</label>
          <input
            id="stop-seq-field"
            type="text"
            value={stopSeqInput}
            onChange={(e) => setStopSeqInput(e.target.value)}
            onBlur={handleStopSeqBlur}
            onKeyDown={(e) => { if (e.key === 'Enter') handleStopSeqBlur() }}
            placeholder="e.g.  .,  \n,  <|endoftext|>"
            className="stop-seq-text-input"
          />
          <p className="hint">Comma-separated. Use \n for newline.</p>
        </div>
      </div>
    </div>
  )
}

/**
 * Warns when the vocabulary UMAP was fitted in a different embedding space than
 * the space used by trajectory generation. Offers a one-click refit action.
 *
 * Mismatch scenario: vocabulary loaded with input_embeddings (e.g. old cache or
 * sentence-transformers), then user switches to HuggingFace and generates a
 * trajectory whose embeddings are in last_hidden_states. The trajectory floats
 * in the wrong coordinate frame.
 */
function EmbeddingSpaceMismatchWarning({
  onRefit,
  vocabularyLoading,
}: {
  onRefit: () => void
  vocabularyLoading: boolean
}) {
  const vocabularyPositions = useStore(state => state.vocabularyPositions)
  const modelProvider = useStore(state => state.modelProvider)

  // HuggingFace generates trajectories in last_hidden_states space.
  // If the vocabulary was fitted in input_embeddings, the spaces don't match.
  const mismatch =
    vocabularyPositions !== null &&
    vocabularyPositions.embeddingSpace === 'input_embeddings' &&
    modelProvider === 'huggingface'

  if (!mismatch || vocabularyLoading) return null

  return (
    <div className="embedding-space-warning">
      <span className="embedding-space-warning-icon">⚠</span>
      <span className="embedding-space-warning-text">
        Vocabulary was fitted on input embeddings — trajectory positions will not
        align with the vocabulary cloud.
      </span>
      <button
        type="button"
        className="embedding-space-warning-refit"
        onClick={onRefit}
        disabled={vocabularyLoading}
      >
        Refit
      </button>
    </div>
  )
}

export default function ControlPanel({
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
  const umapParams = useStore(state => state.umapParams)
  const setUmapParams = useStore(state => state.setUmapParams)

  const [trajectoryPrompt, setTrajectoryPrompt] = useState('The meaning of life is')
  const [providers, setProviders] = useState<ProviderOption[]>([])
  const [allModels, setAllModels] = useState<ModelOption[]>([])
  const [isLoadingModels, setIsLoadingModels] = useState(false)
  const [selectedMeta, setSelectedMeta] = useState<ModelMeta | null>(null)
  const [modelMetas, setModelMetas] = useState<Map<string, ModelMeta | null>>(new Map())
  const [sortStack, setSortStack] = useState<SortEntry[]>([])
  const [hideIncompatible, setHideIncompatible] = useState(false)
  const [page, setPage] = useState(0)
  const [search, setSearch] = useState('')
  const [searchInput, setSearchInput] = useState('')
  const fetchedKeysRef = useRef<Set<string>>(new Set())

  // Reset everything when provider changes
  useEffect(() => {
    fetchedKeysRef.current = new Set()
    setModelMetas(new Map())
    setSortStack([])
    setPage(0)
  }, [provider])

  // Fetch providers on mount
  useEffect(() => {
    api.listProvidersWithInfo().then(setProviders).catch(console.error)
  }, [])

  // Fetch the full batch of models (client handles pagination)
  const fetchModels = (newSearch: string = search) => {
    if (!provider) return
    setIsLoadingModels(true)
    api.listModels(provider, 0, FETCH_LIMIT, newSearch || undefined).then((modelList) => {
      setAllModels(modelList.map(m => ({ value: m.value, label: m.label, description: m.description, downloads: m.downloads, likes: m.likes, used_storage: m.used_storage })))
      setPage(0)
      setSearch(newSearch)
    }).catch(console.error).finally(() => setIsLoadingModels(false))
  }

  // Initial fetch and when provider changes
  useEffect(() => {
    if (!provider) return
    setSearch('')
    setSearchInput('')
    fetchModels('')
  }, [provider]) // eslint-disable-line react-hooks/exhaustive-deps

  // Keep selected model's meta in sync
  useEffect(() => {
    if (!provider || !modelName) { setSelectedMeta(null); return }
    const cached = modelMetas.get(modelName)
    if (cached) { setSelectedMeta(cached); return }
    api.getModelInfo(provider, modelName).then(setSelectedMeta)
  }, [provider, modelName, modelMetas])

  const handleSearch = () => fetchModels(searchInput)
  const handleSearchKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter') handleSearch()
  }

  const toggleSort = (key: SortKey) => {
    setSortStack(prev => {
      const existing = prev.find(s => s.key === key)
      if (!existing) return [...prev, { key, dir: 'asc' }]
      if (existing.dir === 'asc') return prev.map(s => s.key === key ? { ...s, dir: 'desc' } : s)
      return prev.filter(s => s.key !== key)
    })
    setPage(0)
  }

  const getSortIndicator = (key: SortKey): string => {
    const idx = sortStack.findIndex(s => s.key === key)
    if (idx === -1) return ''
    const arrow = sortStack[idx].dir === 'asc' ? '▲' : '▼'
    return sortStack.length > 1 ? `${arrow}${idx + 1}` : arrow
  }

  // Apply filter + sort to the full set, then paginate
  const sortedFiltered = useMemo(() => {
    let list = hideIncompatible
      ? allModels.filter(m => modelMetas.get(m.value)?.compatible !== false)
      : allModels

    if (sortStack.length === 0) return list

    return [...list].sort((a, b) => {
      for (const { key, dir } of sortStack) {
        let cmp = 0
        if (key === 'name') {
          cmp = a.label.localeCompare(b.label)
        } else if (key === 'downloads') {
          cmp = (a.downloads ?? -1) - (b.downloads ?? -1)
        } else if (key === 'storage') {
          cmp = (a.used_storage ?? modelMetas.get(a.value)?.used_storage ?? -1) - (b.used_storage ?? modelMetas.get(b.value)?.used_storage ?? -1)
        } else if (key === 'vocab_size') {
          const va = modelMetas.get(a.value)?.vocab_size ?? -1
          const vb = modelMetas.get(b.value)?.vocab_size ?? -1
          cmp = va - vb
        }
        if (cmp !== 0) return dir === 'asc' ? cmp : -cmp
      }
      return 0
    })
  }, [allModels, modelMetas, sortStack, hideIncompatible])

  const totalPages = Math.ceil(sortedFiltered.length / PAGE_SIZE)
  const displayModels = useMemo(
    () => sortedFiltered.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE),
    [sortedFiltered, page]
  )

  const shouldHydrateAllMetadata = hideIncompatible || sortStack.some(({ key }) => key === 'storage' || key === 'vocab_size')
  const metadataModels = useMemo(
    () => (shouldHydrateAllMetadata ? allModels : displayModels),
    [shouldHydrateAllMetadata, allModels, displayModels]
  )

  // Hydrate only the visible page by default, but fetch all rows when the current UI state depends on metadata.
  useEffect(() => {
    if (!provider || metadataModels.length === 0) return
    const toFetch = metadataModels.filter(m => {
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
          setModelMetas(prev => new Map(prev).set(m.value, meta))
        })
      )
    )
  }, [metadataModels, provider])

  const selectedModelLabel = allModels.find(m => m.value === modelName)?.label ?? modelName
  const selectedModelOption = allModels.find(m => m.value === modelName)
  const selectedStorageBytes = selectedMeta?.used_storage ?? selectedModelOption?.used_storage ?? null
  const selectedStorageLabel = selectedStorageBytes != null ? formatStorageSize(selectedStorageBytes) : null
  const selectedVocabLabel = selectedMeta?.vocab_size != null ? selectedMeta.vocab_size.toLocaleString() : null

  const handleProviderChange = (newProvider: string) => {
    onProviderChange(newProvider)
    onModelChange('')
  }

  return (
    <div className="control-panel">
      <section className="control-section">
        <h3>Model</h3>

        {/* Provider */}
        <div className="section-sublabel">Provider</div>
        <select
          value={provider}
          onChange={(e) => handleProviderChange(e.target.value)}
          className="provider-select"
        >
          {providers.map(p => (
            <option key={p.value} value={p.value}>{p.label}</option>
          ))}
        </select>

        {/* Selected model display */}
        <div className="selected-display selected-display--spaced">
          <span className="selected-label">Selected:</span>
          <span className="selected-model">{selectedModelLabel || 'None'}</span>
          {(selectedStorageLabel != null || selectedVocabLabel != null) && (
            <span className="selected-metrics">
              {selectedStorageLabel != null && (
                <span className="meta-badge">{selectedStorageLabel}</span>
              )}
              {selectedVocabLabel != null && (
                <span className="meta-badge">{selectedVocabLabel} tokens</span>
              )}
            </span>
          )}
        </div>
        {selectedMeta && !selectedMeta.compatible && selectedMeta.compat_warnings.length > 0 && (
          <div className="compat-warning" title={selectedMeta.compat_warnings.join(' • ')}>
            ⚠ {selectedMeta.compat_warnings[0]}
          </div>
        )}
        {selectedMeta && (
          <div className="model-meta-grid">
            {selectedMeta.architecture && (
              <div className="model-meta-row">
                <span className="model-meta-label">Architecture</span>
                <span className="model-meta-value">{selectedMeta.architecture}</span>
              </div>
            )}
            {selectedMeta.hidden_size != null && (
              <div className="model-meta-row">
                <span className="model-meta-label">Hidden dim</span>
                <span className="model-meta-value">{selectedMeta.hidden_size.toLocaleString()}</span>
              </div>
            )}
            {selectedMeta.num_parameters != null && (
              <div className="model-meta-row">
                <span className="model-meta-label">Parameters</span>
                <span className="model-meta-value">
                  {selectedMeta.num_parameters >= 1e9
                    ? `${(selectedMeta.num_parameters / 1e9).toFixed(2)}B`
                    : selectedMeta.num_parameters >= 1e6
                      ? `${(selectedMeta.num_parameters / 1e6).toFixed(1)}M`
                      : selectedMeta.num_parameters.toLocaleString()}
                </span>
              </div>
            )}
            {selectedMeta.max_position_embeddings != null && (
              <div className="model-meta-row">
                <span className="model-meta-label">Max context</span>
                <span className="model-meta-value">{selectedMeta.max_position_embeddings.toLocaleString()} tokens</span>
              </div>
            )}
          </div>
        )}

        {/* Search and filter */}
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
            onChange={(e) => { setHideIncompatible(e.target.checked); setPage(0) }}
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
                <th>
                  <button type="button" className="sort-btn" onClick={() => toggleSort('downloads')}>
                    Downloads <span className="sort-indicator">{getSortIndicator('downloads')}</span>
                  </button>
                </th>
                <th>
                  <button type="button" className="sort-btn" onClick={() => toggleSort('storage')}>
                    Storage <span className="sort-indicator">{getSortIndicator('storage')}</span>
                  </button>
                </th>
                <th>
                  <button type="button" className="sort-btn" onClick={() => toggleSort('vocab_size')}>
                    Vocab <span className="sort-indicator">{getSortIndicator('vocab_size')}</span>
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
                  const storageBytes = m.used_storage ?? meta?.used_storage ?? null
                  return (
                    <tr
                      key={m.value}
                      className={m.value && modelName === m.value ? 'selected' : ''}
                      onClick={() => m.value && onModelChange(m.value)}
                    >
                      <td className="model-name">
                        {m.label}
                        {meta != null && (
                          <span className={`compat-indicator ${meta.compatible ? 'compat-ok' : 'compat-warn'}`}>
                            {meta.compatible ? '✓' : '⚠'}
                          </span>
                        )}
                      </td>
                      <td className="model-desc">
                        {m.downloads != null ? m.downloads.toLocaleString() : '—'}
                      </td>
                      <td className="model-storage">
                        {storageBytes != null
                          ? formatStorageSize(storageBytes)
                          : meta === undefined
                            ? '…'
                            : '—'}
                      </td>
                      <td className="model-vocab">
                        {meta === undefined ? '…' : meta === null ? '—' : meta.vocab_size != null ? meta.vocab_size.toLocaleString() : '—'}
                      </td>
                    </tr>
                  )
                })
              )}
            </tbody>
          </table>
        </div>

        {/* Client-side pagination */}
        <div className="pagination">
          <button
            type="button"
            onClick={() => setPage(p => Math.max(0, p - 1))}
            disabled={page === 0}
            className="pagination-btn"
          >
            ← Prev
          </button>
          <span className="pagination-info">
            {sortedFiltered.length > 0
              ? `${page * PAGE_SIZE + 1}–${Math.min((page + 1) * PAGE_SIZE, sortedFiltered.length)} of ${sortedFiltered.length}`
              : '—'}
          </span>
          <button
            type="button"
            onClick={() => setPage(p => Math.min(totalPages - 1, p + 1))}
            disabled={page >= totalPages - 1}
            className="pagination-btn"
          >
            Next →
          </button>
        </div>

        {/* UMAP parameters */}
        <hr className="section-divider" />
        <div className="section-sublabel">UMAP Parameters</div>
        <div className="umap-params">
          <div className="umap-param-row">
            <label className="umap-param-label" htmlFor="umap-n-neighbors">
              n_neighbors
              <span className="umap-param-value">{umapParams.nNeighbors}</span>
            </label>
            <input
              id="umap-n-neighbors"
              type="range"
              min={5}
              max={100}
              step={1}
              value={umapParams.nNeighbors}
              onChange={(e) => setUmapParams({ nNeighbors: parseInt(e.target.value, 10) })}
              className="slider-input"
            />
            <div className="slider-range-labels"><span>5</span><span>100</span></div>
            <p className="hint">Local vs global structure balance</p>
          </div>
          <div className="umap-param-row">
            <label className="umap-param-label" htmlFor="umap-min-dist">
              min_dist
              <span className="umap-param-value">{umapParams.minDist.toFixed(2)}</span>
            </label>
            <input
              id="umap-min-dist"
              type="range"
              min={0.0}
              max={0.99}
              step={0.01}
              value={umapParams.minDist}
              onChange={(e) => setUmapParams({ minDist: parseFloat(e.target.value) })}
              className="slider-input"
            />
            <div className="slider-range-labels"><span>0.00</span><span>0.99</span></div>
            <p className="hint">Cluster compactness (low = tight)</p>
          </div>
          <button
            type="button"
            className="reset-btn"
            onClick={() => setUmapParams({ ...DEFAULT_UMAP_PARAMS })}
          >
            Reset to defaults
          </button>
        </div>

        {/* Load Vocabulary */}
        <button
          type="button"
          onClick={() => onLoadVocabulary()}
          disabled={vocabularyLoading || loading || !modelName}
          className={vocabularyLoading ? 'loading' : ''}
        >
          {vocabularyLoading ? 'Loading...' : 'Load Vocabulary'}
        </button>
        <p className="hint">Load model and compute UMAP for 3D visualization</p>
        <EmbeddingSpaceMismatchWarning
          onRefit={() => onLoadVocabulary(true)}
          vocabularyLoading={vocabularyLoading}
        />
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
        <TrajectoryTokenControls />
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
