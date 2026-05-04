import { useState, useEffect } from 'react'
import './ControlPanel.css'
import { api } from '../services/api'
import { useStore } from '../hooks/useStore'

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

const MODEL_LIMIT = 15

/**
 * Sub-component for trajectory generation token limit controls.
 * Reads/writes directly to the Zustand store's generationParams.
 */
function TrajectoryTokenControls() {
  const { generationParams, setGenerationParams, setTrajectoryMaxTokens, setUseCustomTokenLimit } = useStore()
  const [stopSeqInput, setStopSeqInput] = useState(generationParams.stopSequences.join(', '))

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

  // Pagination and search state
  const [offset, setOffset] = useState(0)
  const [search, setSearch] = useState('')
  const [searchInput, setSearchInput] = useState('')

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

  const handleSearch = () => {
    fetchModels(0, searchInput)
  }

  const handleSearchKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter') {
      handleSearch()
    }
  }

  const handlePrev = () => {
    if (offset > 0) {
      fetchModels(offset - MODEL_LIMIT)
    }
  }

  const handleNext = () => {
    if (models.length === MODEL_LIMIT) {
      fetchModels(offset + MODEL_LIMIT)
    }
  }

  const isBatchMode = prompt.includes('\n')

  // Derive display label for selected model from the current page; fall back to the full value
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
        
        {/* Always show selected model */}
        <div className="selected-display">
          <span className="selected-label">Selected:</span>
          <span className="selected-model">{selectedModelLabel || 'None'}</span>
        </div>
        
        {/* Search input */}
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

        {/* Model list with description */}
        <div className="model-list-container">
          <table className="model-list">
            <tbody>
              {models.length === 0 ? (
                <tr>
                  <td className="loading">
                    {!provider ? 'Select a provider first' : isLoadingModels ? 'Loading...' : 'No results'}
                  </td>
                </tr>
              ) : (
                models.map(m => (
                  <tr
                    key={m.value}
                    className={m.value && modelName === m.value ? 'selected' : ''}
                    onClick={() => m.value && onModelChange(m.value)}
                  >
                    <td className="model-name">{m.label}</td>
                    <td className="model-desc">{m.description}</td>
                  </tr>
                ))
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
            {models.length > 0 ? `${offset + 1}–${offset + models.length}` : '—'}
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
        <TrajectoryTokenControls />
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
