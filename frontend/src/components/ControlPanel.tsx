import { useState } from 'react'
import './ControlPanel.css'

interface ControlPanelProps {
  onGenerate: (prompt: string) => void
  onGenerateBatch: (prompts: string[]) => void
  onGenerateTrajectory: (prompt: string) => void
  onCluster: () => void
  onReduce: () => void
  onClearEmbeddings: () => void
  embeddingCount: number
  loading: boolean
  isGeneratingTrajectory: boolean
  provider: string
  onProviderChange: (provider: string) => void
}

const PRESET_PROMPTS = [
  'Hello world',
  'The capital of France is',
  'machine learning',
  'The quick brown fox',
]

const PROVIDERS = [
  { value: 'huggingface', label: 'Hugging Face (Transformers)', hint: 'Downloads GPT-2 on first use' },
  { value: 'sentence-transformers', label: 'Sentence Transformers', hint: 'Lightweight semantic embeddings' },
  { value: 'llama-cpp', label: 'llama.cpp (Local GGUF)', hint: 'Runs locally using GGUF models' },
  { value: 'mock', label: 'Mock (Testing)', hint: 'Random embeddings — no model needed' },
]

export default function ControlPanel({
  onGenerate,
  onGenerateBatch,
  onGenerateTrajectory,
  onCluster,
  onReduce,
  onClearEmbeddings,
  embeddingCount,
  loading,
  isGeneratingTrajectory,
  provider,
  onProviderChange,
}: ControlPanelProps) {
  const [prompt, setPrompt] = useState('')
  const [trajectoryPrompt, setTrajectoryPrompt] = useState('The meaning of life is')

  const isBatchMode = prompt.includes('\n')
  const selectedProvider = PROVIDERS.find(p => p.value === provider)

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault()
    if (isBatchMode) {
      const lines = prompt.split('\n').filter(l => l.trim())
      if (lines.length > 0) { onGenerateBatch(lines); setPrompt('') }
    } else {
      if (prompt.trim()) { onGenerate(prompt.trim()); setPrompt('') }
    }
  }

  return (
    <div className="control-panel">
      <section className="control-section">
        <h3>Model Provider</h3>
        <select
          value={provider}
          onChange={(e) => onProviderChange(e.target.value)}
          className="provider-select"
        >
          {PROVIDERS.map(p => (
            <option key={p.value} value={p.value}>{p.label}</option>
          ))}
        </select>
        {selectedProvider && (
          <p className="hint">{selectedProvider.hint}</p>
        )}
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
        <div className="preset-buttons">
          <span className="preset-label">Try:</span>
          {PRESET_PROMPTS.map((preset) => (
            <button
              key={preset}
              type="button"
              className="preset-btn"
              onClick={() => onGenerate(preset)}
              disabled={loading}
              title={preset}
            >
              {preset.length > 15 ? preset.slice(0, 15) + '…' : preset}
            </button>
          ))}
        </div>
        <form onSubmit={handleSubmit} className="generate-form">
          <textarea
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder={isBatchMode
              ? 'Multiple lines — one text per line'
              : 'Enter text to embed…\n(Multiple lines = batch)'}
            rows={isBatchMode ? 5 : 3}
          />
          <div className="embed-actions">
            <button type="submit" disabled={loading || !prompt.trim()}>
              {loading
                ? 'Processing…'
                : isBatchMode
                  ? `Generate All (${prompt.split('\n').filter(l => l.trim()).length})`
                  : 'Generate'}
            </button>
            <button
              type="button"
              className="clear-btn"
              onClick={onClearEmbeddings}
              disabled={embeddingCount === 0}
              title={embeddingCount === 0 ? 'No embeddings to clear' : `Clear all ${embeddingCount} embedding${embeddingCount === 1 ? '' : 's'}`}
            >
              Clear
            </button>
          </div>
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
      </section>
    </div>
  )
}
