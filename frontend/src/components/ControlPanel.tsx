import { useState } from 'react'
import './ControlPanel.css'

interface ControlPanelProps {
  onGenerate: (prompt: string) => void
  onCluster: () => void
  onReduce: () => void
  loading: boolean
  provider: string
  onProviderChange: (provider: string) => void
}

export default function ControlPanel({
  onGenerate,
  onCluster,
  onReduce,
  loading,
  provider,
  onProviderChange
}: ControlPanelProps) {
  const [prompt, setPrompt] = useState('')
  
  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault()
    if (prompt.trim()) {
      onGenerate(prompt.trim())
      setPrompt('')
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
          <option value="huggingface">Hugging Face (Transformers)</option>
          <option value="llama-cpp">llama.cpp (Local GGUF)</option>
          <option value="mock">Mock (Testing - No Models Needed)</option>
        </select>
        <p className="hint">
          {provider === 'huggingface' 
            ? 'Uses Hugging Face transformers - downloads GPT-2 on first use'
            : provider === 'llama-cpp' 
              ? 'Runs locally using GGUF models' 
              : 'Random embeddings for testing - no model download needed'}
        </p>
      </section>
      
      <section className="control-section">
        <h3>Generate Embedding</h3>
        <form onSubmit={handleSubmit} className="generate-form">
          <textarea
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder="Enter text to embed..."
            rows={3}
          />
          <button type="submit" disabled={loading || !prompt.trim()}>
            {loading ? 'Generating...' : 'Generate'}
          </button>
        </form>
      </section>
      
      <section className="control-section">
        <h3>Analysis</h3>
        <div className="button-group">
          <button 
            onClick={onReduce} 
            disabled={loading}
            className="action-btn"
          >
            Reduce Dimensions (UMAP)
          </button>
          <button 
            onClick={onCluster} 
            disabled={loading}
            className="action-btn"
          >
            Cluster (HDBSCAN)
          </button>
        </div>
      </section>
      
      <section className="control-section">
        <h3>Instructions</h3>
        <ol className="instructions">
          <li>Select a model provider</li>
          <li>Enter text and generate embeddings</li>
          <li>Click "Reduce Dimensions" to visualize</li>
          <li>Click "Cluster" to find groups</li>
        </ol>
      </section>
    </div>
  )
}
