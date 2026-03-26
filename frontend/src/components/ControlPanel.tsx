import { useState } from 'react'
import './ControlPanel.css'

interface ControlPanelProps {
  onGenerate: (prompt: string) => void
  onGenerateBatch: (prompts: string[]) => void
  onGenerateTrajectory: (prompt: string) => void
  onCluster: () => void
  onReduce: () => void
  loading: boolean
  isGeneratingTrajectory: boolean
  provider: string
  onProviderChange: (provider: string) => void
}

// Preset prompts for quick testing
const PRESET_PROMPTS = [
  "Hello world",
  "The capital of France is",
  "machine learning",
  "artificial intelligence",
  "What is the meaning of life?",
  "The quick brown fox jumps over the lazy dog"
]

export default function ControlPanel({
  onGenerate,
  onGenerateBatch,
  onGenerateTrajectory,
  onCluster,
  onReduce,
  loading,
  isGeneratingTrajectory,
  provider,
  onProviderChange
}: ControlPanelProps) {
  const [prompt, setPrompt] = useState('')
  const [trajectoryPrompt, setTrajectoryPrompt] = useState('The meaning of life is')
  
  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault()
    if (prompt.trim()) {
      onGenerate(prompt.trim())
      setPrompt('')
    }
  }
  
  const handleBatchSubmit = (e: React.FormEvent) => {
    e.preventDefault()
    const lines = prompt.split('\n').filter(line => line.trim())
    if (lines.length > 0) {
      onGenerateBatch(lines)
      setPrompt('')
    }
  }
  
  const handlePresetSubmit = (preset: string) => {
    onGenerate(preset)
  }
  
  const isBatchMode = prompt.includes('\n')

  return (
    <div className="control-panel">
      <section className="control-section">
        <h3 id="provider-heading">Model Provider</h3>
        <select 
          value={provider} 
          onChange={(e) => onProviderChange(e.target.value)}
          className="provider-select"
          aria-labelledby="provider-heading"
          aria-describedby="provider-hint"
        >
          <option value="huggingface">Hugging Face (Transformers)</option>
          <option value="llama-cpp">llama.cpp (Local GGUF)</option>
          <option value="mock">Mock (Testing - No Models Needed)</option>
        </select>
        <p className="hint" id="provider-hint">
          {provider === 'huggingface' 
            ? 'Uses Hugging Face transformers - downloads GPT-2 on first use'
            : provider === 'llama-cpp' 
              ? 'Runs locally using GGUF models' 
              : 'Random embeddings for testing - no model download needed'}
        </p>
      </section>
      
      <section className="control-section">
        <h3 id="generate-heading">Generate Embedding</h3>
        
        {/* Preset Examples */}
        <div className="preset-buttons" role="group" aria-label="Preset text examples">
          <span className="preset-label">Try:</span>
          {PRESET_PROMPTS.slice(0, 4).map((preset, idx) => (
            <button 
              key={`preset-${preset.slice(0, 10)}`}
              type="button"
              className="preset-btn"
              onClick={() => handlePresetSubmit(preset)}
              disabled={loading}
              title={preset}
              aria-label={`Generate embedding for: ${preset}`}
            >
              {preset.length > 15 ? preset.substring(0, 15) + '...' : preset}
            </button>
          ))}
        </div>
        
        <form onSubmit={isBatchMode ? handleBatchSubmit : handleSubmit} className="generate-form">
          <textarea
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder={isBatchMode 
              ? "Multiple lines detected - will process all\nOne text per line" 
              : "Enter text to embed...\n(Use multiple lines for batch)"}
            rows={isBatchMode ? 5 : 3}
            aria-labelledby="generate-heading"
            aria-describedby="batch-hint"
          />
          <p id="batch-hint" className="sr-only">
            Enter text to generate embeddings. Use multiple lines for batch processing.
          </p>
          {isBatchMode ? (
            <button type="submit" disabled={loading || !prompt.trim()} className="batch-submit">
              {loading ? 'Processing...' : `Generate All (${prompt.split('\n').filter(l => l.trim()).length})`}
            </button>
          ) : (
            <button type="submit" disabled={loading || !prompt.trim()}>
              {loading ? 'Generating...' : 'Generate'}
            </button>
          )}
        </form>
      </section>
      
      <section className="control-section">
        <h3 id="trajectory-heading">Generate Trajectory</h3>
        <p className="hint">
          Watch LLM generation unfold in 3D latent space
        </p>
        <form 
          onSubmit={(e) => {
            e.preventDefault()
            if (trajectoryPrompt.trim()) {
              onGenerateTrajectory(trajectoryPrompt.trim())
            }
          }} 
          className="generate-form"
        >
          <input
            type="text"
            value={trajectoryPrompt}
            onChange={(e) => setTrajectoryPrompt(e.target.value)}
            placeholder="Enter prompt for trajectory..."
            aria-labelledby="trajectory-heading"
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
          <li>Select Hugging Face provider for real embeddings</li>
          <li>Click preset buttons or enter custom text</li>
          <li>For multiple: enter one text per line</li>
          <li>Click "Reduce Dimensions" to visualize</li>
          <li>Click "Cluster" to find semantic groups</li>
        </ol>
      </section>
    </div>
  )
}
