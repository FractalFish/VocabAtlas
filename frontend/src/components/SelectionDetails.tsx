import { useStore } from '../hooks/useStore'
import './SelectionDetails.css'

/**
 * SelectionDetails - Shows detailed info about selected embedding/token.
 * 
 * Displays in sidebar instead of cluttering the 3D canvas:
 * - Full text (not truncated)
 * - Token ID
 * - Cluster assignment
 * - 3D position
 * - Vector info (dimensions, magnitude)
 */
export default function SelectionDetails() {
  const { 
    selectedEmbedding,
    selectedStepIndex,
    embeddings, 
    clusters,
    trajectory,
    vocabularyPositions,
    setSelectedEmbedding,
    setSelectedStepIndex,
  } = useStore()
  
  // Find selected item - could be from embeddings, vocabulary, or trajectory
  const selectedEmb = embeddings.find(e => e.id === selectedEmbedding)
  const selectedVocabToken = vocabularyPositions?.tokens.find(t => t.id === selectedEmbedding)
  const selectedStep = selectedStepIndex !== null ? trajectory.steps.find(step => step.step === selectedStepIndex) : null

  const hasSelection = selectedEmb || selectedVocabToken || selectedStep

  if (!hasSelection) {
    return (
      <div className="selection-details empty">
        <h3>Selection Details</h3>
        <p className="empty-message">Click on a point in the 3D view to see details</p>
      </div>
    )
  }
  
  // Handle user embedding
  if (selectedEmb) {
    const clusterIdx = embeddings.findIndex(e => e.id === selectedEmbedding)
    const cluster = clusters[clusterIdx]
    const position = selectedEmb.position
    const vector = selectedEmb.vector
    
    // Calculate vector magnitude if available
    const magnitude = vector 
      ? Math.sqrt(vector.reduce((sum, v) => sum + v * v, 0))
      : null
    
    return (
      <div className="selection-details">
        <div className="selection-header">
          <h3>Selection Details</h3>
          <button 
            className="close-btn" 
            onClick={() => setSelectedEmbedding(null)}
            title="Clear selection"
          >
            ×
          </button>
        </div>
        
        <div className="detail-section">
          <label>Text</label>
          <div className="detail-value text-value">{selectedEmb.text}</div>
        </div>
        
        <div className="detail-section">
          <label>ID</label>
          <div className="detail-value">{selectedEmb.id}</div>
        </div>
        
        {cluster !== undefined && cluster !== -1 && (
          <div className="detail-section">
            <label>Cluster</label>
            <div className="detail-value cluster-badge" data-cluster={cluster % 10}>
              Cluster {cluster}
            </div>
          </div>
        )}
        
        <div className="detail-section">
          <label>3D Position</label>
          <div className="detail-value position-value">
            <span>X: {position[0].toFixed(3)}</span>
            <span>Y: {position[1].toFixed(3)}</span>
            <span>Z: {position[2].toFixed(3)}</span>
          </div>
        </div>
        
        {vector && (
          <div className="detail-section">
            <label>Vector</label>
            <div className="detail-value vector-info">
              <span>{vector.length} dimensions</span>
              {magnitude !== null && (
                <span>|v| = {magnitude.toFixed(4)}</span>
              )}
            </div>
          </div>
        )}
      </div>
    )
  }
  
  // Handle vocabulary token
  if (selectedVocabToken) {
    const position = selectedVocabToken.position
    
    return (
      <div className="selection-details">
        <div className="selection-header">
          <h3>Vocabulary Token</h3>
          <button 
            className="close-btn" 
            onClick={() => setSelectedEmbedding(null)}
            title="Clear selection"
          >
            ×
          </button>
        </div>
        
        <div className="detail-section">
          <label>Token Text</label>
          <div className="detail-value text-value token-text">
            {selectedVocabToken.text || '<special>'}
          </div>
        </div>
        
        <div className="detail-section">
          <label>Token ID</label>
          <div className="detail-value">{selectedVocabToken.id}</div>
        </div>
        
        <div className="detail-section">
          <label>UMAP Position</label>
          <div className="detail-value position-value">
            <span>X: {position[0].toFixed(3)}</span>
            <span>Y: {position[1].toFixed(3)}</span>
            <span>Z: {position[2].toFixed(3)}</span>
          </div>
        </div>
        
        <div className="detail-section">
          <label>Model</label>
          <div className="detail-value">{vocabularyPositions?.modelName || 'Unknown'}</div>
        </div>
       </div>
     )
   }
   
   // Handle trajectory step
   if (selectedStep) {
     return (
       <div className="selection-details">
         <div className="selection-header">
           <h3>Trajectory Step</h3>
           <button 
             className="close-btn" 
             onClick={() => setSelectedStepIndex(null)}
             title="Clear selection"
           >
             ×
           </button>
         </div>
         
         <div className="detail-section">
           <label>Step Number</label>
           <div className="detail-value">{selectedStep.step}</div>
         </div>
         
         <div className="detail-section">
           <label>Selected Token</label>
           <div className="detail-value">{selectedStep.token.text || '<special>'}</div>
         </div>
         
         <div className="detail-section">
           <label>Token ID</label>
           <div className="detail-value">{selectedStep.token.id}</div>
         </div>
         
         <div className="detail-section">
           <label>Probability Mass Count</label>
           <div className="detail-value">{selectedStep.probMassCount !== undefined ? selectedStep.probMassCount : selectedStep.topKTokens.length}</div>
         </div>
         
         <div className="detail-section">
           <label>Entropy (Confidence)</label>
           <div className="detail-value">
             {selectedStep.entropy !== undefined ? selectedStep.entropy.toFixed(4) : 'N/A'} 
             <small> (lower = more confident)</small>
           </div>
         </div>
         
         <div className="detail-section">
           <label>Top-K Alternatives</label>
           <div className="detail-value">{selectedStep.topKTokens.length}</div>
         </div>
       </div>
     )
   }
   
   return null
}
