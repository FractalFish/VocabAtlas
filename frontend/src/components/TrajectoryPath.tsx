import { useEffect, useMemo, useRef, useState } from 'react'
import { useFrame } from '@react-three/fiber'
import { Line, Html } from '@react-three/drei'
import * as THREE from 'three'
import { useStore } from '../hooks/useStore'
import type { TrajectoryStep, TokenInfo, VocabularyToken } from '../types'

// Probability to color mapping (red = low, yellow = medium, green = high)
function probabilityToColor(probability: number): THREE.Color {
  // Clamp to 0-1
  const p = Math.max(0, Math.min(1, probability))
  
  // Red (low) -> Yellow (medium) -> Green (high)
  // Using HSL for smooth gradient: H=0 (red) -> H=60 (yellow) -> H=120 (green)
  const hue = p * 120 / 360  // 0 to 0.33 in three.js HSL
  const saturation = 0.8
  const lightness = 0.5
  
  const color = new THREE.Color()
  color.setHSL(hue, saturation, lightness)
  return color
}

// Calculate Shannon entropy from probability distribution
function calculateEntropy(probabilities: number[]): number {
  if (probabilities.length === 0) return 0
  
  // Normalize probabilities to sum to 1
  const sum = probabilities.reduce((a, b) => a + b, 0)
  if (sum <= 0) return 0
  
  const normalized = probabilities.map(p => p / sum)
  
  // Calculate entropy: H = -sum(p_i * log2(p_i))
  let entropy = 0
  for (const p of normalized) {
    if (p > 0) {
      entropy -= p * Math.log2(p)
    }
  }
  
  return entropy
}

// Normalize entropy to 0-1 range (max entropy = log2(n) where n = number of tokens)
function normalizeEntropy(entropy: number, tokenCount: number): number {
  if (tokenCount <= 1) return 0
  const maxEntropy = Math.log2(tokenCount)
  return maxEntropy > 0 ? entropy / maxEntropy : 0
}

// Cosine similarity between two vectors
function cosineSimilarity(a: number[], b: number[]): number {
  if (a.length !== b.length || a.length === 0) return 0
  let dot = 0
  let normA = 0
  let normB = 0
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i]
    normA += a[i] * a[i]
    normB += b[i] * b[i]
  }
  if (normA === 0 || normB === 0) return 0
  return dot / (Math.sqrt(normA) * Math.sqrt(normB))
}

// Filter tokens by probability mass (top-p)
function filterTokensByProbabilityMass(
  tokens: TokenInfo[],
  topP: number = 0.9
): { filtered: TokenInfo[]; count: number } {
  if (tokens.length === 0) return { filtered: [], count: 0 }
  
  // Sort tokens by probability (descending)
  const sortedTokens = [...tokens].sort((a, b) => b.probability - a.probability)
  
  // Calculate cumulative probability
  let cumulativeProbability = 0
  const filtered: TokenInfo[] = []
  
  for (const token of sortedTokens) {
    cumulativeProbability += token.probability
    filtered.push(token)
    
    // Stop when we reach the top_p threshold
    if (cumulativeProbability >= topP) break
  }
  
  return { filtered, count: filtered.length }
}

// Calculate branch positions around a main position (FALLBACK - used when vocabulary positions unavailable)
function calculateFallbackBranchPositions(
  mainPosition: [number, number, number],
  branchCount: number,
  branchLength: number = 0.3
): [number, number, number][] {
  if (branchCount === 0) return []
  
  const positions: [number, number, number][] = []
  const [x, y, z] = mainPosition
  
  // Distribute branches in a circle around the main position
  // NOTE: This is a geometric fallback when real UMAP positions are unavailable
  for (let i = 0; i < branchCount; i++) {
    const angle = (i / branchCount) * Math.PI * 2
    const branchX = x + Math.cos(angle) * branchLength
    // Deterministic vertical variation based on index
    const branchY = y + ((i % 3) - 1) * branchLength * 0.2
    const branchZ = z + Math.sin(angle) * branchLength
    positions.push([branchX, branchY, branchZ])
  }
  
  return positions
}

// Build an O(1) lookup map from token ID to position.
// Called once per vocabulary load via useMemo, not per-lookup.
function buildVocabPositionMap(
  vocabularyTokens: VocabularyToken[] | undefined
): Map<number, [number, number, number]> {
  const map = new Map<number, [number, number, number]>()
  if (!vocabularyTokens) return map
  for (const t of vocabularyTokens) {
    map.set(t.id, t.position)
  }
  return map
}

// Top-k tooltip component with probability bars
function TopKTooltip({ step, onClose }: { step: TrajectoryStep; onClose: () => void }) {
  const maxLogit = Math.max(...step.topKTokens.map(t => t.logit))
  const minLogit = Math.min(...step.topKTokens.map(t => t.logit))
  const logitRange = maxLogit - minLogit || 1
  
  return (
    <div
      style={{
        background: 'rgba(30, 30, 40, 0.95)',
        border: '1px solid rgba(255, 149, 0, 0.5)',
        borderRadius: '8px',
        padding: '8px 12px',
        minWidth: '180px',
        maxWidth: '250px',
        boxShadow: '0 4px 12px rgba(0,0,0,0.4)',
      }}
      onClick={(e) => e.stopPropagation()}
    >
      <div style={{
        display: 'flex',
        justifyContent: 'space-between',
        alignItems: 'center',
        marginBottom: '8px',
        borderBottom: '1px solid rgba(255,255,255,0.1)',
        paddingBottom: '6px',
      }}>
        <span style={{ color: '#ff9500', fontWeight: 'bold', fontSize: '12px' }}>
          Step {step.step}: "{step.token.text}"
        </span>
        <button
          onClick={onClose}
          style={{
            background: 'none',
            border: 'none',
            color: '#888',
            cursor: 'pointer',
            fontSize: '14px',
            padding: '0 4px',
          }}
        >
          ×
        </button>
      </div>
      <div style={{ fontSize: '10px', color: '#aaa', marginBottom: '6px' }}>
        Top-{step.topKTokens.length} alternatives:
      </div>
      {step.topKTokens.map((token, i) => {
        const barWidth = ((token.logit - minLogit) / logitRange) * 100
        const isSelected = token.id === step.token.id
        return (
          <div
            key={i}
            style={{
              display: 'flex',
              alignItems: 'center',
              marginBottom: '4px',
              opacity: isSelected ? 1 : 0.7,
            }}
          >
            <div style={{
              width: '50px',
              fontSize: '10px',
              color: isSelected ? '#00ff00' : '#fff',
              fontFamily: 'monospace',
              overflow: 'hidden',
              textOverflow: 'ellipsis',
              whiteSpace: 'nowrap',
              marginRight: '6px',
            }}>
              {token.text || '␣'}
            </div>
            <div style={{
              flex: 1,
              height: '12px',
              background: 'rgba(255,255,255,0.1)',
              borderRadius: '2px',
              overflow: 'hidden',
              marginRight: '6px',
            }}>
              <div style={{
                width: `${barWidth}%`,
                height: '100%',
                background: isSelected 
                  ? 'linear-gradient(90deg, #00ff00, #00cc00)'
                  : 'linear-gradient(90deg, #ff9500, #cc7700)',
                borderRadius: '2px',
              }} />
            </div>
            <div style={{
              fontSize: '9px',
              color: '#888',
              width: '35px',
              textAlign: 'right',
            }}>
              {(token.probability * 100).toFixed(1)}%
            </div>
          </div>
        )
      })}
    </div>
  )
}

// Edge tooltip component showing relationship data
function EdgeTooltip({
  stepFrom,
  stepTo,
  onClose,
}: {
  stepFrom: TrajectoryStep
  stepTo: TrajectoryStep
  onClose: () => void
}) {
  const { embeddings, clusters } = useStore()
  
  // Compute similarity score between token embeddings
  const similarity = useMemo(() => {
    if (!stepFrom.embedding || !stepTo.embedding) return null
    return cosineSimilarity(stepFrom.embedding, stepTo.embedding)
  }, [stepFrom.embedding, stepTo.embedding])
  
  // Compute logit difference between selected token and best alternative
  const logitDifference = useMemo(() => {
    if (stepFrom.topKTokens.length < 2) return null
    const sorted = [...stepFrom.topKTokens].sort((a, b) => b.logit - a.logit)
    // Assuming the selected token is the first in topKTokens? Actually topKTokens includes the selected token.
    // Find selected token index
    const selectedIdx = sorted.findIndex(t => t.id === stepFrom.token.id)
    if (selectedIdx === -1) return null
    const selectedLogit = sorted[selectedIdx].logit
    // Best alternative is the next highest logit (could be the same if selected is top)
    const bestAlternative = selectedIdx === 0 ? sorted[1] : sorted[0]
    if (!bestAlternative) return null
    return Math.abs(selectedLogit - bestAlternative.logit)
  }, [stepFrom.topKTokens, stepFrom.token.id])
  
  // Find cluster IDs for tokens (if embeddings exist in store)
  const clusterIds = useMemo(() => {
    if (!embeddings.length || !clusters.length) return { from: null, to: null }
    
    // Find nearest embedding in store for each token embedding
    const findCluster = (tokenEmbedding: number[] | null): number | null => {
      if (!tokenEmbedding) return null
      let minDist = Infinity
      let nearestIdx = -1
      for (let i = 0; i < embeddings.length; i++) {
        const emb = embeddings[i].vector
        if (emb.length !== tokenEmbedding.length) continue
        let dist = 0
        for (let j = 0; j < emb.length; j++) {
          dist += (emb[j] - tokenEmbedding[j]) ** 2
        }
        if (dist < minDist) {
          minDist = dist
          nearestIdx = i
        }
      }
      if (nearestIdx >= 0 && nearestIdx < clusters.length) {
        return clusters[nearestIdx]
      }
      return null
    }
    
    return {
      from: findCluster(stepFrom.embedding),
      to: findCluster(stepTo.embedding),
    }
  }, [embeddings, clusters, stepFrom.embedding, stepTo.embedding])
  
  return (
    <div
      style={{
        background: 'rgba(30, 30, 40, 0.95)',
        border: '1px solid rgba(0, 200, 255, 0.5)',
        borderRadius: '8px',
        padding: '8px 12px',
        minWidth: '180px',
        maxWidth: '250px',
        boxShadow: '0 4px 12px rgba(0,0,0,0.4)',
      }}
      onClick={(e) => e.stopPropagation()}
    >
      <div style={{
        display: 'flex',
        justifyContent: 'space-between',
        alignItems: 'center',
        marginBottom: '8px',
        borderBottom: '1px solid rgba(255,255,255,0.1)',
        paddingBottom: '6px',
      }}>
        <span style={{ color: '#00c8ff', fontWeight: 'bold', fontSize: '12px' }}>
          Edge: {stepFrom.token.text || '␣'} → {stepTo.token.text || '␣'}
        </span>
        <button
          onClick={onClose}
          style={{
            background: 'none',
            border: 'none',
            color: '#888',
            cursor: 'pointer',
            fontSize: '14px',
            padding: '0 4px',
          }}
        >
          ×
        </button>
      </div>
      
      <div style={{ fontSize: '10px', color: '#aaa', marginBottom: '6px' }}>
        Relationship metadata:
      </div>
      
      {/* Similarity score */}
      <div style={{ marginBottom: '4px' }}>
        <span style={{ color: '#888' }}>Similarity: </span>
        <span style={{ color: similarity !== null ? '#00ff00' : '#666' }}>
          {similarity !== null ? (similarity * 100).toFixed(1) + '%' : 'N/A'}
        </span>
      </div>
      
      {/* Logit difference */}
      <div style={{ marginBottom: '4px' }}>
        <span style={{ color: '#888' }}>Logit gap: </span>
        <span style={{ color: logitDifference !== null ? '#ff9500' : '#666' }}>
          {logitDifference !== null ? logitDifference.toFixed(3) : 'N/A'}
        </span>
      </div>
      
      {/* Cluster IDs */}
      <div style={{ marginBottom: '4px' }}>
        <span style={{ color: '#888' }}>Cluster (from): </span>
        <span style={{ color: clusterIds.from !== null ? '#ff00ff' : '#666' }}>
          {clusterIds.from !== null ? clusterIds.from : 'N/A'}
        </span>
      </div>
      <div style={{ marginBottom: '4px' }}>
        <span style={{ color: '#888' }}>Cluster (to): </span>
        <span style={{ color: clusterIds.to !== null ? '#ff00ff' : '#666' }}>
          {clusterIds.to !== null ? clusterIds.to : 'N/A'}
        </span>
      </div>
    </div>
  )
}

// Interactive edge component for showing metadata tooltip
function EdgeInteraction({
  stepFrom,
  stepTo,
  positionFrom,
  positionTo,
}: {
  stepFrom: TrajectoryStep
  stepTo: TrajectoryStep
  positionFrom: [number, number, number]
  positionTo: [number, number, number]
}) {
  const [showTooltip, setShowTooltip] = useState(false)
  const [isHovered, setIsHovered] = useState(false)
  
  // Compute midpoint
  const midpoint: [number, number, number] = [
    (positionFrom[0] + positionTo[0]) / 2,
    (positionFrom[1] + positionTo[1]) / 2,
    (positionFrom[2] + positionTo[2]) / 2,
  ]
  
  // Sphere size (small)
  const sphereSize = 0.03
  
  return (
    <group position={midpoint}>
      {/* Invisible sphere for interaction */}
      <mesh
        onPointerOver={() => setIsHovered(true)}
        onPointerOut={() => setIsHovered(false)}
        onClick={() => setShowTooltip(!showTooltip)}
      >
        <sphereGeometry args={[sphereSize, 8, 8]} />
        <meshBasicMaterial
          transparent
          opacity={isHovered ? 0.3 : 0.0} // invisible unless hovered
          depthWrite={false}
        />
      </mesh>
      
      {/* Visual indicator when hovered */}
      {isHovered && (
        <mesh>
          <sphereGeometry args={[sphereSize * 1.5, 8, 8]} />
          <meshBasicMaterial
            color="#00c8ff"
            transparent
            opacity={0.5}
            depthWrite={false}
          />
        </mesh>
      )}
      
      {/* Tooltip on click */}
      {showTooltip && (
        <Html center position={[0, sphereSize + 0.1, 0]}>
          <EdgeTooltip
            stepFrom={stepFrom}
            stepTo={stepTo}
            onClose={() => setShowTooltip(false)}
          />
        </Html>
      )}
    </group>
  )
}

// Individual node component with hover/click handling
function TrajectoryNode({
  step,
  position,
  isCurrentStep,
  isGenerating,
  showLabels,
  onSelectStep,
  baseNodeSize = 0.03,
  textOpacity = 1.0,
}: {
  step: TrajectoryStep
  position: [number, number, number]
  isCurrentStep: boolean
  isGenerating: boolean
  showLabels: boolean
  onSelectStep?: (stepIndex: number) => void
  baseNodeSize?: number
  textOpacity?: number
}) {
  const [showTopK, setShowTopK] = useState(false)
  const [isHovered, setIsHovered] = useState(false)

  // Compute color and size based on probability
  const nodeColor = useMemo(() => {
    if (isCurrentStep) return new THREE.Color('#00ff00')
    if (isHovered) return new THREE.Color('#ffcc00')
    return probabilityToColor(step.token.probability)
  }, [step.token.probability, isCurrentStep, isHovered])

  const nodeSize = useMemo(() => {
    const maxSize = baseNodeSize * 2.5
    const p = Math.max(0, Math.min(1, step.token.probability))
    const size = baseNodeSize + p * (maxSize - baseNodeSize)
    return isHovered ? size * 1.4 : size
  }, [step.token.probability, isHovered, baseNodeSize])
  
  // Format probability for label
  const probPercent = (step.token.probability * 100).toFixed(1)
  
  return (
    <group position={position}>
      {/* Node sphere - size and color based on probability */}
       <mesh
         onPointerOver={() => setIsHovered(true)}
         onPointerOut={() => setIsHovered(false)}
         onClick={() => {
           setShowTopK(!showTopK)
           if (onSelectStep) onSelectStep(step.step)
         }}
       >
        <sphereGeometry args={[nodeSize, 12, 12]} />
        <meshBasicMaterial
          color={nodeColor}
          transparent
          opacity={isCurrentStep ? 1 : isHovered ? 0.95 : 0.75}
        />
      </mesh>
      
      {/* Token label with probability - always visible after generation */}
      {(showLabels || (isGenerating && isCurrentStep)) && (
        <Html
          center
          style={{ pointerEvents: 'none' }}
          position={[0, nodeSize + 0.08, 0]}
        >
          <div style={{
            background: isCurrentStep
              ? 'rgba(0, 255, 0, 0.9)'
              : `rgba(${Math.round(nodeColor.r * 255)}, ${Math.round(nodeColor.g * 255)}, ${Math.round(nodeColor.b * 255)}, 0.85)`,
            padding: '2px 6px',
            borderRadius: '3px',
            color: isCurrentStep || step.token.probability > 0.5 ? '#000' : '#fff',
            fontSize: '10px',
            fontFamily: 'monospace',
            whiteSpace: 'nowrap',
            userSelect: 'none',
            textShadow: step.token.probability > 0.5 ? 'none' : '0 0 2px rgba(0,0,0,0.5)',
            opacity: textOpacity,
          }}>
            {step.token.text || '␣'} <span style={{ opacity: 0.7 }}>({probPercent}%)</span>
          </div>
        </Html>
      )}
      
      {/* Top-k tooltip on click */}
      {showTopK && step.topKTokens.length > 0 && (
        <Html center position={[0, nodeSize + 0.25, 0]}>
          <TopKTooltip step={step} onClose={() => setShowTopK(false)} />
        </Html>
      )}
    </group>
  )
}

// Probability color legend component
function ProbabilityLegend() {
  return (
    <Html
      position={[0, 0, 0]}
      center={false}
      style={{
        position: 'fixed',
        bottom: '20px',
        left: '20px',
        pointerEvents: 'none',
      }}
    >
      <div style={{
        background: 'rgba(30, 30, 40, 0.9)',
        border: '1px solid rgba(255, 255, 255, 0.2)',
        borderRadius: '6px',
        padding: '8px 12px',
        fontSize: '10px',
        color: '#ccc',
      }}>
        <div style={{ marginBottom: '4px', fontWeight: 'bold' }}>Token Probability</div>
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <span>Low</span>
          <div style={{
            width: '80px',
            height: '12px',
            background: 'linear-gradient(90deg, #ff0000, #ffff00, #00ff00)',
            borderRadius: '2px',
          }} />
          <span>High</span>
        </div>
        <div style={{ 
          marginTop: '4px', 
          fontSize: '9px', 
          color: '#888',
          display: 'flex',
          justifyContent: 'space-between',
        }}>
          <span>Small node</span>
          <span>Large node</span>
        </div>
      </div>
    </Html>
  )
}

// Branch visualization component for dynamic branches based on probability mass
// Uses REAL vocabulary UMAP positions when available for scientifically accurate visualization
function BranchVisualization({
  step,
  mainPosition,
  topP = 0.9,
  onMetadataUpdate,
}: {
  step: TrajectoryStep
  mainPosition: [number, number, number]
  topP?: number
  onMetadataUpdate?: (stepIndex: number, metadata: { probMassCount: number; entropy: number }) => void
}) {
  // Access vocabulary positions from store
  const { vocabularyPositions } = useStore()
  const vocabularyTokens = vocabularyPositions?.tokens

  // Build O(1) position map once per vocabulary load — avoids O(N) find() per branch token
  const vocabPositionMap = useMemo(
    () => buildVocabPositionMap(vocabularyTokens),
    [vocabularyTokens]
  )

  // Filter tokens by probability mass
  const { filtered: filteredTokens, count: branchCount } = useMemo(() => {
    return filterTokensByProbabilityMass(step.topKTokens, topP)
  }, [step.topKTokens, topP])

  // Calculate entropy and normalized entropy for confidence breathing
  const { entropy, normalizedEntropy } = useMemo(() => {
    if (filteredTokens.length === 0) {
      return { entropy: 0, normalizedEntropy: 0 }
    }
    const probs = filteredTokens.map(t => t.probability)
    const ent = calculateEntropy(probs)
    const normEnt = normalizeEntropy(ent, filteredTokens.length)
    return { entropy: ent, normalizedEntropy: normEnt }
  }, [filteredTokens])

  // Report metadata via callback — useEffect, not useMemo, for side effects
  useEffect(() => {
    if (onMetadataUpdate) {
      onMetadataUpdate(step.step, { probMassCount: branchCount, entropy })
    }
  }, [step.step, branchCount, entropy, onMetadataUpdate])

  // Calculate branch positions - USE REAL VOCABULARY POSITIONS when available
  const branchPositionsWithTokens = useMemo(() => {
    const result: Array<{
      token: TokenInfo
      position: [number, number, number]
      isRealPosition: boolean  // Flag to indicate if this is a real UMAP position
    }> = []

    // Branch length parameters (for fallback positioning)
    const baseBranchLength = 0.3
    const maxBranchLength = 0.6
    const targetBranchLength = baseBranchLength + normalizedEntropy * (maxBranchLength - baseBranchLength)

    // For each filtered token, try to get its real UMAP position
    for (let i = 0; i < filteredTokens.length; i++) {
      const token = filteredTokens[i]
      const realPosition = vocabPositionMap.get(token.id) ?? null

      if (realPosition) {
        // Use real UMAP position from vocabulary cache
        result.push({
          token,
          position: realPosition,
          isRealPosition: true,
        })
      } else {
        // Fallback to geometric position around main node
        const fallbackPositions = calculateFallbackBranchPositions(
          mainPosition,
          filteredTokens.length,
          targetBranchLength
        )
        result.push({
          token,
          position: fallbackPositions[i] || mainPosition,
          isRealPosition: false,
        })
      }
    }

    return result
  }, [filteredTokens, vocabPositionMap, mainPosition, normalizedEntropy])
  
  // Glow intensity based on confidence (inverse of normalized entropy)
  const glowIntensity = 1 - normalizedEntropy
  
  // Breathing animation parameters
  const breathingAmplitude = normalizedEntropy * 0.1
  const breathingSpeed = 2
  
  const groupRef = useRef<THREE.Group>(null)
  const timeRef = useRef(0)
  
  // Update time and apply breathing animation to fallback positions
  useFrame((_state, delta) => {
    if (groupRef.current) {
      timeRef.current += delta
      // Apply breathing animation only to fallback positions (geometric estimates)
      // Real UMAP positions represent fixed semantic locations and should not animate
      const offset = Math.sin(timeRef.current * breathingSpeed) * breathingAmplitude
      groupRef.current.children.forEach((child, index) => {
        const branchData = branchPositionsWithTokens[index]
        if (branchData && !branchData.isRealPosition) {
          // Set absolute Y offset (sine wave around 0) — never use += here, it accumulates
          child.position.y = offset
        }
      })
    }
  })
  
  if (branchCount === 0) return null
  
  return (
    <group ref={groupRef}>
      {/* Render branches */}
      {branchPositionsWithTokens.map((item, index) => {
        const { token, position, isRealPosition } = item
        
        // Create line from main position to branch position
        const linePoints = [
          new THREE.Vector3(...mainPosition),
          new THREE.Vector3(...position),
        ]
        
        // Color based on token probability
        const branchColor = probabilityToColor(token.probability)
        
        // Different styling for real vs fallback positions
        const nodeOpacity = isRealPosition 
          ? 0.6 + glowIntensity * 0.3  // More visible for real positions
          : 0.3 + glowIntensity * 0.3  // Less visible for fallback
        
        const lineStyle = isRealPosition ? false : true  // Dashed for fallback, solid for real
        
        return (
          <group key={index}>
            {/* Branch line - connects chosen token to alternative's position */}
            <Line
              points={linePoints}
              color={branchColor}
              lineWidth={isRealPosition ? 1.5 : 1}
              dashed={lineStyle}
              opacity={isRealPosition ? 0.7 : 0.4}
            />
            
            {/* Branch node at alternative token's position */}
            <mesh position={position}>
              <sphereGeometry args={[isRealPosition ? 0.025 : 0.02, 8, 8]} />
              <meshStandardMaterial
                color={branchColor}
                transparent
                opacity={nodeOpacity}
                emissive={branchColor}
                emissiveIntensity={glowIntensity * 0.5}
              />
            </mesh>
            
            {/* Token label (small) */}
            <Html
              center
              position={[position[0], position[1] + 0.04, position[2]]}
              style={{ pointerEvents: 'none' }}
            >
              <div style={{
                background: isRealPosition 
                  ? 'rgba(0, 100, 50, 0.85)' 
                  : 'rgba(30, 30, 40, 0.8)',
                padding: '1px 3px',
                borderRadius: '2px',
                fontSize: '8px',
                color: '#fff',
                fontFamily: 'monospace',
                whiteSpace: 'nowrap',
                opacity: isRealPosition ? 0.9 : 0.7,
                border: isRealPosition ? '1px solid rgba(0, 200, 100, 0.5)' : 'none',
              }}>
                {token.text || '␣'} ({(token.probability * 100).toFixed(0)}%)
                {!isRealPosition && <span style={{ color: '#ff9500', marginLeft: '2px' }}>*</span>}
              </div>
            </Html>
          </group>
        )
      })}
    </group>
  )
}

export function TrajectoryPath() {
  const { trajectory, visualizationParams, setSelectedStepIndex } = useStore()
  const { steps, isGenerating, currentStep } = trajectory
  
  // Show labels after generation completes (not during to reduce clutter)
  const showLabels = !isGenerating && steps.length > 0
  
  // Generate 3D positions from embeddings using simple projection
  // (In production, these would come from UMAP via backend)
  const positions = useMemo(() => {
    return steps.map((step, idx) => {
      if (step.position3d && 
          Array.isArray(step.position3d) && 
          step.position3d.length === 3 &&
          step.position3d.every(v => typeof v === 'number' && !isNaN(v))) {
        return step.position3d
      }
      // Fallback: simple spiral path for visualization
      const t = idx / Math.max(steps.length - 1, 1)
      const angle = t * Math.PI * 4
      const radius = 1 + t * 2
      return [
        Math.cos(angle) * radius,
        t * 3 - 1.5,
        Math.sin(angle) * radius
      ] as [number, number, number]
    })
  }, [steps])
  
  const linePoints = useMemo(() => positions.map(p => new THREE.Vector3(...p)), [positions])
  
  // Animated current position sphere during generation
  const sphereRef = useRef<THREE.Mesh>(null)
  
  useFrame(() => {
    if (sphereRef.current && positions.length > 0 && currentStep >= 0) {
      const pos = positions[Math.min(currentStep, positions.length - 1)]
      sphereRef.current.position.set(pos[0], pos[1], pos[2])
    }
  })
  
  if (steps.length === 0) return null
  
  return (
    <group>
      {/* Trajectory line */}
      {linePoints.length >= 2 && (
        <Line
          points={linePoints}
          color="#ff9500"
          lineWidth={visualizationParams.linkThickness}
          dashed={false}
        />
      )}
      
      {/* Trajectory nodes with labels and top-k on click */}
      {steps.map((step, idx) => (
        <TrajectoryNode
          key={idx}
          step={step}
          position={positions[idx]}
          isCurrentStep={idx === currentStep}
          isGenerating={isGenerating}
          showLabels={showLabels}
          onSelectStep={setSelectedStepIndex}
          baseNodeSize={visualizationParams.nodeSize}
          textOpacity={visualizationParams.textOpacity}
        />
      ))}
      
      {/* Edge interaction for metadata tooltips */}
      {steps.length >= 2 && steps.slice(0, -1).map((step, idx) => (
        <EdgeInteraction
          key={`edge-${idx}`}
          stepFrom={step}
          stepTo={steps[idx + 1]}
          positionFrom={positions[idx]}
          positionTo={positions[idx + 1]}
        />
      ))}
      
      {/* Dynamic branches based on probability mass - using REAL vocabulary positions */}
      {steps.map((step, idx) => (
        <BranchVisualization
          key={`branch-${idx}`}
          step={step}
          mainPosition={positions[idx]}
          topP={0.9} // TODO: Make configurable via visualizationParams
        />
      ))}
      
      {/* Animated highlight sphere during generation */}
      {isGenerating && currentStep >= 0 && (
        <mesh ref={sphereRef}>
          <sphereGeometry args={[0.1, 16, 16]} />
          <meshStandardMaterial 
            color="#00ff00" 
            emissive="#00ff00" 
            emissiveIntensity={0.5}
            transparent
            opacity={0.6}
          />
        </mesh>
      )}
      
      {/* Probability color legend - show after generation */}
      {showLabels && <ProbabilityLegend />}
    </group>
  )
}
