import { useMemo, useRef, useState, useEffect } from 'react'
import { useFrame } from '@react-three/fiber'
import { Line, Html } from '@react-three/drei'
import * as THREE from 'three'
import { useStore } from '../hooks/useStore'
import type { TrajectoryStep, TokenInfo } from '../types'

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

// Probability to node size (higher prob = larger)
function probabilityToSize(probability: number, isHovered: boolean): number {
  const baseSize = 0.03
  const maxSize = 0.08
  const p = Math.max(0, Math.min(1, probability))
  const size = baseSize + p * (maxSize - baseSize)
  return isHovered ? size * 1.4 : size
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

// Calculate branch positions around a main position
function calculateBranchPositions(
  mainPosition: [number, number, number],
  branchCount: number,
  branchLength: number = 0.3
): [number, number, number][] {
  if (branchCount === 0) return []
  
  const positions: [number, number, number][] = []
  const [x, y, z] = mainPosition
  
  // Distribute branches in a circle around the main position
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
}: {
  step: TrajectoryStep
  position: [number, number, number]
  isCurrentStep: boolean
  isGenerating: boolean
  showLabels: boolean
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
    return probabilityToSize(step.token.probability, isHovered)
  }, [step.token.probability, isHovered])
  
  // Format probability for label
  const probPercent = (step.token.probability * 100).toFixed(1)
  
  return (
    <group position={position}>
      {/* Node sphere - size and color based on probability */}
      <mesh
        onPointerOver={() => setIsHovered(true)}
        onPointerOut={() => setIsHovered(false)}
        onClick={() => setShowTopK(!showTopK)}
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
function BranchVisualization({
  step,
  mainPosition,
  topP = 0.9,
}: {
  step: TrajectoryStep
  mainPosition: [number, number, number]
  topP?: number
}) {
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
  
  // Update step with probMassCount and entropy (for tracking) - use useEffect for side effects
  useEffect(() => {
    step.probMassCount = branchCount
    step.entropy = entropy
  }, [step, branchCount, entropy])
  
  // Branch length parameters
  const baseBranchLength = 0.3
  const maxBranchLength = 0.6
  const targetBranchLength = baseBranchLength + normalizedEntropy * (maxBranchLength - baseBranchLength)
  
  // Breathing animation: amplitude based on normalized entropy
  const breathingAmplitude = normalizedEntropy * 0.1 // uncertain steps breathe more
  const breathingSpeed = 2 // cycles per second
  
  const groupRef = useRef<THREE.Group>(null)
  const timeRef = useRef(0)
  
  // Update time and compute breathing factor
  useFrame((_state, delta) => {
    timeRef.current += delta
    if (groupRef.current) {
      // Breathing factor: sine wave oscillation
      const breathingFactor = Math.sin(timeRef.current * breathingSpeed * Math.PI * 2) * breathingAmplitude
      const currentBranchLength = targetBranchLength + breathingFactor
      
      // Scale the group relative to its origin (which is at mainPosition)
      const scale = currentBranchLength / targetBranchLength
      groupRef.current.scale.setScalar(scale)
    }
  })
  
  // Calculate branch positions relative to mainPosition (offsets)
  const branchOffsets = useMemo(() => {
    const absolutePositions = calculateBranchPositions(mainPosition, branchCount, targetBranchLength)
    return absolutePositions.map(pos => [
      pos[0] - mainPosition[0],
      pos[1] - mainPosition[1],
      pos[2] - mainPosition[2],
    ] as [number, number, number])
  }, [mainPosition, branchCount, targetBranchLength])
  
  // Glow intensity based on confidence (inverse of normalized entropy)
  const glowIntensity = 1 - normalizedEntropy
  
  if (branchCount === 0) return null
  
  return (
    <group ref={groupRef} position={mainPosition}>
      {/* Render branches */}
      {filteredTokens.map((token, index) => {
        const offset = branchOffsets[index]
        if (!offset) return null
        
        // Create line from origin to offset
        const linePoints = [
          new THREE.Vector3(0, 0, 0),
          new THREE.Vector3(...offset),
        ]
        
        // Color based on token probability
        const branchColor = probabilityToColor(token.probability)
        
        // Adjust opacity based on glow intensity (confidence)
        const nodeOpacity = 0.4 + glowIntensity * 0.4 // range 0.4-0.8
        
        return (
          <group key={index}>
            {/* Branch line */}
            <Line
              points={linePoints}
              color={branchColor}
              lineWidth={1}
              dashed={true}
            />
            
            {/* Branch node with glow effect */}
            <mesh position={offset}>
              <sphereGeometry args={[0.02, 8, 8]} />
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
              position={[0, 0.03, 0]}
              style={{ pointerEvents: 'none' }}
            >
              <div style={{
                background: 'rgba(30, 30, 40, 0.8)',
                padding: '1px 3px',
                borderRadius: '2px',
                fontSize: '8px',
                color: '#fff',
                fontFamily: 'monospace',
                whiteSpace: 'nowrap',
                opacity: 0.7,
              }}>
                {token.text || '␣'} ({(token.probability * 100).toFixed(0)}%)
              </div>
            </Html>
          </group>
        )
      })}
    </group>
  )
}

export function TrajectoryPath() {
  const { trajectory } = useStore()
  const { steps, isGenerating, currentStep } = trajectory
  
  // Show labels after generation completes (not during to reduce clutter)
  const showLabels = !isGenerating && steps.length > 0
  
  // Generate 3D positions from embeddings using simple projection
  // (In production, these would come from UMAP via backend)
  const positions = useMemo(() => {
    return steps.map((step, idx) => {
      if (step.position3d) {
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
  
  // Animated current position sphere during generation
  const sphereRef = useRef<THREE.Mesh>(null)
  
  useFrame(() => {
    if (sphereRef.current && positions.length > 0 && currentStep >= 0) {
      const pos = positions[Math.min(currentStep, positions.length - 1)]
      sphereRef.current.position.set(pos[0], pos[1], pos[2])
    }
  })
  
  if (steps.length === 0) return null
  
  const linePoints = useMemo(() => positions.map(p => new THREE.Vector3(...p)), [positions])
  
  return (
    <group>
      {/* Trajectory line */}
      {linePoints.length >= 2 && (
        <Line
          points={linePoints}
          color="#ff9500"
          lineWidth={2}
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
      
      {/* Dynamic branches based on probability mass */}
      {steps.map((step, idx) => (
        <BranchVisualization
          key={`branch-${idx}`}
          step={step}
          mainPosition={positions[idx]}
          topP={0.9} // Default top_p value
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
