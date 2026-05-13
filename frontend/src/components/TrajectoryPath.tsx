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

// Spread trajectory nodes that are too close together to prevent interaction bleed.
// Nodes within `threshold` world units get arranged in concentric rings.
function separateClosePositions(
  rawPositions: [number, number, number][],
  threshold: number,
): [number, number, number][] {
  if (threshold <= 0) return rawPositions
  const result = rawPositions.map(([x, y, z]) => [x, y, z] as [number, number, number])
  const slotsPerRing = 8
  const thresholdSq = threshold * threshold

  for (let i = 1; i < result.length; i++) {
    let conflicts = 0
    for (let j = 0; j < i; j++) {
      const dx = result[j][0] - result[i][0]
      const dy = result[j][1] - result[i][1]
      const dz = result[j][2] - result[i][2]
      if (dx * dx + dy * dy + dz * dz < thresholdSq) conflicts++
    }
    if (conflicts > 0) {
      const ring = Math.floor(conflicts / slotsPerRing) + 1
      const slot = conflicts % slotsPerRing
      const angle = (slot / slotsPerRing) * Math.PI * 2
      const radius = ring * threshold * 1.2
      result[i][0] += Math.cos(angle) * radius
      result[i][2] += Math.sin(angle) * radius
    }
  }
  return result
}

// Individual node component with hover/click handling
function TrajectoryNode({
  step,
  position,
  isCurrentStep,
  isGenerating,
  onSelectStep,
  baseNodeSize = 0.03,
  textOpacity = 1.0,
}: {
  step: TrajectoryStep
  position: [number, number, number]
  isCurrentStep: boolean
  isGenerating: boolean
  onSelectStep?: (stepIndex: number) => void
  baseNodeSize?: number
  textOpacity?: number
}) {
  const [isLocalHovered, setIsLocalHovered] = useState(false)

  // Per-node selectors — each node only re-renders when its own state changes
  const isExternallyHovered = useStore((s) => s.hoveredStepIndex === step.step)
  const isMultiSelected = useStore((s) => s.selectedStepIndices.includes(step.step))
  const setHoveredStepIndex = useStore((s) => s.setHoveredStepIndex)
  const toggleSelectedStepIndex = useStore((s) => s.toggleSelectedStepIndex)
  const setSelectedStepIndices = useStore((s) => s.setSelectedStepIndices)

  const isHovered = isLocalHovered || isExternallyHovered

  // Color stays semantic — size increase indicates hover/select, not color change
  const nodeColor = useMemo(() => {
    if (isCurrentStep) return new THREE.Color('#00ff00')
    return probabilityToColor(step.token.probability)
  }, [step.token.probability, isCurrentStep])

  const nodeSize = useMemo(() => {
    const maxSize = baseNodeSize * 2.5
    const p = Math.max(0, Math.min(1, step.token.probability))
    const size = baseNodeSize + p * (maxSize - baseNodeSize)
    return isHovered || isMultiSelected ? size * 1.4 : size
  }, [step.token.probability, isHovered, isMultiSelected, baseNodeSize])

  // Format probability for label
  const probPercent = (step.token.probability * 100).toFixed(1)

  return (
    <group position={position}>
      {/* Node sphere — size and color based on probability */}
      <mesh
        onPointerOver={(e) => { e.stopPropagation(); setIsLocalHovered(true); setHoveredStepIndex(step.step) }}
        onPointerOut={() => { setIsLocalHovered(false); setHoveredStepIndex(null) }}
        onClick={(e) => {
          e.stopPropagation()
          if (e.nativeEvent.ctrlKey || e.nativeEvent.metaKey) {
            toggleSelectedStepIndex(step.step)
          } else {
            setSelectedStepIndices([step.step])
            if (onSelectStep) onSelectStep(step.step)
          }
        }}
      >
        <sphereGeometry args={[nodeSize, 12, 12]} />
        <meshBasicMaterial
          color={nodeColor}
          transparent
          opacity={isCurrentStep ? 1 : isHovered || isMultiSelected ? 0.95 : 0.75}
        />
      </mesh>

      {/* Ring indicates selected state — hidden while hovering */}
      {isMultiSelected && !isHovered && (
        <mesh>
          <torusGeometry args={[nodeSize * 1.6, nodeSize * 0.2, 8, 24]} />
          <meshBasicMaterial color="#ffffff" transparent opacity={0.6} />
        </mesh>
      )}

      {/* Token label — visible on hover, multi-select, or active generation step */}
      {(isHovered || isMultiSelected || (isGenerating && isCurrentStep)) && (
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
            color: '#000',
            fontSize: '10px',
            fontFamily: 'monospace',
            whiteSpace: 'nowrap',
            userSelect: 'none',
            opacity: textOpacity,
          }}>
            {step.token.text || '␣'} <span style={{ opacity: 0.7 }}>({probPercent}%)</span>
          </div>
        </Html>
      )}

      {/* Top-k detail shown in right sidebar on selection — not inline */}
    </group>
  )
}

// Branch visualization component for dynamic branches based on probability mass
// Uses REAL vocabulary UMAP positions when available for scientifically accurate visualization
function BranchVisualization({
  step,
  stepIndex,
  mainPosition,
  topP = 0.9,
  onMetadataUpdate,
}: {
  step: TrajectoryStep
  stepIndex: number
  mainPosition: [number, number, number]
  topP?: number
  onMetadataUpdate?: (stepIndex: number, metadata: { probMassCount: number; entropy: number }) => void
}) {
  // Access vocabulary positions and interaction state from store
  const { vocabularyPositions } = useStore()
  const hoveredAltToken = useStore((s) => s.hoveredAltToken)
  const selectedAltTokenPairs = useStore((s) => s.selectedAltTokenPairs)
  const setHoveredAltToken = useStore((s) => s.setHoveredAltToken)
  const setSelectedAltTokenPairs = useStore((s) => s.setSelectedAltTokenPairs)
  const toggleSelectedAltTokenPair = useStore((s) => s.toggleSelectedAltTokenPair)
  const textOpacity = useStore((s) => s.visualizationParams.textOpacity)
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
        
        const isAltHovered = hoveredAltToken?.stepIndex === stepIndex && hoveredAltToken?.tokenId === token.id
        const isAltSelected = selectedAltTokenPairs.some(p => p.stepIndex === stepIndex && p.tokenId === token.id)
        const isActive = isAltHovered || isAltSelected
        const nodeRadius = isRealPosition
          ? (isActive ? 0.04 : 0.025)
          : (isActive ? 0.035 : 0.02)

        return (
          <group key={index}>
            {/* Branch line */}
            <Line
              points={linePoints}
              color={branchColor}
              lineWidth={isRealPosition ? (isActive ? 2.5 : 1.5) : (isActive ? 2 : 1)}
              dashed={lineStyle}
              opacity={isActive ? 1 : (isRealPosition ? 0.7 : 0.4)}
            />

            {/* Branch node */}
            <mesh
              position={position}
              onPointerOver={(e) => { e.stopPropagation(); setHoveredAltToken({ stepIndex, tokenId: token.id }) }}
              onPointerOut={() => setHoveredAltToken(null)}
              onClick={(e) => {
                e.stopPropagation()
                if (e.nativeEvent.ctrlKey || e.nativeEvent.metaKey) {
                  toggleSelectedAltTokenPair({ stepIndex, tokenId: token.id })
                } else {
                  setSelectedAltTokenPairs([{ stepIndex, tokenId: token.id }])
                }
              }}
            >
              <sphereGeometry args={[nodeRadius, 8, 8]} />
              <meshStandardMaterial
                color={branchColor}
                transparent
                opacity={isActive ? 1 : nodeOpacity}
                emissive={branchColor}
                emissiveIntensity={isAltHovered ? 0.8 : isAltSelected ? 0.5 : glowIntensity * 0.5}
              />
            </mesh>

            {/* Ring indicates selected (not just hovered) — hidden while hovering */}
            {isAltSelected && !isAltHovered && (
              <mesh position={position}>
                <torusGeometry args={[nodeRadius * 1.7, nodeRadius * 0.25, 8, 24]} />
                <meshBasicMaterial color="#ffffff" transparent opacity={0.6} />
              </mesh>
            )}

            {/* Label on hover or selection — matches main token label style */}
            {isActive && (
              <Html
                center
                style={{ pointerEvents: 'none' }}
                position={[position[0], position[1] + nodeRadius + 0.06, position[2]]}
              >
                <div style={{
                  background: `rgba(${Math.round(branchColor.r * 255)}, ${Math.round(branchColor.g * 255)}, ${Math.round(branchColor.b * 255)}, 0.85)`,
                  padding: '2px 6px',
                  borderRadius: '3px',
                  color: '#000',
                  fontSize: '10px',
                  fontFamily: 'monospace',
                  whiteSpace: 'nowrap',
                  userSelect: 'none',
                  opacity: textOpacity,
                }}>
                  {token.text || '␣'} <span style={{ opacity: 0.7 }}>({(token.probability * 100).toFixed(1)}%)</span>
                </div>
              </Html>
            )}
          </group>
        )
      })}
    </group>
  )
}

export function TrajectoryPath() {
  const { trajectory, visualizationParams, setSelectedStepIndex } = useStore()
  const { steps, isGenerating, currentStep } = trajectory
  const selectedStepIndices = useStore((s) => s.selectedStepIndices)
  const hoveredStepIndex = useStore((s) => s.hoveredStepIndex)
  const selectedAltTokenPairs = useStore((s) => s.selectedAltTokenPairs)
  const nodeOverlapSpread = useStore((s) => s.visualizationParams.nodeOverlapSpread)
  const showTopKAlternatives = useStore((s) => s.visualizationParams.showTopKAlternatives)

  const positions = useMemo(() => {
    const raw = steps.map((step, idx) => {
      if (step.position3d &&
          Array.isArray(step.position3d) &&
          step.position3d.length === 3 &&
          step.position3d.every(v => typeof v === 'number' && !isNaN(v))) {
        return step.position3d as [number, number, number]
      }
      const t = idx / Math.max(steps.length - 1, 1)
      const angle = t * Math.PI * 4
      const radius = 1 + t * 2
      return [Math.cos(angle) * radius, t * 3 - 1.5, Math.sin(angle) * radius] as [number, number, number]
    })
    return separateClosePositions(raw, nodeOverlapSpread)
  }, [steps, nodeOverlapSpread])
  
  const linePoints = useMemo(() => positions.map(p => new THREE.Vector3(...p)), [positions])

  // Compute which edge indices should be highlighted
  const highlightedEdgeIndices = useMemo(() => {
    const set = new Set<number>()

    // Build the full set of "represented" step indices:
    // a step is represented if its main node is multi-selected OR any of its alt tokens is selected
    const represented = new Set<number>(selectedStepIndices)
    selectedAltTokenPairs.forEach(({ stepIndex }) => represented.add(stepIndex))

    // Edges adjacent to every represented step (persists selection like hover does)
    for (const idx of represented) {
      if (idx > 0) set.add(idx - 1)
      if (idx < steps.length - 1) set.add(idx)
    }

    // Edges adjacent to hovered node
    if (hoveredStepIndex !== null) {
      if (hoveredStepIndex > 0) set.add(hoveredStepIndex - 1)
      if (hoveredStepIndex < steps.length - 1) set.add(hoveredStepIndex)
    }
    return set
  }, [selectedStepIndices, selectedAltTokenPairs, hoveredStepIndex, steps])
  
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

      {/* Highlighted edge overlays */}
      {linePoints.length >= 2 && Array.from(highlightedEdgeIndices).map((edgeIdx) => {
        if (edgeIdx < 0 || edgeIdx >= linePoints.length - 1) return null
        return (
          <Line
            key={`hl-edge-${edgeIdx}`}
            points={[linePoints[edgeIdx], linePoints[edgeIdx + 1]]}
            color="#ff9500"
            lineWidth={visualizationParams.linkThickness * 2.5}
            dashed={false}
            transparent
            opacity={0.85}
          />
        )
      })}
      
      {/* Trajectory nodes with labels and top-k on click */}
      {steps.map((step, idx) => (
        <TrajectoryNode
          key={idx}
          step={step}
          position={positions[idx]}
          isCurrentStep={idx === currentStep}
          isGenerating={isGenerating}
          onSelectStep={setSelectedStepIndex}
          baseNodeSize={visualizationParams.nodeSize}
          textOpacity={visualizationParams.textOpacity}
        />
      ))}
      
      {/* Dynamic branches based on probability mass - using REAL vocabulary positions */}
      {showTopKAlternatives && steps.map((step, idx) => (
        <BranchVisualization
          key={`branch-${idx}`}
          step={step}
          stepIndex={idx}
          mainPosition={positions[idx]}
          topP={0.9}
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
      
    </group>
  )
}
