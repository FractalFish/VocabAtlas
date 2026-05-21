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

// Geometric fallback positions — only used for tokens not found in vocabulary.
function calculateBranchPositions(
  mainPosition: [number, number, number],
  branchCount: number,
  branchLength: number = 0.3
): [number, number, number][] {
  if (branchCount === 0) return []

  const positions: [number, number, number][] = []
  const [x, y, z] = mainPosition

  for (let i = 0; i < branchCount; i++) {
    const angle = (i / branchCount) * Math.PI * 2
    const branchX = x + Math.cos(angle) * branchLength
    const branchY = y + ((i % 3) - 1) * branchLength * 0.2
    const branchZ = z + Math.sin(angle) * branchLength
    positions.push([branchX, branchY, branchZ])
  }

  return positions
}

// Build an O(1) lookup from token ID to vocabulary UMAP position.
// Positions are scaled by vocabSpread so trajectory nodes align with the visual cloud.
function buildVocabPositionMap(
  vocabularyTokens: VocabularyToken[] | undefined,
  spread = 1.0
): Map<number, [number, number, number]> {
  const map = new Map<number, [number, number, number]>()
  if (!vocabularyTokens || vocabularyTokens.length === 0) return map
  const centroid = vocabularyTokens.reduce(
    (acc, t) => ({ x: acc.x + t.position[0], y: acc.y + t.position[1], z: acc.z + t.position[2] }),
    { x: 0, y: 0, z: 0 }
  )
  centroid.x /= vocabularyTokens.length
  centroid.y /= vocabularyTokens.length
  centroid.z /= vocabularyTokens.length
  for (const t of vocabularyTokens) {
    map.set(t.id, [
      centroid.x + (t.position[0] - centroid.x) * spread,
      centroid.y + (t.position[1] - centroid.y) * spread,
      centroid.z + (t.position[2] - centroid.z) * spread,
    ])
  }
  return map
}

// Spread trajectory nodes that are too close together to prevent interaction bleed.
// Nodes within `threshold` world units get arranged in concentric rings.
// Indices in `locked` are never moved — used for vocab-grounded steps that must
// align exactly with the vocabulary cloud.
function separateClosePositions(
  rawPositions: [number, number, number][],
  threshold: number,
  locked?: Set<number>,
): [number, number, number][] {
  if (threshold <= 0) return rawPositions
  const result = rawPositions.map(([x, y, z]) => [x, y, z] as [number, number, number])
  const slotsPerRing = 8
  const thresholdSq = threshold * threshold

  for (let i = 1; i < result.length; i++) {
    if (locked?.has(i)) continue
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
  visitCount = 1,
  originalIndices,
}: {
  step: TrajectoryStep
  position: [number, number, number]
  isCurrentStep: boolean
  isGenerating: boolean
  onSelectStep?: (stepIndex: number) => void
  baseNodeSize?: number
  textOpacity?: number
  visitCount?: number
  originalIndices: number[]
}) {
  const [isLocalHovered, setIsLocalHovered] = useState(false)

  // For deduplicated nodes, hover/select applies if ANY of the original indices match
  const isExternallyHovered = useStore((s) =>
    originalIndices.length === 1
      ? s.hoveredStepIndex === originalIndices[0]
      : originalIndices.includes(s.hoveredStepIndex ?? -1)
  )
  const isMultiSelected = useStore((s) =>
    originalIndices.some(idx => s.selectedStepIndices.includes(idx))
  )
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

  // Use the last index as the canonical step for callbacks (sidebar scroll, etc.)
  const canonicalStepIndex = originalIndices[originalIndices.length - 1]

  return (
    <group position={position}>
      {/* Node sphere — size and color based on probability */}
      <mesh
        onPointerOver={(e) => { e.stopPropagation(); setIsLocalHovered(true); setHoveredStepIndex(canonicalStepIndex) }}
        onPointerOut={() => { setIsLocalHovered(false); setHoveredStepIndex(null) }}
        onClick={(e) => {
          e.stopPropagation()
          if (e.nativeEvent.ctrlKey || e.nativeEvent.metaKey) {
            // Toggle all original indices for multi-select
            originalIndices.forEach(idx => toggleSelectedStepIndex(idx))
          } else {
            setSelectedStepIndices(originalIndices)
            if (onSelectStep) onSelectStep(canonicalStepIndex)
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
            {visitCount > 1 && <span style={{ fontWeight: 'bold', marginLeft: '4px', color: '#d63031' }}>×{visitCount}</span>}
          </div>
        </Html>
      )}

      {/* Top-k detail shown in right sidebar on selection — not inline */}
    </group>
  )
}

// Branch visualization component for dynamic branches based on probability mass.
// Branch alternatives are placed at their vocabulary UMAP positions when available,
// because step nodes also sit at exact vocabulary positions (same space, same fit).
// Geometric positions are used only as a fallback when the vocabulary is not fitted.
function BranchVisualization({
  step,
  stepIndex,
  mainPosition,
  topP = 0.9,
  onMetadataUpdate,
  vocabPositionMap,
}: {
  step: TrajectoryStep
  stepIndex: number
  mainPosition: [number, number, number]
  topP?: number
  onMetadataUpdate?: (stepIndex: number, metadata: { probMassCount: number; entropy: number }) => void
  vocabPositionMap: Map<number, [number, number, number]>
}) {
  const hoveredAltToken = useStore((s) => s.hoveredAltToken)
  const selectedAltTokenPairs = useStore((s) => s.selectedAltTokenPairs)
  const setHoveredAltToken = useStore((s) => s.setHoveredAltToken)
  const setSelectedAltTokenPairs = useStore((s) => s.setSelectedAltTokenPairs)
  const toggleSelectedAltTokenPair = useStore((s) => s.toggleSelectedAltTokenPair)
  const textOpacity = useStore((s) => s.visualizationParams.textOpacity)

  // Filter tokens by probability mass — exclude the chosen token (shown as step node)
  const { filtered: filteredTokens, count: branchCount } = useMemo(() => {
    const withoutChosen = step.topKTokens.filter(t => t.id !== step.token.id)
    return filterTokensByProbabilityMass(withoutChosen, topP)
  }, [step.topKTokens, step.token.id, topP])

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

  // Place each alternative token at its vocabulary UMAP position (the token's actual location
  // in the projected embedding space).  Fall back to a geometric ring position only when the
  // token is absent from the vocabulary projection (should be rare).
  const branchPositionsWithTokens = useMemo(() => {
    const baseBranchLength = 0.3
    const maxBranchLength = 0.6
    const targetBranchLength = baseBranchLength + normalizedEntropy * (maxBranchLength - baseBranchLength)
    const geometricFallbacks = calculateBranchPositions(mainPosition, filteredTokens.length, targetBranchLength)
    return filteredTokens.map((token, i) => {
      const vocabPos = vocabPositionMap.get(token.id)
      return {
        token,
        position: vocabPos ?? geometricFallbacks[i] ?? mainPosition,
        hasVocabPosition: !!vocabPos,
      }
    })
  }, [filteredTokens, mainPosition, normalizedEntropy, vocabPositionMap])
  
  const glowIntensity = 1 - normalizedEntropy

  if (branchCount === 0) return null
  
  return (
    <group>
      {branchPositionsWithTokens.map((item, index) => {
        const { token, position, hasVocabPosition } = item

        const linePoints = [
          new THREE.Vector3(...mainPosition),
          new THREE.Vector3(...position),
        ]

        const branchColor = probabilityToColor(token.probability)
        const isAltHovered = hoveredAltToken?.stepIndex === stepIndex && hoveredAltToken?.tokenId === token.id
        const isAltSelected = selectedAltTokenPairs.some(p => p.stepIndex === stepIndex && p.tokenId === token.id)
        const isActive = isAltHovered || isAltSelected
        // Tokens at known vocabulary positions get larger, more opaque nodes;
        // geometric fallbacks are smaller and dimmer to signal the approximation.
        const nodeRadius = hasVocabPosition ? (isActive ? 0.04 : 0.025) : (isActive ? 0.035 : 0.02)
        const nodeOpacity = hasVocabPosition
          ? 0.6 + glowIntensity * 0.3
          : 0.3 + glowIntensity * 0.2

        return (
          <group key={token.id}>
            <Line
              points={linePoints}
              color={branchColor}
              lineWidth={hasVocabPosition ? (isActive ? 2.5 : 1.5) : (isActive ? 2 : 1)}
              dashed={!hasVocabPosition}
              opacity={isActive ? 1 : (hasVocabPosition ? 0.7 : 0.4)}
            />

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

            {isAltSelected && !isAltHovered && (
              <mesh position={position}>
                <torusGeometry args={[nodeRadius * 1.7, nodeRadius * 0.25, 8, 24]} />
                <meshBasicMaterial color="#ffffff" transparent opacity={0.6} />
              </mesh>
            )}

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
  const showTopKOnInteractionOnly = useStore((s) => s.visualizationParams.showTopKOnInteractionOnly)
  const vocabularyPositions = useStore((s) => s.vocabularyPositions)

  // Build once per vocabulary load — O(1) lookup for branch positioning
  const vocabPositionMap = useMemo(
    () => buildVocabPositionMap(vocabularyPositions?.tokens, visualizationParams.vocabSpread),
    [vocabularyPositions, visualizationParams.vocabSpread]
  )

  const positions = useMemo(() => {
    // For input_embedding vocabulary: step positions are static token lookups, so use
    // the vocabulary map directly. vocabPositionMap already has scaled positions.
    const isInputEmbedding = vocabularyPositions?.embeddingSpace === 'input_embeddings'

    const raw = steps.map((step, idx) => {
      if (isInputEmbedding) {
        const vocabPos = vocabPositionMap.get(step.token.id)
        if (vocabPos) return vocabPos
      }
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

    // Lock vocab-grounded positions so spreading never moves them off their canonical spot
    const locked = isInputEmbedding
      ? new Set(steps.reduce<number[]>((acc, s, i) => { if (vocabPositionMap.has(s.token.id)) acc.push(i); return acc }, []))
      : undefined
    return separateClosePositions(raw, nodeOverlapSpread, locked)
  }, [steps, nodeOverlapSpread, vocabPositionMap, vocabularyPositions])
  
  const linePoints = useMemo(() => positions.map(p => new THREE.Vector3(...p)), [positions])

  // Deduplicate nodes by position — same token (or any token) at the same 3D coordinate
  // should render once with a visit count, not multiple overlapping spheres.
  // We keep the trajectory line connecting all original steps (it naturally overlaps at
  // duplicate positions), but render only one sphere + label per unique coordinate.
  const uniqueNodes = useMemo(() => {
    const map = new Map<string, { step: TrajectoryStep; count: number; indices: number[] }>()
    for (let i = 0; i < steps.length; i++) {
      const pos = positions[i]
      // Round to 6 decimals for floating-point equality key
      const key = `${pos[0].toFixed(6)},${pos[1].toFixed(6)},${pos[2].toFixed(6)}`
      const existing = map.get(key)
      if (existing) {
        existing.count++
        existing.indices.push(i)
        // Always keep the latest occurrence's step data (color, probability, etc.)
        existing.step = steps[i]
      } else {
        map.set(key, { step: steps[i], count: 1, indices: [i] })
      }
    }
    return Array.from(map.values()).map(({ step, count, indices }) => ({
      step,
      position: positions[indices[indices.length - 1]],
      count,
      isCurrentStep: indices.some(idx => idx === currentStep),
      lastIndex: indices[indices.length - 1],
      indices,
    }))
  }, [steps, positions, currentStep])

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
      
      {/* Trajectory nodes — deduplicated by position; same coordinate renders once with visit count */}
      {uniqueNodes.map(({ step, position, count, isCurrentStep, lastIndex, indices }) => (
        <TrajectoryNode
          key={`${lastIndex}-${indices[0]}`}
          step={step}
          position={position}
          isCurrentStep={isCurrentStep}
          isGenerating={isGenerating}
          onSelectStep={setSelectedStepIndex}
          baseNodeSize={visualizationParams.nodeSize}
          textOpacity={visualizationParams.textOpacity}
          visitCount={count}
          originalIndices={indices}
        />
      ))}

      {/* Dynamic branches — render for every original step. When
          showTopKOnInteractionOnly is enabled, only show branches for hovered or
          selected steps to reduce visual clutter. */}
      {showTopKAlternatives && steps.map((step, idx) => {
        const isHovered = hoveredStepIndex === idx
        const isSelected = selectedStepIndices.includes(idx)
        const shouldShow = !showTopKOnInteractionOnly || isHovered || isSelected
        if (!shouldShow) return null
        return (
          <BranchVisualization
            key={`branch-${idx}`}
            step={step}
            stepIndex={idx}
            mainPosition={positions[idx]}
            topP={0.9}
            vocabPositionMap={vocabPositionMap}
          />
        )
      })}
      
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
