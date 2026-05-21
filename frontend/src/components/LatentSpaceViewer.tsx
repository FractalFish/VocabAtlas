import React, { useMemo, useEffect, useRef } from 'react'
import { Canvas, useThree, useFrame } from '@react-three/fiber'
import { OrbitControls, Html, PerformanceMonitor } from '@react-three/drei'
import { useStore } from '../hooks/useStore'
import * as THREE from 'three'
import { LODPointCloud } from './LODPointCloud'
import { ChunkedLODPointCloud } from './ChunkedLODPointCloud'
import { TrajectoryPath } from './TrajectoryPath'
import { ErrorBoundary } from './ErrorBoundary'
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib'
import { formatTokenText, CLUSTER_PALETTE } from '../utils/clusterColors'


// Vocabulary point cloud as semantic landscape background
// Uses spatial chunking for efficient LOD with 50K+ tokens
function VocabularyCloud() {
  const { vocabularyPositions, vocabularyLoading, setSelectedEmbedding, selectedEmbedding, visualizationParams, clusterResult, selectedClusterIds, hoveredVocabTokenId, selectedVocabTokenIds } = useStore()

  // Token id → scaled 3D position for hover and selection highlighting
  // Must use the same vocabSpread as the visual cloud to stay aligned.
  const tokenIdToPosition = useMemo(() => {
    const m = new Map<number, [number, number, number]>()
    const tokens = vocabularyPositions?.tokens
    if (!tokens || tokens.length === 0) return m
    const spread = visualizationParams.vocabSpread
    const centroid = tokens.reduce(
      (acc, t) => ({ x: acc.x + t.position[0], y: acc.y + t.position[1], z: acc.z + t.position[2] }),
      { x: 0, y: 0, z: 0 }
    )
    centroid.x /= tokens.length
    centroid.y /= tokens.length
    centroid.z /= tokens.length
    tokens.forEach(t => {
      m.set(t.id, [
        centroid.x + (t.position[0] - centroid.x) * spread,
        centroid.y + (t.position[1] - centroid.y) * spread,
        centroid.z + (t.position[2] - centroid.z) * spread,
      ])
    })
    return m
  }, [vocabularyPositions, visualizationParams.vocabSpread])

  const tokenIdToText = useMemo(() => {
    const m = new Map<number, string>()
    vocabularyPositions?.tokens.forEach(t => m.set(t.id, t.text))
    return m
  }, [vocabularyPositions])

  // Pre-compute cluster color map and token groupings from cluster result (one pass)
  const validationClusterInfo = useMemo(() => {
    if (!clusterResult || !vocabularyPositions) return null
    const sorted = [...clusterResult.clusters].sort((a, b) => b.size - a.size)
    const colorMap = new Map<number, THREE.Color>()
    sorted.forEach((cluster, i) => {
      colorMap.set(cluster.id, new THREE.Color(CLUSTER_PALETTE[i % CLUSTER_PALETTE.length]))
    })
    const tokensByCluster = new Map<number, number[]>()
    clusterResult.tokenClusterIds.forEach((cid, idx) => {
      if (cid === -1) return
      if (!tokensByCluster.has(cid)) tokensByCluster.set(cid, [])
      tokensByCluster.get(cid)!.push(idx)
    })
    return { sorted, top: sorted.slice(0, 20), colorMap, tokensByCluster }
  }, [clusterResult, vocabularyPositions])

  const { positions, colors } = useMemo(() => {
    if (!vocabularyPositions || vocabularyPositions.tokens.length === 0) {
      return { positions: new Float32Array(0), colors: new Float32Array(0) }
    }
    const tokens = vocabularyPositions.tokens
    const pos = new Float32Array(tokens.length * 3)
    const col = new Float32Array(tokens.length * 3)
    const baseColor = new THREE.Color('#4a5568')
    const selectedSet = new Set(selectedClusterIds)

    // Apply vocabSpread to adjust distance between tokens in 3D space.
    // Scale relative to centroid to keep the cloud centered.
    const spread = visualizationParams.vocabSpread
    const centroid = tokens.reduce(
      (acc, t) => ({ x: acc.x + t.position[0], y: acc.y + t.position[1], z: acc.z + t.position[2] }),
      { x: 0, y: 0, z: 0 }
    )
    centroid.x /= tokens.length
    centroid.y /= tokens.length
    centroid.z /= tokens.length

    tokens.forEach((token, idx) => {
      pos[idx * 3] = centroid.x + (token.position[0] - centroid.x) * spread
      pos[idx * 3 + 1] = centroid.y + (token.position[1] - centroid.y) * spread
      pos[idx * 3 + 2] = centroid.z + (token.position[2] - centroid.z) * spread

      if (validationClusterInfo) {
        const { colorMap } = validationClusterInfo
        const clusterId = clusterResult!.tokenClusterIds[idx] ?? -1
        if (clusterId === -1) {
          // Noise points: visible gray (was 0.15/0.15/0.2 which was nearly black)
          col[idx * 3] = 0.35; col[idx * 3 + 1] = 0.35; col[idx * 3 + 2] = 0.4
        } else {
          const c = colorMap.get(clusterId) ?? baseColor
          if (selectedSet.size > 0) {
            if (selectedSet.has(clusterId)) {
              col[idx * 3] = Math.min(c.r * 1.8 + 0.1, 1)
              col[idx * 3 + 1] = Math.min(c.g * 1.8 + 0.1, 1)
              col[idx * 3 + 2] = Math.min(c.b * 1.8 + 0.1, 1)
            } else {
              // Unselected clusters: subdued but still visible (was 0.2, too dark)
              col[idx * 3] = c.r * 0.4; col[idx * 3 + 1] = c.g * 0.4; col[idx * 3 + 2] = c.b * 0.4
            }
          } else {
            col[idx * 3] = c.r * 0.75; col[idx * 3 + 1] = c.g * 0.75; col[idx * 3 + 2] = c.b * 0.75
          }
        }
      } else {
        const variation = (Math.sin(token.id * 0.01) + 1) * 0.1
        col[idx * 3] = baseColor.r + variation
        col[idx * 3 + 1] = baseColor.g + variation * 0.5
        col[idx * 3 + 2] = baseColor.b + variation * 0.2
      }
    })

    return { positions: pos, colors: col }
  }, [vocabularyPositions, validationClusterInfo, clusterResult, selectedClusterIds, visualizationParams.vocabSpread])

  // Don't show loading message here - StatusOverlay handles it to avoid overlap
  if (vocabularyLoading) return null
  if (!vocabularyPositions || positions.length === 0) return null

  const hoveredPos = hoveredVocabTokenId !== null ? tokenIdToPosition.get(hoveredVocabTokenId) ?? null : null

  return (
    <>
      <ChunkedLODPointCloud
        positions={positions}
        colors={colors}
        count={vocabularyPositions.tokens.length}
        chunkSize={500}
        lodDistances={visualizationParams.lodDistances}
        opacity={visualizationParams.pointOpacity}
        onPointClick={(index) => {
          // Clicking a token in 3D selects its cluster (same behavior as sidebar)
          if (clusterResult) {
            const clusterId = clusterResult.tokenClusterIds[index]
            if (clusterId !== -1) {
              const { toggleSelectedClusterId } = useStore.getState()
              toggleSelectedClusterId(clusterId)
            }
          }
        }}
      />
      {/* Selected vocab tokens — persistent blue pins with labels */}
      {selectedVocabTokenIds.map(id => {
        const pos = tokenIdToPosition.get(id)
        if (!pos) return null
        const isHovered = id === hoveredVocabTokenId
        return (
          <group key={id} position={pos}>
            <mesh>
              <sphereGeometry args={[isHovered ? 0.14 : 0.11, 10, 10]} />
              <meshStandardMaterial color="#646cff" emissive="#646cff" emissiveIntensity={isHovered ? 0.9 : 0.55} transparent opacity={0.92} />
            </mesh>
            <Html position={[0, 0.26, 0]} center>
              <div style={{ background: 'rgba(8,12,28,0.92)', color: '#a0a8ff', padding: '2px 7px', borderRadius: '4px', fontSize: '11px', fontFamily: 'monospace', whiteSpace: 'nowrap', pointerEvents: 'none', borderLeft: '2px solid #646cff' }}>
                {formatTokenText(tokenIdToText.get(id) ?? '')}
              </div>
            </Html>
          </group>
        )
      })}
      {/* Hovered token not in selection — ephemeral blue highlight with label */}
      {hoveredVocabTokenId !== null && !selectedVocabTokenIds.includes(hoveredVocabTokenId) && hoveredPos && (
        <group position={hoveredPos}>
          <mesh>
            <sphereGeometry args={[0.12, 10, 10]} />
            <meshStandardMaterial color="#646cff" emissive="#646cff" emissiveIntensity={0.7} transparent opacity={0.9} />
          </mesh>
          <Html position={[0, 0.26, 0]} center>
            <div style={{ background: 'rgba(8,12,28,0.92)', color: '#a0a8ff', padding: '2px 7px', borderRadius: '4px', fontSize: '11px', fontFamily: 'monospace', whiteSpace: 'nowrap', pointerEvents: 'none', borderLeft: '2px solid #646cff' }}>
              {formatTokenText(tokenIdToText.get(hoveredVocabTokenId) ?? '')}
            </div>
          </Html>
        </group>
      )}
    </>
  )
}

function DataPoints() {
  const { embeddings, clusters, selectedEmbedding, setSelectedEmbedding, visualizationParams } = useStore()

  const colors = useMemo(() => ['#ff6b6b', '#4ecdc4', '#45b7d1', '#f9ca24', '#6c5ce7', '#a29bfe'], [])

  // Only render embeddings that have a UMAP position
  const positionedEmbeddings = useMemo(
    () => embeddings.filter(e => e.position !== null),
    [embeddings]
  )

  const { positions, colorData } = useMemo(() => {
    if (positionedEmbeddings.length === 0) return { positions: new Float32Array(0), colorData: new Float32Array(0) }
    const pos = new Float32Array(positionedEmbeddings.length * 3)
    const col = new Float32Array(positionedEmbeddings.length * 3)
    const tempColor = new THREE.Color()
    positionedEmbeddings.forEach((emb, idx) => {
      const p = emb.position!
      pos[idx * 3] = p[0]
      pos[idx * 3 + 1] = p[1]
      pos[idx * 3 + 2] = p[2]
      const globalIdx = embeddings.indexOf(emb)
      const clusterId = clusters[globalIdx] ?? -1
      tempColor.set(clusterId === -1 ? '#666' : colors[clusterId % colors.length])
      col[idx * 3] = tempColor.r
      col[idx * 3 + 1] = tempColor.g
      col[idx * 3 + 2] = tempColor.b
    })
    return { positions: pos, colorData: col }
  }, [positionedEmbeddings, embeddings, clusters, colors])

  const selectedEmb = selectedEmbedding !== null ? embeddings.find(e => e.id === selectedEmbedding) : null
  const selectedIdx = selectedEmb ? embeddings.indexOf(selectedEmb) : -1
  const selectedClusterId = selectedIdx !== -1 ? clusters[selectedIdx] ?? -1 : -1
  const selectedColor = selectedClusterId === -1 ? '#666' : colors[selectedClusterId % colors.length]
  const sphereRadius = visualizationParams.nodeSize * 5

  return (
    <group>
      {positionedEmbeddings.length > 0 && (
        <LODPointCloud
          positions={positions}
          colors={colorData}
          count={positionedEmbeddings.length}
          visualizationParams={visualizationParams}
          onPointClick={(index) => {
            const emb = positionedEmbeddings[index]
            if (emb) setSelectedEmbedding(selectedEmbedding === emb.id ? null : emb.id)
          }}
        />
      )}
      {selectedEmb && selectedEmb.position && (
        <group position={selectedEmb.position}>
          <mesh
            onClick={() => setSelectedEmbedding(null)}
            onPointerOver={() => { document.body.style.cursor = 'pointer' }}
            onPointerOut={() => { document.body.style.cursor = 'auto' }}
          >
            <sphereGeometry args={[sphereRadius, 16, 16]} />
            <meshStandardMaterial color={selectedColor} emissive={selectedColor} emissiveIntensity={0.5} />
          </mesh>
        </group>
      )}
    </group>
  )
}

function Axes() {
  return (
    <group>
      {/* X axis */}
      <mesh position={[2, 0, 0]} rotation={[0, 0, Math.PI / 2]}>
        <cylinderGeometry args={[0.01, 0.01, 4, 8]} />
        <meshBasicMaterial color="#ff6b6b" />
      </mesh>
      {/* Y axis */}
      <mesh position={[0, 2, 0]}>
        <cylinderGeometry args={[0.01, 0.01, 4, 8]} />
        <meshBasicMaterial color="#4ecdc4" />
      </mesh>
      {/* Z axis */}
      <mesh position={[0, 0, 2]} rotation={[Math.PI / 2, 0, 0]}>
        <cylinderGeometry args={[0.01, 0.01, 4, 8]} />
        <meshBasicMaterial color="#45b7d1" />
      </mesh>
    </group>
  )
}

interface CameraControllerProps {
  controlsRef: React.RefObject<OrbitControlsImpl | null>
}

function CameraController({ controlsRef }: CameraControllerProps) {
  const { camera } = useThree()
  const { trajectory, embeddings, vocabularyPositions, visualizationParams, cameraFocusTarget, setCameraFocusTarget, cameraFocusBounds, setCameraFocusBounds, refocusRequestId } = useStore()
  const hasFocusedThisGeneration = useRef(false)
  const prevIsGenerating = useRef(false)

  // Smooth camera animation state
  const cameraAnim = useRef<{
    active: boolean
    t: number
    startPos: THREE.Vector3
    targetPos: THREE.Vector3
    startLook: THREE.Vector3
    targetLook: THREE.Vector3
  }>({ active: false, t: 0, startPos: new THREE.Vector3(), targetPos: new THREE.Vector3(), startLook: new THREE.Vector3(), targetLook: new THREE.Vector3() })

  function startAnim(targetPos: THREE.Vector3, targetLook: THREE.Vector3) {
    if (!controlsRef.current) return
    cameraAnim.current = {
      active: true,
      t: 0,
      startPos: camera.position.clone(),
      targetPos: targetPos.clone(),
      startLook: controlsRef.current.target.clone(),
      targetLook: targetLook.clone(),
    }
  }

  useFrame((_state, delta) => {
    const anim = cameraAnim.current
    if (!anim.active || !controlsRef.current) return
    anim.t = Math.min(anim.t + delta * 2.0, 1)
    // Ease-in-out cubic
    const t = anim.t < 0.5 ? 4 * anim.t * anim.t * anim.t : 1 - Math.pow(-2 * anim.t + 2, 3) / 2
    camera.position.lerpVectors(anim.startPos, anim.targetPos, t)
    controlsRef.current.target.lerpVectors(anim.startLook, anim.targetLook, t)
    controlsRef.current.update()
    if (anim.t >= 1) anim.active = false
  })
  
  // Compute focus target from trajectory or embeddings or vocabulary.
  // Must resolve trajectory positions exactly as TrajectoryPath does:
  // for input_embeddings, use vocabPositionMap; otherwise use step.position3d.
  const focusTarget = useMemo(() => {
    // Priority: trajectory steps > embeddings > vocabulary > origin
    const points: [number, number, number][] = []

    if (trajectory.steps.length > 0) {
      const isInputEmbedding = vocabularyPositions?.embeddingSpace === 'input_embeddings'
      // Build vocab map with current spread so focus aligns with rendered nodes
      const tokenMap = new Map<number, [number, number, number]>()
      if (isInputEmbedding && vocabularyPositions) {
        const tokens = vocabularyPositions.tokens
        const spread = visualizationParams.vocabSpread
        const c = tokens.reduce(
          (acc, t) => ({ x: acc.x + t.position[0], y: acc.y + t.position[1], z: acc.z + t.position[2] }),
          { x: 0, y: 0, z: 0 }
        )
        c.x /= tokens.length; c.y /= tokens.length; c.z /= tokens.length
        tokens.forEach(t => {
          tokenMap.set(t.id, [
            c.x + (t.position[0] - c.x) * spread,
            c.y + (t.position[1] - c.y) * spread,
            c.z + (t.position[2] - c.z) * spread,
          ])
        })
      }

      trajectory.steps.forEach(step => {
        if (isInputEmbedding) {
          const vocabPos = tokenMap.get(step.token.id)
          if (vocabPos) {
            points.push(vocabPos)
            return
          }
        }
        if (step.position3d && Array.isArray(step.position3d) && step.position3d.length === 3 && step.position3d.every(v => typeof v === 'number' && !isNaN(v))) {
          points.push(step.position3d as [number, number, number])
        }
      })
    } else if (embeddings.length > 0) {
      embeddings.forEach(emb => {
        if (emb.position) points.push(emb.position)
      })
    } else if (vocabularyPositions && vocabularyPositions.tokens.length > 0) {
      // Vocabulary cloud fallback: apply vocabSpread scaling
      const spread = visualizationParams.vocabSpread
      const c = vocabularyPositions.tokens.reduce(
        (acc, t) => ({ x: acc.x + t.position[0], y: acc.y + t.position[1], z: acc.z + t.position[2] }),
        { x: 0, y: 0, z: 0 }
      )
      c.x /= vocabularyPositions.tokens.length
      c.y /= vocabularyPositions.tokens.length
      c.z /= vocabularyPositions.tokens.length
      vocabularyPositions.tokens.forEach(token => {
        points.push([
          c.x + (token.position[0] - c.x) * spread,
          c.y + (token.position[1] - c.y) * spread,
          c.z + (token.position[2] - c.z) * spread,
        ])
      })
    }

    if (points.length === 0) {
      return null
    }

    // Compute centroid
    const centroid: [number, number, number] = [0, 0, 0]
    points.forEach(p => {
      centroid[0] += p[0]
      centroid[1] += p[1]
      centroid[2] += p[2]
    })
    centroid[0] /= points.length
    centroid[1] /= points.length
    centroid[2] /= points.length

    // Compute bounding sphere radius for camera distance
    let maxDist = 0
    points.forEach(p => {
      const dist = Math.sqrt(
        (p[0] - centroid[0]) ** 2 +
        (p[1] - centroid[1]) ** 2 +
        (p[2] - centroid[2]) ** 2
      )
      maxDist = Math.max(maxDist, dist)
    })

    return { centroid, radius: Math.max(maxDist, 2), pointCount: points.length }
  }, [trajectory.steps, embeddings, vocabularyPositions, visualizationParams.vocabSpread])
  
  useEffect(() => {
    const { isGenerating } = trajectory
    const stepCount = trajectory.steps.length
    
    // Detect generation completion: was generating, now not generating, have steps
    const justFinishedGenerating = prevIsGenerating.current && !isGenerating && stepCount > 0
    
    // Reset flag when new generation starts
    if (isGenerating && !prevIsGenerating.current) {
      hasFocusedThisGeneration.current = false
    }
    
    prevIsGenerating.current = isGenerating
    
    // Reset when trajectory clears
    if (stepCount === 0) {
      hasFocusedThisGeneration.current = false
      return
    }
    
    if (!focusTarget || !controlsRef.current) {
      return
    }
    
    // Focus camera when generation finishes (not during)
    const shouldFocus = justFinishedGenerating && !hasFocusedThisGeneration.current
    
    if (shouldFocus) {
      hasFocusedThisGeneration.current = true
      const { centroid, radius } = focusTarget
      const distance = radius * 2.5 / Math.sqrt(3)
      startAnim(
        new THREE.Vector3(centroid[0] + distance, centroid[1] + distance, centroid[2] + distance),
        new THREE.Vector3(centroid[0], centroid[1], centroid[2])
      )
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps -- trajectory object reference changes too frequently, only re-run on specific properties
  }, [focusTarget, camera, controlsRef, trajectory.steps.length, trajectory.isGenerating])

  // Focus camera whenever vocabulary changes (first load or reload with different model)
  const prevVocabRef = useRef<typeof vocabularyPositions>(null)
  useEffect(() => {
    const justChanged = prevVocabRef.current !== vocabularyPositions && vocabularyPositions !== null
    prevVocabRef.current = vocabularyPositions
    if (!justChanged || !focusTarget || !controlsRef.current) return
    if (trajectory.steps.length > 0) return  // trajectory takes priority
    const { centroid, radius } = focusTarget
    // 0.6 gives a tighter initial framing on first vocab load
    const distance = radius * 2.5 * 0.6 / Math.sqrt(3)
    startAnim(
      new THREE.Vector3(centroid[0] + distance, centroid[1] + distance, centroid[2] + distance),
      new THREE.Vector3(centroid[0], centroid[1], centroid[2])
    )
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [vocabularyPositions])

  // Programmatic focus: animate camera to a specific node position from the sidebar
  useEffect(() => {
    if (!cameraFocusTarget) return
    startAnim(
      new THREE.Vector3(cameraFocusTarget[0] + 2, cameraFocusTarget[1] + 2, cameraFocusTarget[2] + 2),
      new THREE.Vector3(...cameraFocusTarget)
    )
    setCameraFocusTarget(null)
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cameraFocusTarget, setCameraFocusTarget])

  // Bounds focus: animate camera to frame an entire region (e.g. a cluster)
  useEffect(() => {
    if (!cameraFocusBounds) return
    const { centroid, radius } = cameraFocusBounds
    // Divide by sqrt(3) so the diagonal offset lands the camera at exactly `distance` from centroid
    const distance = Math.max(radius * 2.5, 5) / Math.sqrt(3)
    startAnim(
      new THREE.Vector3(centroid[0] + distance, centroid[1] + distance, centroid[2] + distance),
      new THREE.Vector3(...centroid)
    )
    setCameraFocusBounds(null)
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cameraFocusBounds, setCameraFocusBounds])

  // Re-focus button: animate back to trajectory overview
  useEffect(() => {
    if (refocusRequestId === 0 || !focusTarget) return
    const { centroid, radius } = focusTarget
    const distance = radius * 2.5 / Math.sqrt(3)
    startAnim(
      new THREE.Vector3(centroid[0] + distance, centroid[1] + distance, centroid[2] + distance),
      new THREE.Vector3(centroid[0], centroid[1], centroid[2])
    )
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [refocusRequestId])

  return null
}

// Single status overlay to avoid overlapping messages
function StatusOverlay() {
  const { vocabularyLoading, embeddings, trajectory, vocabularyPositions } = useStore()

  if (vocabularyLoading) {
    return (
      <Html center>
        <div style={{ color: '#888', textAlign: 'center' }}>
          <p>Loading vocabulary space...</p>
          <p style={{ fontSize: '0.8em' }}>This may take a few minutes on first load</p>
        </div>
      </Html>
    )
  }

  if (embeddings.length === 0 && trajectory.steps.length === 0 && !trajectory.isGenerating && (!vocabularyPositions || vocabularyPositions.tokens.length === 0)) {
    return (
      <Html center>
        <div style={{ color: '#888', textAlign: 'center' }}>
          <p>Nothing to show yet</p>
          <p style={{ fontSize: '0.8em' }}>Load vocabulary to see things</p>
        </div>
      </Html>
    )
  }

  return null
}

export default function LatentSpaceViewer() {
  const controlsRef = useRef<OrbitControlsImpl | null>(null)
  const { sceneParams } = useStore()

  return (
    <ErrorBoundary>
      <Canvas camera={{ position: [5, 5, 5], fov: sceneParams.fov }} resize={{ scroll: false, debounce: { scroll: 50, resize: 0 } }}>
        <color attach="background" args={[sceneParams.backgroundColor]} />
        <PerformanceMonitor>
          <ambientLight intensity={sceneParams.ambientIntensity} />
          <pointLight position={[10, 10, 10]} intensity={1} />
          <OrbitControls
            ref={controlsRef}
            enableDamping
            autoRotate={sceneParams.autoRotate}
            autoRotateSpeed={sceneParams.autoRotateSpeed}
          />
          <CameraController controlsRef={controlsRef} />
          <StatusOverlay />
          {sceneParams.showAxes && <Axes />}
          <VocabularyCloud />
          <DataPoints />
          <TrajectoryPath />
          {sceneParams.showGrid && (
            <gridHelper args={[10, 10, '#333', '#222']} position={[0, -0.01, 0]} />
          )}
        </PerformanceMonitor>
      </Canvas>
    </ErrorBoundary>
  )
}
