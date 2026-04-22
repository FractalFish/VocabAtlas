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
import { computeVocabularyClusters } from '../utils/vocabularyClustering'

// Vocabulary point cloud as semantic landscape background
// Uses spatial chunking for efficient LOD with 50K+ tokens
function VocabularyCloud() {
  const { vocabularyPositions, vocabularyLoading, setSelectedEmbedding, selectedEmbedding } = useStore()
  
  const { positions, colors } = useMemo(() => {
    if (!vocabularyPositions || vocabularyPositions.tokens.length === 0) {
      return { positions: new Float32Array(0), colors: new Float32Array(0) }
    }
    
    const tokens = vocabularyPositions.tokens
    const pos = new Float32Array(tokens.length * 3)
    const col = new Float32Array(tokens.length * 3)
    
    // Use a subtle blue-gray color for vocabulary background
    const baseColor = new THREE.Color('#4a5568')
    
    tokens.forEach((token, idx) => {
      pos[idx * 3] = token.position[0]
      pos[idx * 3 + 1] = token.position[1]
      pos[idx * 3 + 2] = token.position[2]
      
      // Slight color variation based on position for visual interest
      const variation = (Math.sin(token.id * 0.01) + 1) * 0.1
      col[idx * 3] = baseColor.r + variation
      col[idx * 3 + 1] = baseColor.g + variation * 0.5
      col[idx * 3 + 2] = baseColor.b + variation * 0.2
    })
    
    return { positions: pos, colors: col }
  }, [vocabularyPositions])
  
  // Compute cluster data for semantic LOD
  const clusterData = useMemo(() => {
    if (!vocabularyPositions || vocabularyPositions.tokens.length === 0) return null
    // Compute clusters with reasonable parameters
    // eps will be auto-computed based on data scale
    return computeVocabularyClusters(vocabularyPositions)
  }, [vocabularyPositions])
  
  // Don't show loading message here - StatusOverlay handles it to avoid overlap
  if (vocabularyLoading) {
    return null
  }
  
  if (!vocabularyPositions || positions.length === 0) {
    return null
  }
  
  return (
    <ChunkedLODPointCloud
      positions={positions}
      colors={colors}
      count={vocabularyPositions.tokens.length}
      chunkSize={500}  // ~100 chunks for 50K tokens
      lodDistances={[0, 10, 25, 50]}  // Tune based on your scene scale
      clusterThreshold={80}  // Show clusters when camera distance > 80
      clusterData={clusterData ?? undefined}
      onPointClick={(index) => {
        const token = vocabularyPositions.tokens[index]
        if (token) {
          // Toggle selection: if same token clicked again, deselect
          setSelectedEmbedding(selectedEmbedding === token.id ? null : token.id)
        }
      }}
    />
  )
}

function DataPoints() {
  const { embeddings, clusters, selectedEmbedding, setSelectedEmbedding, visualizationParams } = useStore()

  const colors = useMemo(() => ['#ff6b6b', '#4ecdc4', '#45b7d1', '#f9ca24', '#6c5ce7', '#a29bfe'], [])

  const { positions, colorData } = useMemo(() => {
    if (embeddings.length === 0) return { positions: new Float32Array(0), colorData: new Float32Array(0) }
    const pos = new Float32Array(embeddings.length * 3)
    const col = new Float32Array(embeddings.length * 3)
    const tempColor = new THREE.Color()
    embeddings.forEach((emb, idx) => {
      pos[idx * 3] = emb.position[0]
      pos[idx * 3 + 1] = emb.position[1]
      pos[idx * 3 + 2] = emb.position[2]
      const clusterId = clusters[idx] ?? -1
      tempColor.set(clusterId === -1 ? '#666' : colors[clusterId % colors.length])
      col[idx * 3] = tempColor.r
      col[idx * 3 + 1] = tempColor.g
      col[idx * 3 + 2] = tempColor.b
    })
    return { positions: pos, colorData: col }
  }, [embeddings, clusters, colors])

  const selectedEmb = selectedEmbedding !== null ? embeddings.find(e => e.id === selectedEmbedding) : null
  const selectedIdx = selectedEmb ? embeddings.indexOf(selectedEmb) : -1
  const selectedClusterId = selectedIdx !== -1 ? clusters[selectedIdx] ?? -1 : -1
  const selectedColor = selectedClusterId === -1 ? '#666' : colors[selectedClusterId % colors.length]

  return (
    <group>
      {embeddings.length > 0 && (
        <LODPointCloud
          positions={positions}
          colors={colorData}
          count={embeddings.length}
          visualizationParams={visualizationParams}
          onPointClick={(index) => {
            const emb = embeddings[index]
            if (emb) setSelectedEmbedding(selectedEmbedding === emb.id ? null : emb.id)
          }}
        />
      )}
      {selectedEmb && (
        <group position={selectedEmb.position}>
          <mesh
            onClick={() => setSelectedEmbedding(null)}
            onPointerOver={() => { document.body.style.cursor = 'pointer' }}
            onPointerOut={() => { document.body.style.cursor = 'auto' }}
          >
            <sphereGeometry args={[0.15, 16, 16]} />
            <meshStandardMaterial color={selectedColor} emissive={selectedColor} emissiveIntensity={0.5} />
          </mesh>
          <Html position={[0, 0.2, 0]} center>
            <div style={{
              background: 'rgba(0,0,0,0.8)',
              padding: '8px 12px',
              borderRadius: '4px',
              color: '#fff',
              fontSize: '12px',
              maxWidth: '200px',
              whiteSpace: 'nowrap',
              overflow: 'hidden',
              textOverflow: 'ellipsis',
            }}>
              {selectedEmb.text}
            </div>
          </Html>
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
  const { trajectory, embeddings, cameraFocusTarget, setCameraFocusTarget, refocusRequestId } = useStore()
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
  
  // Compute focus target from trajectory or embeddings
  const focusTarget = useMemo(() => {
    // Priority: trajectory steps > embeddings > origin
    const points: [number, number, number][] = []
    
    if (trajectory.steps.length > 0) {
      trajectory.steps.forEach(step => {
        if (step.position3d) {
          points.push(step.position3d)
        }
      })
    } else if (embeddings.length > 0) {
      embeddings.forEach(emb => {
        points.push(emb.position)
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
        Math.pow(p[0] - centroid[0], 2) +
        Math.pow(p[1] - centroid[1], 2) +
        Math.pow(p[2] - centroid[2], 2)
      )
      maxDist = Math.max(maxDist, dist)
    })
    
    return { centroid, radius: Math.max(maxDist, 2), pointCount: points.length }
  }, [trajectory.steps, embeddings])
  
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
      const distance = radius * 2.5
      startAnim(
        new THREE.Vector3(centroid[0] + distance, centroid[1] + distance, centroid[2] + distance),
        new THREE.Vector3(centroid[0], centroid[1], centroid[2])
      )
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps -- trajectory object reference changes too frequently, only re-run on specific properties
  }, [focusTarget, camera, controlsRef, trajectory.steps.length, trajectory.isGenerating])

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

  // Re-focus button: animate back to trajectory overview
  useEffect(() => {
    if (refocusRequestId === 0 || !focusTarget) return
    const { centroid, radius } = focusTarget
    const distance = radius * 2.5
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
  const { vocabularyLoading, embeddings, trajectory, viewMode } = useStore()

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

  if (viewMode === 'embedding' && embeddings.length === 0) {
    return (
      <Html center>
        <div style={{ color: '#888', textAlign: 'center' }}>
          <p>No embeddings yet</p>
          <p style={{ fontSize: '0.8em' }}>Generate embeddings using the panel on the left</p>
        </div>
      </Html>
    )
  }

  if (viewMode === 'trajectory' && trajectory.steps.length === 0 && !trajectory.isGenerating) {
    return (
      <Html center>
        <div style={{ color: '#888', textAlign: 'center' }}>
          <p>No trajectory yet</p>
          <p style={{ fontSize: '0.8em' }}>Generate a trajectory using the panel on the left</p>
        </div>
      </Html>
    )
  }

  return null
}

const tabStyle = (active: boolean): React.CSSProperties => ({
  flex: 1,
  padding: '0 16px',
  background: active ? '#2a2a2a' : 'transparent',
  border: 'none',
  borderBottom: active ? '2px solid #ffcc00' : '2px solid transparent',
  color: active ? '#fff' : '#888',
  fontSize: '13px',
  cursor: 'pointer',
  fontFamily: 'monospace',
  letterSpacing: '0.03em',
  transition: 'color 0.15s',
})

export default function LatentSpaceViewer() {
  const controlsRef = useRef<OrbitControlsImpl | null>(null)
  const { sceneParams } = useStore()
  const viewMode = useStore(s => s.viewMode)
  const setViewMode = useStore(s => s.setViewMode)

  return (
    <ErrorBoundary>
      <div style={{ width: '100%', height: '100%', display: 'flex', flexDirection: 'column' }}>
        <div style={{ display: 'flex', height: '36px', background: '#111', borderBottom: '1px solid #2a2a2a', flexShrink: 0 }}>
          <button style={tabStyle(viewMode === 'embedding')} onClick={() => setViewMode('embedding')}>
            Embedding Space
          </button>
          <button style={tabStyle(viewMode === 'trajectory')} onClick={() => setViewMode('trajectory')}>
            Trajectory
          </button>
        </div>
        <div style={{ flex: 1, minHeight: 0 }}>
          <Canvas camera={{ position: [5, 5, 5], fov: sceneParams.fov }}>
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
              {viewMode === 'embedding' ? <DataPoints /> : <TrajectoryPath />}
              {sceneParams.showGrid && (
                <gridHelper args={[10, 10, '#333', '#222']} position={[0, -0.01, 0]} />
              )}
            </PerformanceMonitor>
          </Canvas>
        </div>
      </div>
    </ErrorBoundary>
  )
}
