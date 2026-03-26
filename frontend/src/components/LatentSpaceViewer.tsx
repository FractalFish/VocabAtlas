import { Canvas } from '@react-three/fiber'
import { OrbitControls, Html, PerformanceMonitor } from '@react-three/drei'
import { useStore } from '../hooks/useStore'
import { useMemo } from 'react'
import * as THREE from 'three'
import { LODPointCloud } from './LODPointCloud'
import { TrajectoryPath } from './TrajectoryPath'
import { ErrorBoundary } from './ErrorBoundary'

function DataPoints() {
  const { embeddings, clusters, selectedEmbedding, setSelectedEmbedding, trajectory } = useStore()
  
  const colors = useMemo(() => {
    const palette = ['#ff6b6b', '#4ecdc4', '#45b7d1', '#f9ca24', '#6c5ce7', '#a29bfe']
    return palette
  }, [])
  
  // Convert embeddings to Float32Arrays for LODPointCloud
  const { positions, colorData } = useMemo(() => {
    if (embeddings.length === 0) {
      return { positions: new Float32Array(0), colorData: new Float32Array(0) }
    }
    
    const pos = new Float32Array(embeddings.length * 3)
    const col = new Float32Array(embeddings.length * 3)
    const tempColor = new THREE.Color()
    
    embeddings.forEach((emb, idx) => {
      pos[idx * 3] = emb.position[0]
      pos[idx * 3 + 1] = emb.position[1]
      pos[idx * 3 + 2] = emb.position[2]
      
      const clusterId = clusters[idx] ?? -1
      const hexColor = clusterId === -1 ? '#666' : colors[clusterId % colors.length]
      tempColor.set(hexColor)
      col[idx * 3] = tempColor.r
      col[idx * 3 + 1] = tempColor.g
      col[idx * 3 + 2] = tempColor.b
    })
    
    return { positions: pos, colorData: col }
  }, [embeddings, clusters, colors])
  
  if (embeddings.length === 0 && trajectory.steps.length === 0) {
    return (
      <Html center>
        <div style={{ color: '#888', textAlign: 'center' }}>
          <p>No embeddings yet</p>
          <p style={{ fontSize: '0.8em' }}>Generate embeddings to visualize them here</p>
        </div>
      </Html>
    )
  }
  
  const selectedEmb = selectedEmbedding !== null ? embeddings.find(e => e.id === selectedEmbedding) : null;
  const selectedIdx = selectedEmb ? embeddings.indexOf(selectedEmb) : -1;
  const selectedClusterId = selectedIdx !== -1 ? clusters[selectedIdx] ?? -1 : -1;
  const selectedColor = selectedClusterId === -1 ? '#666' : colors[selectedClusterId % colors.length];

  return (
    <group>
      {embeddings.length > 0 && (
        <LODPointCloud 
          positions={positions} 
          colors={colorData} 
          count={embeddings.length}
          onPointClick={(index) => {
            const emb = embeddings[index];
            if (emb) {
              setSelectedEmbedding(selectedEmbedding === emb.id ? null : emb.id);
            }
          }}
        />
      )}
      {selectedEmb && (
        <group position={selectedEmb.position}>
          <mesh
            onClick={() => setSelectedEmbedding(null)}
            onPointerOver={() => document.body.style.cursor = 'pointer'}
            onPointerOut={() => document.body.style.cursor = 'auto'}
          >
            <sphereGeometry args={[0.15, 16, 16]} />
            <meshStandardMaterial 
              color={selectedColor} 
              emissive={selectedColor}
              emissiveIntensity={0.5}
            />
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
              textOverflow: 'ellipsis'
            }}>
              {selectedEmb.text}
            </div>
          </Html>
        </group>
      )}
      <TrajectoryPath />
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

export default function LatentSpaceViewer() {
  return (
    <ErrorBoundary>
      <Canvas camera={{ position: [5, 5, 5], fov: 50 }}>
        <color attach="background" args={['#1a1a1a']} />
        <PerformanceMonitor>
          <ambientLight intensity={0.5} />
          <pointLight position={[10, 10, 10]} intensity={1} />
          <OrbitControls enableDamping />
          <Axes />
          <DataPoints />
          <gridHelper args={[10, 10, '#333', '#222']} position={[0, -0.01, 0]} />
        </PerformanceMonitor>
      </Canvas>
    </ErrorBoundary>
  )
}
