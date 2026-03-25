import { Canvas } from '@react-three/fiber'
import { OrbitControls, Text, Html } from '@react-three/drei'
import { useStore } from '../hooks/useStore'
import { useMemo } from 'react'
import * as THREE from 'three'

function DataPoints() {
  const { embeddings, clusters, selectedEmbedding, setSelectedEmbedding } = useStore()
  
  const colors = useMemo(() => {
    const palette = ['#ff6b6b', '#4ecdc4', '#45b7d1', '#f9ca24', '#6c5ce7', '#a29bfe']
    return palette
  }, [])
  
  if (embeddings.length === 0) {
    return (
      <Html center>
        <div style={{ color: '#888', textAlign: 'center' }}>
          <p>No embeddings yet</p>
          <p style={{ fontSize: '0.8em' }}>Generate embeddings to visualize them here</p>
        </div>
      </Html>
    )
  }
  
  return (
    <group>
      {embeddings.map((emb, idx) => {
        const clusterId = clusters[idx] ?? -1
        const color = clusterId === -1 ? '#666' : colors[clusterId % colors.length]
        const isSelected = selectedEmbedding === emb.id
        
        return (
          <group key={emb.id} position={emb.position}>
            <mesh
              onClick={() => setSelectedEmbedding(isSelected ? null : emb.id)}
              onPointerOver={() => document.body.style.cursor = 'pointer'}
              onPointerOut={() => document.body.style.cursor = 'auto'}
            >
              <sphereGeometry args={[isSelected ? 0.15 : 0.08, 16, 16]} />
              <meshStandardMaterial 
                color={color} 
                emissive={color}
                emissiveIntensity={isSelected ? 0.5 : 0.2}
              />
            </mesh>
            {isSelected && (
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
                  {emb.text}
                </div>
              </Html>
            )}
          </group>
        )
      })}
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
    <Canvas camera={{ position: [5, 5, 5], fov: 50 }}>
      <color attach="background" args={['#1a1a1a']} />
      <ambientLight intensity={0.5} />
      <pointLight position={[10, 10, 10]} intensity={1} />
      <OrbitControls enableDamping />
      <Axes />
      <DataPoints />
      <gridHelper args={[10, 10, '#333', '#222']} position={[0, -0.01, 0]} />
    </Canvas>
  )
}
