import { useMemo, useRef } from 'react'
import { useFrame } from '@react-three/fiber'
import { Line, Html } from '@react-three/drei'
import * as THREE from 'three'
import { useStore } from '../hooks/useStore'

export function TrajectoryPath() {
  const { trajectory } = useStore()
  const { steps, isGenerating, currentStep } = trajectory
  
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
  
  // Animated current position
  const sphereRef = useRef<THREE.Mesh>(null!)
  
  useFrame(() => {
    if (sphereRef.current && positions.length > 0 && currentStep >= 0) {
      const pos = positions[Math.min(currentStep, positions.length - 1)]
      sphereRef.current.position.set(pos[0], pos[1], pos[2])
    }
  })
  
  if (steps.length === 0) return null
  
  const linePoints = positions.map(p => new THREE.Vector3(...p))
  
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
      
      {/* Point markers for each step */}
      {positions.map((pos, idx) => (
        <mesh key={idx} position={pos}>
          <sphereGeometry args={[0.04, 8, 8]} />
          <meshBasicMaterial 
            color={idx === currentStep ? '#00ff00' : '#ff9500'} 
            transparent 
            opacity={idx === currentStep ? 1 : 0.5}
          />
        </mesh>
      ))}
      
      {/* Current position sphere (animated) */}
      {isGenerating && currentStep >= 0 && (
        <mesh ref={sphereRef}>
          <sphereGeometry args={[0.08, 16, 16]} />
          <meshStandardMaterial color="#00ff00" emissive="#00ff00" emissiveIntensity={0.5} />
        </mesh>
      )}
      
      {/* Show current token */}
      {currentStep >= 0 && steps[currentStep] && (
        <Html position={positions[currentStep]} center>
          <div style={{
            background: 'rgba(255, 149, 0, 0.9)',
            padding: '4px 8px',
            borderRadius: '4px',
            color: '#fff',
            fontSize: '11px',
            whiteSpace: 'nowrap',
          }}>
            {steps[currentStep].token.text}
          </div>
        </Html>
      )}
    </group>
  )
}
