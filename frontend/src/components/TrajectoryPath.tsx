import { useMemo, useRef, useState } from 'react'
import { useFrame } from '@react-three/fiber'
import { Line, Html } from '@react-three/drei'
import * as THREE from 'three'
import { useStore } from '../hooks/useStore'
import type { TrajectoryStep } from '../types'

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
  
  return (
    <group position={position}>
      {/* Node sphere */}
      <mesh
        onPointerOver={() => setIsHovered(true)}
        onPointerOut={() => setIsHovered(false)}
        onClick={() => setShowTopK(!showTopK)}
      >
        <sphereGeometry args={[isHovered ? 0.06 : 0.04, 8, 8]} />
        <meshBasicMaterial
          color={isCurrentStep ? '#00ff00' : isHovered ? '#ffcc00' : '#ff9500'}
          transparent
          opacity={isCurrentStep ? 1 : isHovered ? 0.9 : 0.6}
        />
      </mesh>
      
      {/* Token label - always visible after generation, or during generation for current */}
      {(showLabels || (isGenerating && isCurrentStep)) && (
        <Html
          center
          style={{ pointerEvents: 'none' }}
          position={[0, 0.12, 0]}
        >
          <div style={{
            background: isCurrentStep 
              ? 'rgba(0, 255, 0, 0.9)' 
              : 'rgba(255, 149, 0, 0.85)',
            padding: '2px 6px',
            borderRadius: '3px',
            color: isCurrentStep ? '#000' : '#fff',
            fontSize: '10px',
            fontFamily: 'monospace',
            whiteSpace: 'nowrap',
            userSelect: 'none',
          }}>
            {step.token.text || '␣'}
          </div>
        </Html>
      )}
      
      {/* Top-k tooltip on click */}
      {showTopK && step.topKTokens.length > 0 && (
        <Html center position={[0, 0.3, 0]}>
          <TopKTooltip step={step} onClose={() => setShowTopK(false)} />
        </Html>
      )}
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
