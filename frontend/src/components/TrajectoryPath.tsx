import { useMemo, useRef, useState } from 'react'
import { useFrame } from '@react-three/fiber'
import { Line, Html } from '@react-three/drei'
import * as THREE from 'three'
import { useStore } from '../hooks/useStore'
import type { TrajectoryStep } from '../types'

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
      
      {/* Probability color legend - show after generation */}
      {showLabels && <ProbabilityLegend />}
    </group>
  )
}
