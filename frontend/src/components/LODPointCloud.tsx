import { useMemo, useRef } from 'react'
import { Detailed } from '@react-three/drei'
import { useFrame } from '@react-three/fiber'
import * as THREE from 'three'
import { useStore } from '../hooks/useStore'

// Throttle threshold to avoid constant re-renders
const DISTANCE_UPDATE_THRESHOLD = 0.5

// Circular point texture — prevents square artifacts from pointsMaterial default.
const circleTexture = (() => {
  const size = 64
  const canvas = document.createElement('canvas')
  canvas.width = canvas.height = size
  const ctx = canvas.getContext('2d')!
  ctx.beginPath()
  ctx.arc(size / 2, size / 2, size / 2 - 1, 0, Math.PI * 2)
  ctx.fillStyle = 'white'
  ctx.fill()
  const tex = new THREE.CanvasTexture(canvas)
  tex.needsUpdate = true
  return tex
})()

interface VisualizationParams {
  nodeSize: number
  linkThickness: number
  textOpacity: number
  labelFadeDistance: number
  lodDistances: [number, number, number, number]
}

interface LODPointCloudProps {
  positions: Float32Array
  colors: Float32Array
  count: number
  onPointClick?: (index: number) => void
  visualizationParams?: VisualizationParams
}

// High detail: Individual spheres using InstancedMesh
function HighDetailPoints({ positions, colors, count, onClick, nodeSize = 0.08, textOpacity = 1.0 }: { positions: Float32Array, colors: Float32Array, count: number, onClick?: (index: number) => void, nodeSize?: number, textOpacity?: number }) {
  const meshRef = useRef<THREE.InstancedMesh>(null)
  const tempObject = useMemo(() => new THREE.Object3D(), [])
  const tempColor = useMemo(() => new THREE.Color(), [])

  useMemo(() => {
    if (!meshRef.current) return
    for (let i = 0; i < count; i++) {
      tempObject.position.set(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2])
      tempObject.updateMatrix()
      meshRef.current.setMatrixAt(i, tempObject.matrix)
      tempColor.setRGB(colors[i * 3], colors[i * 3 + 1], colors[i * 3 + 2])
      meshRef.current.setColorAt(i, tempColor)
    }
    meshRef.current.instanceMatrix.needsUpdate = true
    if (meshRef.current.instanceColor) meshRef.current.instanceColor.needsUpdate = true
  }, [positions, colors, count, tempObject, tempColor])

  return (
    <instancedMesh 
      ref={meshRef} 
      args={[undefined, undefined, count]}
      onClick={(e) => {
        e.stopPropagation()
        if (e.instanceId !== undefined && onClick) onClick(e.instanceId)
      }}
      onPointerOver={() => document.body.style.cursor = 'pointer'}
      onPointerOut={() => document.body.style.cursor = 'auto'}
    >
      <sphereGeometry args={[nodeSize, 8, 8]} />
      <meshStandardMaterial vertexColors transparent opacity={textOpacity} />
    </instancedMesh>
  )
}

// Medium/Low/Minimal detail: BufferGeometry points
function DetailPoints({ positions, colors, size, onClick, textOpacity = 1.0 }: { positions: Float32Array, colors: Float32Array, size: number, onClick?: (index: number) => void, textOpacity?: number }) {
  const pointsRef = useRef<THREE.Points>(null)
  
  const geometry = useMemo(() => {
    const geo = new THREE.BufferGeometry()
    geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3))
    geo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3))
    return geo
  }, [positions, colors])

  return (
    <points 
      ref={pointsRef} 
      geometry={geometry}
      onClick={(e) => {
        e.stopPropagation()
        if (e.index !== undefined && onClick) onClick(e.index)
      }}
      onPointerOver={() => document.body.style.cursor = 'pointer'}
      onPointerOut={() => document.body.style.cursor = 'auto'}
    >
      <pointsMaterial
        size={size}
        vertexColors
        sizeAttenuation
        transparent
        opacity={textOpacity}
        map={circleTexture}
        alphaTest={0.5}
        depthWrite={false}
      />
    </points>
  )
}

export function LODPointCloud({ positions, colors, count, onPointClick, visualizationParams }: LODPointCloudProps) {
  const { lodConfig, setCameraDistance, cameraDistance } = useStore()
  const groupRef = useRef<THREE.Group>(null)
  
  // Track camera distance with throttling to avoid constant re-renders
  useFrame(({ camera }) => {
    if (groupRef.current) {
      const newDistance = camera.position.length()
      // Only update state if distance changed significantly
      if (Math.abs(newDistance - cameraDistance) > DISTANCE_UPDATE_THRESHOLD) {
        setCameraDistance(newDistance)
      }
    }
  })
  
  // Use visualizationParams if provided, otherwise use defaults
  const nodeSize = visualizationParams?.nodeSize ?? 0.03
  const textOpacity = visualizationParams?.textOpacity ?? 1.0
  const distances = visualizationParams?.lodDistances ?? lodConfig?.distances ?? [0, 10, 25, 50]
  
  // Scale node sizes based on nodeSize parameter
  const highDetailSize = nodeSize * 2.67 // 0.08 / 0.03 = 2.67
  const mediumDetailSize = nodeSize * 3.33 // 0.1 / 0.03 = 3.33
  const lowDetailSize = nodeSize * 1.67 // 0.05 / 0.03 = 1.67
  const minimalDetailSize = nodeSize * 0.67 // 0.02 / 0.03 = 0.67
  
  if (count === 0) return null

  return (
    <group ref={groupRef}>
      <Detailed distances={distances}>
        {/* Level 0: High detail - instanced spheres */}
        <HighDetailPoints positions={positions} colors={colors} count={count} onClick={onPointClick} nodeSize={highDetailSize} textOpacity={textOpacity} />
        
        {/* Level 1: Medium detail - larger points */}
        <DetailPoints positions={positions} colors={colors} size={mediumDetailSize} onClick={onPointClick} textOpacity={textOpacity} />
        
        {/* Level 2: Low detail - smaller points */}
        <DetailPoints positions={positions} colors={colors} size={lowDetailSize} onClick={onPointClick} textOpacity={textOpacity} />
        
        {/* Level 3: Minimal detail - tiny points */}
        <DetailPoints positions={positions} colors={colors} size={minimalDetailSize} onClick={onPointClick} textOpacity={textOpacity} />
      </Detailed>
    </group>
  )
}
