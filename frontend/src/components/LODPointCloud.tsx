import { useMemo, useRef } from 'react'
import { Detailed } from '@react-three/drei'
import { useFrame } from '@react-three/fiber'
import * as THREE from 'three'
import { useStore } from '../hooks/useStore'

// Throttle threshold to avoid constant re-renders
const DISTANCE_UPDATE_THRESHOLD = 0.5

interface LODPointCloudProps {
  positions: Float32Array
  colors: Float32Array
  count: number
  onPointClick?: (index: number) => void
}

// High detail: Individual spheres using InstancedMesh
function HighDetailPoints({ positions, colors, count, onClick }: { positions: Float32Array, colors: Float32Array, count: number, onClick?: (index: number) => void }) {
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
      <sphereGeometry args={[0.08, 16, 16]} />
      <meshStandardMaterial vertexColors />
    </instancedMesh>
  )
}

// Medium/Low/Minimal detail: BufferGeometry points
function DetailPoints({ positions, colors, size, onClick }: { positions: Float32Array, colors: Float32Array, size: number, onClick?: (index: number) => void }) {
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
      <pointsMaterial size={size} vertexColors sizeAttenuation />
    </points>
  )
}

export function LODPointCloud({ positions, colors, count, onPointClick }: LODPointCloudProps) {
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
  
  // Default distances if no config loaded
  const distances = lodConfig?.distances ?? [0, 10, 25, 50]
  
  if (count === 0) return null

  return (
    <group ref={groupRef}>
      <Detailed distances={distances}>
        {/* Level 0: High detail - instanced spheres */}
        <HighDetailPoints positions={positions} colors={colors} count={count} onClick={onPointClick} />
        
        {/* Level 1: Medium detail - larger points */}
        <DetailPoints positions={positions} colors={colors} size={0.1} onClick={onPointClick} />
        
        {/* Level 2: Low detail - smaller points */}
        <DetailPoints positions={positions} colors={colors} size={0.05} onClick={onPointClick} />
        
        {/* Level 3: Minimal detail - tiny points */}
        <DetailPoints positions={positions} colors={colors} size={0.02} onClick={onPointClick} />
      </Detailed>
    </group>
  )
}
