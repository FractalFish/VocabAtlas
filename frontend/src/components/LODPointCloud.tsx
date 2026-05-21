import { useMemo, useRef } from 'react'
import * as THREE from 'three'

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

// Always render instanced spheres — LOD disabled per thesis requirements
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

export function LODPointCloud({ positions, colors, count, onPointClick, visualizationParams }: LODPointCloudProps) {
  const nodeSize = visualizationParams?.nodeSize ?? 0.03
  const textOpacity = visualizationParams?.textOpacity ?? 1.0
  const highDetailSize = nodeSize * 2.67

  if (count === 0) return null

  return (
    <HighDetailPoints
      positions={positions}
      colors={colors}
      count={count}
      onClick={onPointClick}
      nodeSize={highDetailSize}
      textOpacity={textOpacity}
    />
  )
}
