import { useEffect, useMemo, useRef, useState } from 'react'
import { useFrame, useThree } from '@react-three/fiber'
import * as THREE from 'three'

interface ChunkedLODPointCloudProps {
  positions: Float32Array
  colors: Float32Array
  count: number
  chunkSize?: number  // Target points per chunk
  lodDistances?: [number, number, number]  // [high, medium, low] detail thresholds
  onPointClick?: (index: number) => void
}

interface Chunk {
  positions: Float32Array
  colors: Float32Array
  count: number
  centroid: THREE.Vector3
  boundingSphere: number
  indices: number[]  // Original indices for click handling
}

// Divide points into spatial chunks using simple grid partitioning
function createChunks(
  positions: Float32Array,
  colors: Float32Array,
  count: number,
  targetChunkSize: number
): Chunk[] {
  if (count === 0) return []
  
  // Find bounding box
  let minX = Infinity, minY = Infinity, minZ = Infinity
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity
  
  for (let i = 0; i < count; i++) {
    const x = positions[i * 3]
    const y = positions[i * 3 + 1]
    const z = positions[i * 3 + 2]
    minX = Math.min(minX, x); maxX = Math.max(maxX, x)
    minY = Math.min(minY, y); maxY = Math.max(maxY, y)
    minZ = Math.min(minZ, z); maxZ = Math.max(maxZ, z)
  }
  
  // Calculate grid dimensions to achieve target chunk size
  const numChunks = Math.ceil(count / targetChunkSize)
  const gridDim = Math.max(2, Math.ceil(Math.cbrt(numChunks)))
  
  const cellSizeX = (maxX - minX) / gridDim || 1
  const cellSizeY = (maxY - minY) / gridDim || 1
  const cellSizeZ = (maxZ - minZ) / gridDim || 1
  
  // Assign points to grid cells
  const cellMap = new Map<string, { positions: number[], colors: number[], indices: number[] }>()
  
  for (let i = 0; i < count; i++) {
    const x = positions[i * 3]
    const y = positions[i * 3 + 1]
    const z = positions[i * 3 + 2]
    
    const cellX = Math.floor((x - minX) / cellSizeX)
    const cellY = Math.floor((y - minY) / cellSizeY)
    const cellZ = Math.floor((z - minZ) / cellSizeZ)
    const key = `${cellX},${cellY},${cellZ}`
    
    if (!cellMap.has(key)) {
      cellMap.set(key, { positions: [], colors: [], indices: [] })
    }
    
    const cell = cellMap.get(key)!
    cell.positions.push(x, y, z)
    cell.colors.push(colors[i * 3], colors[i * 3 + 1], colors[i * 3 + 2])
    cell.indices.push(i)
  }
  
  // Convert to Chunk objects
  const chunks: Chunk[] = []
  
  cellMap.forEach((cell) => {
    const chunkCount = cell.indices.length
    const pos = new Float32Array(cell.positions)
    const col = new Float32Array(cell.colors)
    
    // Compute centroid
    let cx = 0, cy = 0, cz = 0
    for (let i = 0; i < chunkCount; i++) {
      cx += pos[i * 3]
      cy += pos[i * 3 + 1]
      cz += pos[i * 3 + 2]
    }
    cx /= chunkCount
    cy /= chunkCount
    cz /= chunkCount
    
    // Compute bounding sphere radius
    let maxDist = 0
    for (let i = 0; i < chunkCount; i++) {
      const dx = pos[i * 3] - cx
      const dy = pos[i * 3 + 1] - cy
      const dz = pos[i * 3 + 2] - cz
      maxDist = Math.max(maxDist, Math.sqrt(dx * dx + dy * dy + dz * dz))
    }
    
    chunks.push({
      positions: pos,
      colors: col,
      count: chunkCount,
      centroid: new THREE.Vector3(cx, cy, cz),
      boundingSphere: maxDist,
      indices: cell.indices
    })
  })
  
  return chunks
}

// Single chunk with LOD based on camera distance
function ChunkLOD({ 
  chunk, 
  lodDistances,
  cameraPosition 
}: { 
  chunk: Chunk
  lodDistances: [number, number, number]
  cameraPosition: THREE.Vector3
}) {
  const distance = cameraPosition.distanceTo(chunk.centroid)
  
  // Determine LOD level based on distance
  // 0 = high detail (instanced spheres), 1 = medium (large points), 2 = low (small points), 3 = minimal
  let lodLevel: number
  if (distance < lodDistances[0]) {
    lodLevel = 0  // High detail
  } else if (distance < lodDistances[1]) {
    lodLevel = 1  // Medium
  } else if (distance < lodDistances[2]) {
    lodLevel = 2  // Low
  } else {
    lodLevel = 3  // Minimal
  }
  
  const geometry = useMemo(() => {
    const geo = new THREE.BufferGeometry()
    geo.setAttribute('position', new THREE.Float32BufferAttribute(chunk.positions, 3))
    geo.setAttribute('color', new THREE.Float32BufferAttribute(chunk.colors, 3))
    return geo
  }, [chunk])
  
  // Dispose geometry on unmount to prevent memory leaks
  useEffect(() => {
    return () => {
      geometry.dispose()
    }
  }, [geometry])
  
  // High detail: instanced spheres (only for small chunks nearby)
  if (lodLevel === 0 && chunk.count < 1000) {
    return <HighDetailChunk chunk={chunk} />
  }
  
  // All other levels: points with varying sizes
  const pointSize = lodLevel === 0 ? 0.08 : lodLevel === 1 ? 0.05 : lodLevel === 2 ? 0.03 : 0.015
  const opacity = lodLevel === 3 ? 0.3 : lodLevel === 2 ? 0.5 : 0.7
  
  return (
    <points geometry={geometry}>
      <pointsMaterial 
        size={pointSize} 
        vertexColors 
        sizeAttenuation 
        transparent 
        opacity={opacity}
      />
    </points>
  )
}

// High detail instanced spheres for nearby chunks
function HighDetailChunk({ chunk }: { chunk: Chunk }) {
  const meshRef = useRef<THREE.InstancedMesh>(null)
  const tempObject = useMemo(() => new THREE.Object3D(), [])
  const tempColor = useMemo(() => new THREE.Color(), [])
  
  // Use useEffect for side effects (updating instance matrices)
  useEffect(() => {
    if (!meshRef.current) return
    for (let i = 0; i < chunk.count; i++) {
      tempObject.position.set(
        chunk.positions[i * 3],
        chunk.positions[i * 3 + 1],
        chunk.positions[i * 3 + 2]
      )
      tempObject.updateMatrix()
      meshRef.current.setMatrixAt(i, tempObject.matrix)
      tempColor.setRGB(chunk.colors[i * 3], chunk.colors[i * 3 + 1], chunk.colors[i * 3 + 2])
      meshRef.current.setColorAt(i, tempColor)
    }
    meshRef.current.instanceMatrix.needsUpdate = true
    if (meshRef.current.instanceColor) meshRef.current.instanceColor.needsUpdate = true
  }, [chunk, tempObject, tempColor])
  
  return (
    <instancedMesh ref={meshRef} args={[undefined, undefined, chunk.count]}>
      <sphereGeometry args={[0.04, 6, 6]} />
      <meshStandardMaterial vertexColors />
    </instancedMesh>
  )
}

export function ChunkedLODPointCloud({ 
  positions, 
  colors, 
  count,
  chunkSize = 500,
  lodDistances = [15, 30, 60],
  // onPointClick - TODO: implement click handling with chunk indices
}: ChunkedLODPointCloudProps) {
  const { camera } = useThree()
  const [cameraPosition, setCameraPosition] = useState(() => camera.position.clone())
  const frameCountRef = useRef(0)
  
  // Create chunks once when data changes
  const chunks = useMemo(() => 
    createChunks(positions, colors, count, chunkSize),
    [positions, colors, count, chunkSize]
  )
  
  // Update camera position every N frames for LOD recalculation
  useFrame(() => {
    frameCountRef.current++
    if (frameCountRef.current % 10 === 0) {  // Update every 10 frames (~6 FPS LOD updates)
      const dist = camera.position.distanceTo(cameraPosition)
      if (dist > 2) {  // Only update if camera moved significantly
        setCameraPosition(camera.position.clone())
      }
    }
  })
  
  if (count === 0) return null
  
  return (
    <group>
      {chunks.map((chunk, idx) => (
        <ChunkLOD 
          key={idx}
          chunk={chunk}
          lodDistances={lodDistances}
          cameraPosition={cameraPosition}
        />
      ))}
    </group>
  )
}
