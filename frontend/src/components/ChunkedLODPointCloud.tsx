import { useEffect, useMemo, useRef } from 'react'
import * as THREE from 'three'
import { Html } from '@react-three/drei'

interface ClusterData {
  centroids: Float32Array  // flattened [x,y,z, x,y,z,...]
  labels: string[]  // cluster labels (e.g., "fruits", "animals")
  colors: Float32Array  // cluster colors (RGB per cluster)
  sizes?: Float32Array  // token count per cluster — used for proportional sphere radius
  clusterTokenIndices?: number[][]  // indices of tokens in each cluster (optional)
}

interface ChunkedLODPointCloudProps {
  positions: Float32Array
  colors: Float32Array
  count: number
  chunkSize?: number  // Target points per chunk
  lodDistances?: [number, number, number, number]  // [boundary0, boundary1, boundary2, boundary3] for 4 LOD levels
  clusterThreshold?: number  // Distance threshold for cluster LOD (default 80)
  clusterData?: ClusterData
  onPointClick?: (index: number) => void
  onClusterClick?: (clusterIndex: number) => void
  opacity?: number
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
// High detail instanced spheres — always rendered, LOD disabled
function HighDetailChunk({ chunk, onPointClick, opacity = 1.0 }: { chunk: Chunk; onPointClick?: (index: number) => void; opacity?: number }) {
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
    // instanceColor is guaranteed to exist after setColorAt calls above
    meshRef.current.instanceColor!.needsUpdate = true
  }, [chunk, tempObject, tempColor])

  return (
    <instancedMesh
      ref={meshRef}
      args={[undefined, undefined, chunk.count]}
      frustumCulled={false}
      onClick={(e) => {
        if (onPointClick && e.instanceId !== undefined) {
          e.stopPropagation()
          onPointClick(chunk.indices[e.instanceId])
        }
      }}
    >
      {/* 8 segments → smoother sphere, less hexagonal. 6 was visibly low-poly. */}
      <sphereGeometry args={[0.04, 8, 8]} />
      {/* White base color so instance colors (set via setColorAt) show correctly.
          vertexColors=true is wrong here: sphereGeometry has no vertex colors,
          and it conflicts with InstancedMesh instanceColor, causing black. */}
      <meshBasicMaterial color="#ffffff" transparent opacity={opacity} />
    </instancedMesh>
  )
}

// Cluster node with label for far LOD
function ClusterNode({
  position,
  label,
  color,
  radius = 0.5,
  onClick,
}: {
  position: THREE.Vector3
  label: string
  color: THREE.Color
  radius?: number
  onClick?: () => void
}) {
  const hexColor = `#${color.getHexString()}`
  return (
    <group position={position}>
      <mesh
        onClick={onClick ? (e) => { e.stopPropagation(); onClick() } : undefined}
        onPointerOver={onClick ? () => { document.body.style.cursor = 'pointer' } : undefined}
        onPointerOut={onClick ? () => { document.body.style.cursor = 'auto' } : undefined}
      >
        <sphereGeometry args={[radius, 16, 16]} />
        <meshStandardMaterial color={color} emissive={color} emissiveIntensity={0.4} transparent opacity={0.85} />
      </mesh>
      <Html position={[0, radius + 0.3, 0]} center>
        <div style={{
          background: 'rgba(8,12,20,0.92)',
          color: '#dff0ff',
          padding: '3px 9px',
          borderRadius: '5px',
          fontSize: '13px',
          fontWeight: 600,
          fontFamily: '"ui-monospace", "Consolas", monospace',
          whiteSpace: 'nowrap',
          pointerEvents: 'none',
          borderLeft: `3px solid ${hexColor}`,
          boxShadow: '0 2px 6px rgba(0,0,0,0.7)',
          letterSpacing: '0.02em',
        }}>
          {label}
        </div>
      </Html>
    </group>
  )
}

export function ChunkedLODPointCloud({
  positions,
  colors,
  count,
  chunkSize = 500,
  clusterData,
  onPointClick,
  onClusterClick,
  opacity = 1.0,
}: ChunkedLODPointCloudProps) {
  // Create chunks once when data changes
  const chunks = useMemo(() =>
    createChunks(positions, colors, count, chunkSize),
    [positions, colors, count, chunkSize]
  )

  if (count === 0) return null

  // Always render instanced spheres — LOD disabled per thesis requirements
  return (
    <group>
      {chunks.map((chunk, idx) => (
        <HighDetailChunk
          key={idx}
          chunk={chunk}
          onPointClick={onPointClick}
          opacity={opacity}
        />
      ))}
    </group>
  )
}
