import { useEffect, useMemo, useRef, useState } from 'react'
import { useFrame, useThree } from '@react-three/fiber'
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
  cameraPosition,
  onPointClick,
}: {
  chunk: Chunk
  lodDistances: [number, number, number, number]
  cameraPosition: THREE.Vector3
  onPointClick?: (index: number) => void
}) {
  const distance = cameraPosition.distanceTo(chunk.centroid)
  
  // Determine LOD level based on distance
  // lodDistances = [d0, d1, d2, d3] defines 4 levels:
  // 0 = high detail (distance < d1), 1 = medium (d1 <= distance < d2), 
  // 2 = low (d2 <= distance < d3), 3 = minimal (distance >= d3)
  let lodLevel: number
  if (distance < lodDistances[1]) {
    lodLevel = 0  // High detail
  } else if (distance < lodDistances[2]) {
    lodLevel = 1  // Medium
  } else if (distance < lodDistances[3]) {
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
  
  // High detail: instanced spheres for ALL LOD-0 chunks (removed chunk.count < 1000 guard
  // that was causing large nearby chunks to render as flat squares instead of spheres)
  if (lodLevel === 0) {
    return <HighDetailChunk chunk={chunk} onPointClick={onPointClick} />
  }
  
  // All other levels: circular points (not squares) with varying sizes
  const pointSize = lodLevel === 1 ? 0.05 : lodLevel === 2 ? 0.03 : 0.015
  const opacity = lodLevel === 3 ? 0.3 : lodLevel === 2 ? 0.5 : 0.7
  
  return (
    <CircularPoints geometry={geometry} size={pointSize} opacity={opacity} />
  )
}

// High detail instanced spheres for nearby chunks
function HighDetailChunk({ chunk, onPointClick }: { chunk: Chunk; onPointClick?: (index: number) => void }) {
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
    <instancedMesh
      ref={meshRef}
      args={[undefined, undefined, chunk.count]}
      onClick={(e) => {
        if (onPointClick && e.instanceId !== undefined) {
          e.stopPropagation()
          onPointClick(chunk.indices[e.instanceId])
        }
      }}
    >
      <sphereGeometry args={[0.04, 6, 6]} />
      <meshBasicMaterial vertexColors />
    </instancedMesh>
  )
}

// Circular point texture — prevents square artifacts from pointsMaterial.
// Created once and reused across all point clouds.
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

function CircularPoints({
  geometry,
  size,
  opacity,
}: {
  geometry: THREE.BufferGeometry
  size: number
  opacity: number
}) {
  return (
    <points geometry={geometry}>
      <pointsMaterial
        size={size}
        vertexColors
        sizeAttenuation
        transparent
        opacity={opacity}
        map={circleTexture}
        alphaTest={0.5}
        depthWrite={false}
      />
    </points>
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
  lodDistances = [0, 10, 25, 50],  // 4 boundaries for 4 LOD levels
  clusterThreshold = 80,
  clusterData,
  onPointClick,
  onClusterClick,
}: ChunkedLODPointCloudProps) {
  const { camera } = useThree()
  const [cameraPosition, setCameraPosition] = useState(() => camera.position.clone())
  const [showClusters, setShowClusters] = useState(false)
  const frameCountRef = useRef(0)
  
  // Compute overall centroid of all points
  const overallCentroid = useMemo(() => {
    if (count === 0) return new THREE.Vector3()
    let sumX = 0, sumY = 0, sumZ = 0
    for (let i = 0; i < count; i++) {
      sumX += positions[i * 3]
      sumY += positions[i * 3 + 1]
      sumZ += positions[i * 3 + 2]
    }
    return new THREE.Vector3(sumX / count, sumY / count, sumZ / count)
  }, [positions, count])
  
  // Parse cluster data — compute proportional radii from sizes
  const clusterNodes = useMemo(() => {
    if (!clusterData) return []
    const { centroids, labels, colors: clusterColors, sizes } = clusterData
    const numClusters = labels.length

    // Compute median cluster size for normalisation
    let median = 1
    if (sizes && sizes.length > 0) {
      const sorted = Array.from(sizes).sort((a, b) => a - b)
      median = sorted[Math.floor(sorted.length / 2)] || 1
    }

    const BASE_RADIUS = 1.0
    const nodes: { position: THREE.Vector3; label: string; color: THREE.Color; radius: number }[] = []
    for (let i = 0; i < numClusters; i++) {
      const rawSize = sizes ? sizes[i] : median
      const radius = Math.max(0.4, Math.min(2.5, BASE_RADIUS * Math.sqrt(rawSize / median)))
      nodes.push({
        position: new THREE.Vector3(
          centroids[i * 3],
          centroids[i * 3 + 1],
          centroids[i * 3 + 2]
        ),
        label: labels[i],
        color: new THREE.Color(
          clusterColors[i * 3],
          clusterColors[i * 3 + 1],
          clusterColors[i * 3 + 2]
        ),
        radius,
      })
    }
    return nodes
  }, [clusterData])
  
  // Create chunks once when data changes
  const chunks = useMemo(() => 
    createChunks(positions, colors, count, chunkSize),
    [positions, colors, count, chunkSize]
  )
  
  // Update camera position and cluster visibility
  useFrame(() => {
    frameCountRef.current++
    if (frameCountRef.current % 10 === 0) {  // Update every 10 frames (~6 FPS LOD updates)
      const dist = camera.position.distanceTo(cameraPosition)
      if (dist > 2) {  // Only update if camera moved significantly
        setCameraPosition(camera.position.clone())
      }
    }
    // Update cluster visibility based on camera distance to overall centroid
    const distanceToCentroid = camera.position.distanceTo(overallCentroid)
    const shouldShowClusters = clusterData ? distanceToCentroid > clusterThreshold : false
    if (shouldShowClusters !== showClusters) {
      setShowClusters(shouldShowClusters)
    }
  })
  
  if (count === 0) return null
  
  // Render cluster nodes when zoomed out
  if (showClusters && clusterNodes.length > 0) {
    return (
      <group>
        {clusterNodes.map((node, idx) => (
          <ClusterNode
            key={idx}
            position={node.position}
            label={node.label}
            color={node.color}
            radius={node.radius}
            onClick={onClusterClick ? () => onClusterClick(idx) : undefined}
          />
        ))}
      </group>
    )
  }
  
  // Otherwise render chunked LOD points
  return (
    <group>
      {chunks.map((chunk, idx) => (
        <ChunkLOD
          key={idx}
          chunk={chunk}
          lodDistances={lodDistances}
          cameraPosition={cameraPosition}
          onPointClick={onPointClick}
        />
      ))}
    </group>
  )
}
