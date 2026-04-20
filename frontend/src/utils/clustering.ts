/**
 * Simple DBSCAN clustering for 3D points.
 * Based on sklearn's DBSCAN algorithm.
 */

interface Point {
  x: number
  y: number
  z: number
}

export interface ClusterResult {
  labels: number[]  // cluster label for each point (-1 for noise)
  centroids: Point[]  // centroid of each cluster (excluding noise)
  clusterPoints: number[][]  // indices of points in each cluster
}

/**
 * Euclidean distance between two points
 */
function distance(a: Point, b: Point): number {
  const dx = a.x - b.x
  const dy = a.y - b.y
  const dz = a.z - b.z
  return Math.sqrt(dx * dx + dy * dy + dz * dz)
}

/**
 * DBSCAN clustering algorithm.
 * @param points Array of 3D points
 * @param eps Maximum distance between points to be considered neighbors
 * @param minSamples Minimum number of points to form a cluster
 * @returns Cluster labels (-1 for noise)
 */
export function dbscan(points: Point[], eps: number, minSamples: number): number[] {
  const n = points.length
  const labels = new Array(n).fill(-1)  // -1 = noise/unvisited
  const visited = new Array(n).fill(false)
  
  let clusterId = 0
  
  for (let i = 0; i < n; i++) {
    if (visited[i]) continue
    
    visited[i] = true
    const neighbors = regionQuery(points, i, eps)
    
    if (neighbors.length < minSamples) {
      labels[i] = -1  // noise
    } else {
      expandCluster(points, labels, visited, i, neighbors, clusterId, eps, minSamples)
      clusterId++
    }
  }
  
  return labels
}

function regionQuery(points: Point[], pointIndex: number, eps: number): number[] {
  const neighbors: number[] = []
  const p = points[pointIndex]
  
  for (let i = 0; i < points.length; i++) {
    if (distance(p, points[i]) <= eps) {
      neighbors.push(i)
    }
  }
  
  return neighbors
}

function expandCluster(
  points: Point[],
  labels: number[],
  visited: boolean[],
  pointIndex: number,
  neighbors: number[],
  clusterId: number,
  eps: number,
  minSamples: number
): void {
  labels[pointIndex] = clusterId
  
  let i = 0
  while (i < neighbors.length) {
    const neighborIndex = neighbors[i]
    
    if (!visited[neighborIndex]) {
      visited[neighborIndex] = true
      const newNeighbors = regionQuery(points, neighborIndex, eps)
      
      if (newNeighbors.length >= minSamples) {
        // Merge new neighbors into neighbors array
        for (const nn of newNeighbors) {
          if (!neighbors.includes(nn)) {
            neighbors.push(nn)
          }
        }
      }
    }
    
    if (labels[neighborIndex] === -1) {
      labels[neighborIndex] = clusterId
    }
    
    i++
  }
}



/**
 * Compute centroids given points and labels.
 */
export function computeCentroids(points: Point[], labels: number[]): Point[] {
  const clusterMap = new Map<number, Point[]>()
  
  for (let i = 0; i < labels.length; i++) {
    const label = labels[i]
    if (label === -1) continue
    
    if (!clusterMap.has(label)) {
      clusterMap.set(label, [])
    }
    clusterMap.get(label)!.push(points[i])
  }
  
  const centroids: Point[] = []
  const sortedIds = Array.from(clusterMap.keys()).sort((a, b) => a - b)
  
  for (const clusterId of sortedIds) {
    const clusterPoints = clusterMap.get(clusterId)!
    let sumX = 0, sumY = 0, sumZ = 0
    for (const p of clusterPoints) {
      sumX += p.x
      sumY += p.y
      sumZ += p.z
    }
    const n = clusterPoints.length
    centroids.push({
      x: sumX / n,
      y: sumY / n,
      z: sumZ / n,
    })
  }
  
  return centroids
}

/**
 * Convert Float32Array positions to Point array.
 */
export function positionsToPoints(positions: Float32Array, count: number): Point[] {
  const points: Point[] = []
  for (let i = 0; i < count; i++) {
    points.push({
      x: positions[i * 3],
      y: positions[i * 3 + 1],
      z: positions[i * 3 + 2],
    })
  }
  return points
}

/**
 * Compute optimal epsilon based on data scale.
 */
export function computeEpsilon(points: Point[]): number {
  // Compute average distance to 5th nearest neighbor as heuristic
  const k = 5
  const distances: number[] = []
  
  for (let i = 0; i < Math.min(points.length, 100); i++) {  // sample 100 points
    const dists: number[] = []
    for (let j = 0; j < points.length; j++) {
      if (i === j) continue
      dists.push(distance(points[i], points[j]))
    }
    dists.sort((a, b) => a - b)
    if (dists.length >= k) {
      distances.push(dists[k - 1])
    }
  }
  
  if (distances.length === 0) return 0.5
  
  distances.sort((a, b) => a - b)
  const median = distances[Math.floor(distances.length / 2)]
  return median * 1.5  // scale factor
}