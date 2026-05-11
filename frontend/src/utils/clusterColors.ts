/** Shared colour utilities for cluster and supersense display. */

const GOLDEN = 0.618033988749895

/** Deterministic hue (0–360) for a cluster id, using golden-ratio spacing. */
export function clusterHue(clusterId: number): number {
  return Math.round(((clusterId * GOLDEN) % 1.0) * 360)
}

/** CSS colour string for a cluster id. */
export function clusterCSSColor(clusterId: number): string {
  return `hsl(${clusterHue(clusterId)}, 65%, 55%)`
}

/** Deterministic hue for a WordNet supersense label string. */
export function supersenseHue(name: string): number {
  let h = 0
  for (let i = 0; i < name.length; i++) h = (Math.imul(h, 31) + name.charCodeAt(i)) | 0
  return Math.abs(h) % 360
}

/** CSS colour string for a supersense label. */
export function supersenseCSSColor(name: string | null): string {
  if (!name) return '#555'
  return `hsl(${supersenseHue(name)}, 60%, 55%)`
}
