/** Shared colour and token-display utilities. */

/** Distinct palette for vocabulary clusters. Colors are assigned by size rank (largest first). */
export const CLUSTER_PALETTE = [
  '#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6',
  '#1abc9c', '#e67e22', '#16a085', '#8e44ad', '#c0392b',
  '#27ae60', '#2980b9', '#d35400', '#636e72', '#f1c40f',
  '#6c5ce7', '#fd79a8', '#00b894', '#e17055', '#0984e3',
]

/** CSS color for a cluster ID, consistent with the 3D visualization (size-rank based). */
export function getClusterPaletteColor(
  clusterId: number,
  allClusters: { id: number; size: number }[],
): string {
  const sorted = [...allClusters].sort((a, b) => b.size - a.size)
  const rankMap = new Map<number, number>(sorted.map((c, i) => [c.id, i]))
  const rank = rankMap.get(clusterId) ?? -1
  return rank === -1 ? '#4a5568' : CLUSTER_PALETTE[rank % CLUSTER_PALETTE.length]
}

/**
 * Decode token text for display. Handles both BPE sentinel characters
 * (HuggingFace Ġ/Ċ/ĉ) and literal whitespace (SentencePiece / llama.cpp
 * tokens that contain real spaces or newlines — otherwise invisible in the UI).
 */
export function formatTokenText(text: string): string {
  return text
    .replace(/Ġ/g, '▁') // HF BPE leading-space sentinel
    .replace(/Ċ/g, '↵') // HF BPE newline sentinel
    .replace(/ĉ/g, '⇥') // HF BPE tab sentinel
    .replace(/ /g, '▁') // literal space (SentencePiece / llama.cpp)
    .replace(/\n/g, '↵') // literal newline
}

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
