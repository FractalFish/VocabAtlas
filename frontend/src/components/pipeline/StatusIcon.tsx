import type { PipelineStepStatus } from '../../hooks/useStore'

export interface StatusIconProps {
  status: PipelineStepStatus
  stepId: number
}

/**
 * Renders a status marker for a pipeline step indicator.
 *
 * - complete → green checkmark SVG
 * - error → red X SVG
 * - pending/active → step number (1-based)
 *
 * Extracted from PipelineWizard.tsx for reuse.
 */
export function StatusIcon({ status, stepId }: StatusIconProps) {
  if (status === 'complete') {
    return (
      <svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
        <path d="M3 8l3.5 3.5L13 5" />
      </svg>
    )
  }
  if (status === 'error') {
    return (
      <svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
        <line x1="4" y1="4" x2="12" y2="12" />
        <line x1="12" y1="4" x2="4" y2="12" />
      </svg>
    )
  }
  return <span>{stepId + 1}</span>
}
