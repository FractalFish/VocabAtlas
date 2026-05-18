import { useStore, type PipelineStepStatus, type PipelineStepConfig } from './useStore'

/**
 * Abstract hook for managing a single pipeline step.
 *
 * Encapsulates reading step state and dispatching actions so that
 * step components don't need to import the store directly or know
 * their own step index at every call site.
 *
 * @param stepIndex - The 0-based step index in the pipeline
 * @returns { config, status, updateConfig, activate, complete, fail }
 */
export function usePipelineStep(stepIndex: number) {
  const step = useStore((s) => s.pipeline.steps[stepIndex])
  const setPipelineStepConfig = useStore((s) => s.setPipelineStepConfig)
  const setPipelineStepStatus = useStore((s) => s.setPipelineStepStatus)
  const completePipelineStep = useStore((s) => s.completePipelineStep)

  return {
    /** Current config for this step (merged from all prior setPipelineStepConfig calls) */
    config: step.config as PipelineStepConfig,
    /** Current status: pending | active | complete | error */
    status: step.status as PipelineStepStatus,

    /** Merge partial config into this step's persistent config */
    updateConfig: (partial: Partial<PipelineStepConfig>): void => {
      setPipelineStepConfig(stepIndex, partial)
    },

    /** Mark step as in-progress */
    activate: (): void => {
      setPipelineStepStatus(stepIndex, 'active')
    },

    /** Mark step as complete and auto-advance to next step */
    complete: (): void => {
      completePipelineStep(stepIndex)
    },

    /** Mark step as failed */
    fail: (): void => {
      setPipelineStepStatus(stepIndex, 'error')
    },
  } as const
}
