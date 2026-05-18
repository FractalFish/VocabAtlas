import React from 'react'
import '../ControlPanel.css'
import { useStore } from '../../hooks/useStore'
import { StatusIcon } from './StatusIcon'
import { Step1_ModelLoad } from './Step1_ModelLoad'
import { Step2_EmbeddingSpace } from './Step2_EmbeddingSpace'

const Step3_Projection = React.lazy(() =>
  import('./Step3_Projection').then((m) => ({ default: m.Step3_Projection }))
)
const Step4_Clustering = React.lazy(() =>
  import('./Step4_Clustering').then((m) => ({ default: m.Step4_Clustering }))
)

const STEPS = [
  { id: 0, title: 'Model', description: 'Load model weights' },
  { id: 1, title: 'Embeddings', description: 'Extract vocabulary embeddings' },
  { id: 2, title: 'Projection', description: 'Dimensionality reduction' },
  { id: 3, title: 'Clusters', description: 'HDBSCAN clustering' },
] as const

function getStepSummary(stepId: number, config: Record<string, unknown>): string | null {
  switch (stepId) {
    case 0: {
      const name = config.modelName as string | undefined
      if (!name) return null
      return name.includes('/') ? name.split('/').pop()! : name
    }
    case 1:
      return (config.embeddingSpace as string | undefined) ?? null
    case 2:
      return (config.projectionMethod as string | undefined)?.toUpperCase() ?? null
    case 3: {
      const m = config.clusteringMethod as string | undefined
      if (!m) return null
      return m === 'none' ? 'None / skip' : m.toUpperCase()
    }
    default:
      return null
  }
}

/** Component registry — maps step index → component, no hardcoded conditionals. */
const STEP_COMPONENTS: Record<number, React.ComponentType> = {
  0: Step1_ModelLoad,
  1: Step2_EmbeddingSpace,
  2: Step3_Projection,
  3: Step4_Clustering,
}

export function PipelineWizard() {
  const pipeline = useStore((s) => s.pipeline)
  const setPipelineCurrentStep = useStore((s) => s.setPipelineCurrentStep)
  const currentStep = pipeline.currentStep

  const handleStepClick = (stepId: number) => {
    if (stepId === 0 || stepId === currentStep) {
      setPipelineCurrentStep(stepId)
      return
    }
    const prevStatus = pipeline.steps[stepId - 1].status
    if (prevStatus === 'complete' || prevStatus === 'error') {
      setPipelineCurrentStep(stepId)
    }
  }

  const ActiveStepComponent = STEP_COMPONENTS[currentStep]

  return (
    <div className="pipeline-wizard">
      <div className="pipeline-steps">
        {STEPS.map((step, idx) => {
          const isReachable = step.id === 0
            || pipeline.steps[step.id - 1].status === 'complete'
            || pipeline.steps[step.id - 1].status === 'error'
            || step.id === currentStep

          return (
          <React.Fragment key={step.id}>
            <button
              className={`step-indicator ${pipeline.steps[step.id].status} ${currentStep === step.id ? 'active' : ''}`}
              onClick={() => handleStepClick(step.id)}
              type="button"
              aria-current={currentStep === step.id ? 'step' : undefined}
              aria-disabled={!isReachable}
            >
              <div className="step-marker">
                <StatusIcon status={pipeline.steps[step.id].status} stepId={step.id} />
              </div>
              <div className="step-info">
                <span className="step-title">{step.title}</span>
                {pipeline.steps[step.id].status === 'complete'
                  ? <span className="step-summary">{getStepSummary(step.id, pipeline.steps[step.id].config) ?? step.description}</span>
                  : <span className="step-description">{step.description}</span>
                }
              </div>
            </button>
            {idx < STEPS.length - 1 && (
              <div
                className={`step-connector ${
                  pipeline.steps[step.id].status === 'complete' ? 'complete' : ''
                }`}
              />
            )}
          </React.Fragment>
          )
        })}
      </div>

      <div className="pipeline-step-content">
        <React.Suspense fallback={<div>Loading...</div>}>
          {ActiveStepComponent ? <ActiveStepComponent /> : null}
        </React.Suspense>
      </div>
    </div>
  )
}
