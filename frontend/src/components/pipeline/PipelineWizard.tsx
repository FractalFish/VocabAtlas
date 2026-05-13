import React from 'react'
import '../PipelineWizard.css'
import { useStore, type PipelineStepStatus } from '../../hooks/useStore'
import { Step1_ModelLoad } from './Step1_ModelLoad'
import { Step2_EmbeddingSpace } from './Step2_EmbeddingSpace'
import { Step3_Projection } from './Step3_Projection'
import { Step4_Clustering } from './Step4_Clustering'

const STEPS = [
  { id: 0, title: 'Model', description: 'Load model weights' },
  { id: 1, title: 'Embeddings', description: 'Extract vocabulary embeddings' },
  { id: 2, title: 'Projection', description: 'Dimensionality reduction' },
  { id: 3, title: 'Clusters', description: 'HDBSCAN clustering' },
] as const

function StatusIcon({ status, stepId }: { status: PipelineStepStatus; stepId: number }) {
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

export function PipelineWizard() {
  const pipeline = useStore((s) => s.pipeline)
  const setPipelineCurrentStep = useStore((s) => s.setPipelineCurrentStep)
  const currentStep = pipeline.currentStep

  const handleStepClick = (stepId: number) => {
    const prevStatus = stepId > 0 ? pipeline.steps[stepId - 1].status : 'complete'
    if (stepId === 0 || prevStatus === 'complete' || stepId === currentStep) {
      setPipelineCurrentStep(stepId)
    }
  }

  return (
    <div className="pipeline-wizard">
      <div className="pipeline-steps">
        {STEPS.map((step, idx) => (
          <React.Fragment key={step.id}>
            <button
              className={`step-indicator ${pipeline.steps[step.id].status} ${currentStep === step.id ? 'active' : ''}`}
              onClick={() => handleStepClick(step.id)}
              type="button"
              aria-current={currentStep === step.id ? 'step' : undefined}
            >
              <div className="step-marker">
                <StatusIcon status={pipeline.steps[step.id].status} stepId={step.id} />
              </div>
              <div className="step-info">
                <span className="step-title">{step.title}</span>
                <span className="step-description">{step.description}</span>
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
        ))}
      </div>

      <div className="pipeline-step-content">
        {currentStep === 0 && <Step1_ModelLoad />}
        {currentStep === 1 && <Step2_EmbeddingSpace />}
        {currentStep === 2 && <Step3_Projection />}
        {currentStep === 3 && <Step4_Clustering />}
      </div>
    </div>
  )
}
