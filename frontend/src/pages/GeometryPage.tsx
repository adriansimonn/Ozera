import { AlertCircle } from 'lucide-react'
import { NavBar } from '../components/common/NavBar'
import { ConceptPanel } from '../components/geometry/ConceptPanel'
import { GeometryViewTabs, GeometryViews } from '../components/geometry/GeometryViews'
import { GeometryRunSettings } from '../components/geometry/RunSettings'
import { LabKitStyles } from '../components/lab/chartKit'
import { LabPageStyles } from '../components/lab/LabPageStyles'
import { ModelPicker } from '../components/lab/ModelPicker'
import { RunStage } from '../components/runs/RunGone'
import { RunList } from '../components/runs/RunList'
import { useGeometryLab } from '../hooks/useGeometryLab'

interface GeometryPageProps {
  onShowPurchaseCredits?: () => void
}

export default function DefaultGeometryPage({ onShowPurchaseCredits }: GeometryPageProps) {
  const lab = useGeometryLab(onShowPurchaseCredits)
  return (
    <div className="geometry-lab lab-kit lab-page oz-page">
      <NavBar />
      <h1 className="sr-only">Geometry Lab</h1>

      <div className="oz-page__body">
        <div className="oz-side">
          <div className="oz-scroll">
            <section className="oz-section">
              <h2 className="oz-title">View</h2>
              <GeometryViewTabs lab={lab} />
            </section>
            {lab.error && (
              <div className="pl-error oz-note oz-note--error" role="alert">
                <AlertCircle aria-hidden="true" />
                <span>{lab.error}</span>
                <button type="button" className="oz-link" onClick={() => lab.setError(null)}>
                  Dismiss
                </button>
              </div>
            )}
            <section className="oz-section">
              <h2 className="oz-title">Model</h2>
              <ModelPicker lab={lab} disabled={lab.running} assist="geometry.model" />
            </section>
            <section className="oz-section">
              <h2 className="oz-title">Concept</h2>
              <ConceptPanel lab={lab} disabled={lab.running} />
            </section>
            <section className="oz-section">
              <h2 className="oz-title">Run</h2>
              <GeometryRunSettings lab={lab} />
            </section>
            <section className="oz-section">
              <h2 className="oz-title">Runs</h2>
              <RunList page="geometry" param={lab.stored} assist="geometry.run" />
            </section>
          </div>
        </div>

        <div className="oz-main">
          <div className="oz-scroll">
            <RunStage param={lab.stored}>
              <GeometryViews lab={lab} />
            </RunStage>
          </div>
        </div>
      </div>

      <LabKitStyles />
      <LabPageStyles />
    </div>
  )
}
