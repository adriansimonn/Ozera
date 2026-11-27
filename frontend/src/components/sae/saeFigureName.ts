/** An SAE's name in an exported figure: in its title, and in its file name. */

import type { ExternalSAEInfo } from '../../api/client'
import type { SAESelection } from './SAESelector'

export interface SaeFigureName {
  /** "Ozera nano SAE · layer 3 residual", or an external SAE's name and the model it reads */
  title: string
  /** "nano-L3", "nano-L3-mlp", or an external SAE's id */
  file: string
}

export function saeFigureName(selection: SAESelection | null, externals: ExternalSAEInfo[] = []): SaeFigureName | null {
  if (!selection) return null
  if (selection.externalId) {
    const info = externals.find((s) => s.id === selection.externalId)
    const name = info?.display_name || selection.externalId
    const model = info?.base_model
    return { title: model && !name.includes(model) ? `${name} · ${model}` : name, file: selection.externalId }
  }
  const mlp = selection.activationType === 'mlp_output'
  return {
    title: `Ozera ${selection.model} SAE · layer ${selection.layer} ${mlp ? 'MLP output' : 'residual'}`,
    file: `${selection.model}-L${selection.layer}${mlp ? '-mlp' : ''}`,
  }
}
