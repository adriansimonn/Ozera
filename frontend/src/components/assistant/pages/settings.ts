/**
 * The Settings page's assistant bridge: the UI preferences the assistant may set (the theme and
 * the landing page, saved as the page's own controls save them) and where credits are bought.
 */

import type { BridgeParts } from '../../../hooks/useAssistantPage'
import { asString, type ControlSpec, type Fields } from './common'

export const SETTINGS_CONTROLS: ControlSpec[] = [
  { id: 'theme' },
  { id: 'default_page' },
  { id: 'add_credits_button' },
]

const THEMES = ['dark', 'light', 'system']

export type SettingsTab = 'account' | 'credits' | 'transactions' | 'storage' | 'ui'

export interface SettingsBridgeArgs {
  tab: SettingsTab
  setTab: (tab: SettingsTab) => void
  theme: string
  setTheme: (theme: string) => void
  /** The landing page's path (/generate) */
  landing: string
  setLanding: (path: string) => void
  pages: string[]
  balance: number | null
  lowBalanceAlert: number | null
}

export function settingsBridge(a: SettingsBridgeArgs): BridgeParts {
  return {
    controls: SETTINGS_CONTROLS.map((c) => c.id),
    tools: [],
    snapshot: () => ({
      page: 'settings',
      tab: a.tab,
      theme: a.theme,
      default_page: a.landing.replace(/^\//, ''),
      balance_usd: a.balance,
      low_balance_alert_usd: a.lowBalanceAlert,
    }),
    apply: (fields: Fields) => {
      const theme = asString(fields.theme)
      const page = asString(fields.default_page)
      if (theme && THEMES.includes(theme)) a.setTheme(theme)
      if (page && a.pages.includes(`/${page}`)) a.setLanding(`/${page}`)
      if (theme || page) a.setTab('ui')
    },
  }
}
