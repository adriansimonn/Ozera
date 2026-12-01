/**
 * Each public path's search metadata. Read by the build (seo/plugin.ts) to write that path's HTML,
 * and by the app (hooks/useRouteMeta.ts) to keep the document head in step on client-side navigation.
 * Browser-safe and small: it ships in the app bundle.
 */

export const SITE_URL = 'https://www.ozera.app'
export const SITE_NAME = 'Ozera'
/** The <title> of every page, also og:title and twitter:title */
export const SITE_TITLE = 'Ozera - LLM Interpretability Tool'

export interface SeoPage {
  /** The route as the router has it: '/', '/generate', ... (no trailing slash) */
  path: string
  /** The page's descriptive name, for its structured data (the <title> is SITE_TITLE everywhere) */
  name: string
  /** <meta name="description">, also og:description and twitter:description */
  description: string
  /** false: served with noindex,follow and left out of the sitemap */
  index: boolean
}

// Names lead with the page's name as the nav has it; descriptions are 140-160 characters
export const SEO_PAGES: SeoPage[] = [
  {
    path: '/',
    name: 'Ozera: No-Code Mechanistic Interpretability for LLMs',
    description:
      'Ozera is a web workbench for mechanistic interpretability of language models: logit lens, activation patching, circuit tracing, SAEs and probes, with no code.',
    index: true,
  },
  {
    path: '/generate',
    name: 'Generate – Logit Lens and Attention Heatmaps | Ozera',
    description:
      'Generate text with Ozera, SmolLM, Gemma 3 or Qwen3 models and inspect every token: top predictions, attention heatmaps, logit lens and logit attribution.',
    index: true,
  },
  {
    path: '/attribution',
    name: 'Attribution – Attribution and Activation Patching | Ozera',
    description:
      'Find the attention heads and layers behind a model behaviour with attribution patching over clean and corrupted prompt pairs, checked by activation patching.',
    index: true,
  },
  {
    path: '/circuits',
    name: 'Circuit Tracing – Transcoder Attribution Graphs | Ozera',
    description:
      'Trace how Gemma 3 270M or 1B predicts its next word as an attribution graph of Gemma Scope 2 transcoder features, then ablate or scale nodes against controls.',
    index: true,
  },
  {
    path: '/sae',
    name: 'SAE Analysis – Sparse Autoencoder Features | Ozera',
    description:
      'See which sparse autoencoder features fire on each token, browse feature atlases, load Gemma Scope 2 or EleutherAI SAEs, and score autointerp explanations.',
    index: true,
  },
  {
    path: '/probes',
    name: 'Probe Lab – Linear Probes, Steering and Ablation | Ozera',
    description:
      'Fit linear probes at every layer with shuffled-label controls, then score text, test generalization, steer along the probe direction and ablate it.',
    index: true,
  },
  {
    path: '/geometry',
    name: 'Geometry Lab – Concept Shapes in the Residual Stream | Ozera',
    description:
      "Test whether a concept such as days, months or numbers lies on a circle, a line or clusters in a model's residual stream, then steer the model along that shape.",
    index: true,
  },
  {
    path: '/diff',
    name: 'Model Diff – Compare Base and Instruct Models | Ozera',
    description:
      'Compare a base model with its instruct sibling on the same tokens: per-layer distance, linear CKA, Procrustes and KL, then difference directions and patching.',
    index: true,
  },
  {
    path: '/training',
    name: 'Custom Models – Train a Transformer on Your Text | Ozera',
    description:
      'Train an Ozera-Nano or Ozera-Mini transformer from scratch on your own text or a corpus such as TinyStories or WikiText-103 on a cloud GPU, or upload weights.',
    index: true,
  },
  {
    path: '/auth',
    name: 'Sign in | Ozera',
    description:
      'Sign in to Ozera or create a free account to run interpretability experiments on language models. Runs are paid from prepaid credits, each price shown first.',
    index: false,
  },
  {
    path: '/settings',
    name: 'Settings – Account, Credits and Preferences | Ozera',
    description:
      'Manage your Ozera account: display name and password, credit balance and purchases, a low-balance alert, a dark, light or system theme and the landing page.',
    index: false,
  },
]

/** Metadata for any path not listed above (the app redirects those to "/"): never indexed */
export const SHELL_PAGE: SeoPage = { path: '', name: SEO_PAGES[0].name, description: SEO_PAGES[0].description, index: false }

/** The listed page for a pathname, ignoring a trailing slash; undefined when it isn't listed. */
export function seoPageFor(pathname: string): SeoPage | undefined {
  const path = pathname.length > 1 ? pathname.replace(/\/+$/, '') : pathname
  return SEO_PAGES.find((page) => page.path === path)
}

/** The absolute URL of a path on the canonical origin. */
export function absoluteUrl(path: string): string {
  return path === '/' ? `${SITE_URL}/` : `${SITE_URL}${path}`
}
