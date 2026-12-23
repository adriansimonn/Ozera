/**
 * Build-time only (imported by seo/plugin.ts, never by the app): what crawlers that don't run
 * JavaScript read on each page, and each page's structured data.
 *
 * Every fact here comes from the code (backend/core, backend/services/credit_service.py,
 * backend/core/assistant/guide.md). public/llms.txt and public/llms-full.txt restate it and
 * must agree with it: change them together.
 */

import { SEO_PAGES, SITE_NAME, SITE_URL, absoluteUrl, seoPageFor } from '../src/seo/pages'

const GITHUB_URL = 'https://github.com/adriansimonn/Ozera'
// The opaque square logo (180 x 180, black background)
const LOGO_URL = `${SITE_URL}/apple-touch-icon.png`
const LOGO_SIZE = 180

const ORGANIZATION_ID = `${SITE_URL}/#organization`
const WEBSITE_ID = `${SITE_URL}/#website`
const APP_ID = `${SITE_URL}/#app`
const LOGO_ID = `${SITE_URL}/#logo`

// ---------------------------------------------------------------------------------------------
// Content model. Text is plain (escaped when rendered) with two inline forms:
// [label](href) for a link and `code` for code.
// ---------------------------------------------------------------------------------------------

/** A paragraph, a bulleted list, or a table */
type Block = string | { list: string[] } | { table: { head: string[]; rows: string[][] } }

interface Subsection {
  h3: string
  body: Block[]
}

interface Section {
  h2: string
  body?: Block[]
  subsections?: Subsection[]
}

interface PageContent {
  /** The page's name as the nav has it */
  name: string
  h1: string
  /** Under the h1: the first sentence says what the page is in words an answer engine can quote */
  lead: Block[]
  sections: Section[]
  faq: [question: string, answer: string][]
  /** The methods the page is about (structured data) */
  terms: TermKey[]
}

// ---------------------------------------------------------------------------------------------
// The techniques, as short definitions (structured data's DefinedTerms)
// ---------------------------------------------------------------------------------------------

const TERMS = {
  mechanisticInterpretability: {
    name: 'Mechanistic interpretability',
    description:
      'The study of how a neural network computes its outputs, by identifying the internal components, features and circuits that carry out a behaviour.',
  },
  residualStream: {
    name: 'Residual stream',
    description:
      "The running sum of a transformer's embeddings and every layer's attention and MLP outputs, which each layer reads from and writes to.",
  },
  logitLens: {
    name: 'Logit lens',
    description:
      "A technique that decodes the residual stream after each layer with the model's final normalization and unembedding, showing what each layer would predict as the next token.",
  },
  directLogitAttribution: {
    name: 'Direct logit attribution',
    description:
      "A decomposition of a next-token logit into the direct contributions of the embeddings, each attention head and each MLP layer, with the final normalization's scale held fixed.",
  },
  attentionPattern: {
    name: 'Attention pattern',
    description:
      'The weights with which an attention head at each position attends to earlier positions: where the head reads information from.',
  },
  activationPatching: {
    name: 'Activation patching',
    description:
      'A causal intervention that replaces an activation in a run on one prompt with its value from a run on another, typically a clean prompt’s value in a run on a corrupted prompt, and measures how much of the clean behaviour is restored.',
  },
  attributionPatching: {
    name: 'Attribution patching',
    description:
      "A gradient-based, first-order approximation of activation patching that estimates every activation's patching effect at once: (clean activation minus corrupted activation) times the gradient of the metric.",
  },
  ablation: {
    name: 'Ablation',
    description:
      "Removing a component's contribution, by setting its output to zero (zero ablation), to its mean (mean ablation) or to its value on another input (resample ablation), to test whether the model needs it.",
  },
  attributionGraph: {
    name: 'Attribution graph',
    description:
      "A graph of the direct effects between a prompt's tokens, the active features of a replacement model such as transcoders, and an output logit, used to trace how a model reaches one prediction.",
  },
  transcoder: {
    name: 'Transcoder',
    description:
      "A sparse model trained to imitate one layer's MLP: it reads the MLP's input and reconstructs its output from a small number of active features.",
  },
  sparseAutoencoder: {
    name: 'Sparse autoencoder (SAE)',
    description:
      "A model trained to reconstruct a layer's activations as a sparse combination of many learned directions, called features, so that each activation is explained by a few of them.",
  },
  autointerp: {
    name: 'Automated interpretability (autointerp)',
    description:
      "Using a language model to explain what a feature responds to, then scoring the explanation by how well it predicts the feature's activity on held-out text.",
  },
  featureAtlas: {
    name: 'Feature atlas',
    description:
      "A precomputed summary of an SAE's features over a text corpus: each feature's firing frequency, activations and top contexts, and the communities of features that fire together.",
  },
  linearProbe: {
    name: 'Linear probe',
    description:
      "A linear classifier trained on a model's internal activations to test whether a property, such as sentiment or tense, can be read from them.",
  },
  controlTask: {
    name: 'Control task',
    description:
      "A probing baseline: the same probe trained on random labels it can only learn by memorizing its inputs (Hewitt and Liang, 2019, give each word type a random label). Selectivity is accuracy on the real task minus accuracy on the control. Ozera’s control task shuffles the examples’ labels.",
  },
  activationSteering: {
    name: 'Activation steering',
    description:
      "Changing a model's behaviour by adding a vector, such as a probe's direction, to its residual stream while it runs.",
  },
  directionalAblation: {
    name: 'Directional ablation',
    description:
      "Projecting a direction out of a model's activations to test whether the model's predictions, or other probes, depend on it.",
  },
  conceptGeometry: {
    name: 'Concept geometry',
    description:
      "How the values of a concept, such as days, months or numbers, are arranged relative to each other in a model's activation space: on a circle, on a line or in clusters.",
  },
  manifoldSteering: {
    name: 'Manifold steering',
    description:
      "Steering a model by moving its activation along the curved shape a concept's values take, rather than along a straight line between two values.",
  },
  modelDiffing: {
    name: 'Model diffing',
    description:
      'Comparing the internals of two related models, such as a base model and its instruction-tuned version, on the same inputs to find where and how they differ.',
  },
  linearCka: {
    name: 'Linear CKA',
    description:
      'Linear centred kernel alignment: a similarity measure between two sets of activations that is 1 when one is a rotated and uniformly scaled copy of the other.',
  },
  procrustes: {
    name: 'Procrustes R²',
    description: 'The share of one set of activations that the best scaled rotation of another explains (orthogonal Procrustes alignment).',
  },
  klDivergence: {
    name: 'KL divergence',
    description:
      "Kullback-Leibler divergence: how much one probability distribution, such as a model's next-token prediction, differs from another.",
  },
} satisfies Record<string, { name: string; description: string }>

type TermKey = keyof typeof TERMS

// ---------------------------------------------------------------------------------------------
// Shared wording
// ---------------------------------------------------------------------------------------------

const ALL_MODELS =
  'Ozera-Nano and Ozera-Mini; SmolLM2 135M and 360M, SmolLM3 3B, Gemma 3 270M and 1B, and Qwen3 0.6B, 1.7B and 4B, each as a base and an instruct model (an instruct model’s prompts go through its chat template); and your own [custom model](/training)'

const MINIMUM_NOTE = 'the per-request minimum ($0.12 on the L4 GPU tier and $0.10 on the A10G tier, as of November 2026)'

// ---------------------------------------------------------------------------------------------
// The pages
// ---------------------------------------------------------------------------------------------

const HOME: PageContent = {
  name: 'Ozera',
  h1: 'Ozera: Inspect intelligence.',
  lead: [
    'Ozera is a web workbench for mechanistic interpretability research on language models: you run experiments on a model’s internals (activations, attention, attribution, circuits, sparse autoencoder features, probes and concept geometry) from the browser, with no code to write and nothing to install.',
    'It works on Ozera’s own small transformers, on open-weight models from the SmolLM2, SmolLM3, Gemma 3 and Qwen3 families, and on a model you train or upload. Runs go to serverless NVIDIA GPUs and are paid for from prepaid credits, with each run’s price shown before it starts.',
    '[Open Ozera](/generate) or read the source on [GitHub](https://github.com/adriansimonn/Ozera).',
  ],
  sections: [
    {
      h2: 'What is Ozera?',
      body: [
        'Ozera is a hosted interpretability workbench: one web app in which a researcher can take a small language model apart, layer by layer, with the methods of mechanistic interpretability. Each instrument has its own page, controls and charts; the computation runs on cloud GPUs, so there is no environment to set up and no notebook to write.',
        'The methods it implements include the logit lens and direct logit attribution; attribution patching and activation patching; zero, mean and resample ablation; attribution graphs built from transcoders; sparse autoencoder (SAE) analysis with automated interpretability; linear probes with control tasks, steering and directional ablation; concept geometry with shape tests and manifold steering; and model diffing with linear CKA, Procrustes and KL divergence.',
      ],
    },
    {
      h2: 'Seven instruments',
      body: [
        {
          list: [
            '[Generate](/generate): stream a completion, then open it up: top predictions, attention heatmaps, logit lens and logit attribution.',
            '[Attribution](/attribution): find the heads and layers a behaviour runs through, with attribution patching over prompt pairs checked by exact activation patching and ablation.',
            '[Circuit Tracing](/circuits): trace how a model gets to its next word as a graph of transcoder features, then test the graph by intervening on its nodes.',
            '[SAE Analysis](/sae): see which sparse autoencoder features fire on each token, browse an SAE’s features, and read explanations written and scored by Claude.',
            '[Probe Lab](/probes): fit a probe at every layer, check it against its controls, then test whether the model uses it.',
            '[Geometry Lab](/geometry): find the shape a concept takes (a circle, a line, clusters) and steer the model along it.',
            '[Model Diff](/diff): compare a model with its instruct sibling, or with the one you trained: where their layers part, along which directions, and what patching one into the other does.',
          ],
        },
        'Next to them, [Custom Models](/training) trains an Ozera transformer on your own text, or takes uploaded weights.',
      ],
    },
    {
      h2: 'Complementary features',
      subsections: [
        {
          h3: 'Assistant',
          body: [
            'A side panel on every page of the app, powered by Claude. Ask in plain language: it sets up and runs the experiments for you, and explains what comes back. By default it asks for approval before each step, and a chat can be given a hard budget. Ten messages a day on Claude Haiku 5.5 are free; other messages are charged per message.',
          ],
        },
        {
          h3: 'Figure export',
          body: [
            'Charts on the instrument pages export as paper-ready figures in PNG, PDF, SVG or TIFF, at a venue’s exact column or text width and in its typeface and type sizes, with the fonts embedded. There are 25 presets, among them NeurIPS, ICML, ICLR, ACL, CVPR, IEEE, Nature, Science and PNAS, plus slides and posters. Exporting is free.',
          ],
        },
        {
          h3: 'GPUs on demand',
          body: [
            'Nothing to install. Runs go to serverless NVIDIA GPUs that start when you do: L4 and A10G for experiments, and a T4, A10G or A100 for training.',
          ],
        },
        {
          h3: 'Priced up front',
          body: ['Pay with credits, only for what you run. Every run shows its price before it starts, and longer jobs show an estimate first.'],
        },
        {
          h3: 'Runs kept',
          body: ['Every run is kept in your account for 30 days. Save the ones you need.'],
        },
      ],
    },
    {
      h2: 'Supported models',
      body: [
        {
          table: {
            head: ['Model', 'Developer', 'Parameters', 'Layers', 'Attention heads', 'Width'],
            rows: [
              ['Ozera-Nano', 'Ozera', '12.4M', '6', '6', '192'],
              ['Ozera-Mini', 'Ozera', '51.2M', '8', '8', '512'],
              ['SmolLM2 135M', 'Hugging Face', '135M', '30', '9', '576'],
              ['SmolLM2 360M', 'Hugging Face', '360M', '32', '15', '960'],
              ['SmolLM3 3B', 'Hugging Face', '3B', '36', '16', '2048'],
              ['Gemma 3 270M', 'Google DeepMind', '270M', '18', '4', '640'],
              ['Gemma 3 1B', 'Google DeepMind', '1B', '26', '4', '1152'],
              ['Qwen3 0.6B', 'Alibaba', '0.6B', '28', '16', '1024'],
              ['Qwen3 1.7B', 'Alibaba', '1.7B', '28', '16', '2048'],
              ['Qwen3 4B', 'Alibaba', '4B', '36', '32', '2560'],
            ],
          },
        },
        'Each open-weight model is also available as its instruction-tuned (instruct) version, whose prompts go through the model’s chat template. Ozera-Nano and Ozera-Mini were trained from scratch on OpenWebText with the GPT-2 BPE tokenizer (50,257 tokens) and a 512-token context; they write weak text by design and exist to be fully inspectable. Each account can add one custom model: an Ozera-Nano or Ozera-Mini trained on your text, or uploaded weights in the Ozera architecture.',
        'Generate, Attribution, the Probe Lab and the Geometry Lab run on all of these models. Circuit Tracing runs on Gemma 3 270M and 1B (base and instruct), through Gemma Scope 2’s public transcoders. SAE Analysis needs an SAE for the model: built in for Ozera’s models, loaded from HuggingFace or uploaded for the others. Model Diff compares each open-weight base model with its instruct sibling, and Ozera-Nano or Ozera-Mini with a custom model of the same shape.',
      ],
    },
    {
      h2: 'Who Ozera is for',
      body: [
        'Researchers and practitioners in mechanistic interpretability and NLP who want to run an experiment on a model’s internals without setting up GPUs, hooks and plotting code, and people learning the methods, who can try each one on a small model and see the result in the browser.',
      ],
    },
    {
      h2: 'How pricing works',
      body: [
        'Creating an account is free and there is no subscription. Experiments run on GPUs and are paid per run from prepaid credits, bought in US dollars, $5 to $500 at a time (you receive exactly what you pay). New accounts start with a zero balance. Each run’s price is shown next to its button before it starts, and a GPU run that is refused or fails isn’t charged. Longer jobs (training, feature atlases, autointerp jobs and circuit graphs) charge or reserve an estimate when they start: training and autointerp jobs are then charged what they used, and a failed atlas or circuit graph is refunded all but the GPU time it used.',
        'As of November 2026: most runs of ordinary size cost the per-request minimum, which covers a GPU cold start: $0.12 on the L4 tier and $0.10 on the A10G tier (SmolLM3 3B and Qwen3 4B, whose generated tokens cost more); an SAE analysis costs from $0.05; a circuit graph about $0.14 to $0.18 and an intervention on one about $0.14 to $0.15; training is charged per GPU hour ($0.98 on a T4, $1.64 on an A10G, $3.25 on an A100). Reading stored results, the logit lens and logit attribution of a generation, and figure export cost nothing extra.',
      ],
    },
  ],
  faq: [
    [
      'What is Ozera?',
      'Ozera is a hosted web workbench for mechanistic interpretability research on language models. Its seven instruments (Generate, Attribution, Circuit Tracing, SAE Analysis, Probe Lab, Geometry Lab and Model Diff) run experiments on a model’s internals from the browser, with no code to write.',
    ],
    [
      'Do I need to write code or install anything?',
      'No. Every experiment is set up with the page’s controls and runs on cloud GPUs; results are drawn in the browser. An assistant powered by Claude can also set up and run experiments from a plain-language request.',
    ],
    [
      'Which models does Ozera support?',
      'Ozera-Nano (12.4M parameters) and Ozera-Mini (51.2M), trained from scratch by Ozera; SmolLM2 135M and 360M and SmolLM3 3B from Hugging Face; Gemma 3 270M and 1B from Google DeepMind; and Qwen3 0.6B, 1.7B and 4B from Alibaba, each as a base and an instruct model; plus one custom model per account.',
    ],
    [
      'How much does Ozera cost?',
      'The account is free and there is no subscription. Runs are paid from prepaid credits ($5 to $500 per purchase), and each run’s price is shown before it starts. As of November 2026, most ordinary runs on models up to 1.7B cost the per-request minimum of $0.12.',
    ],
    [
      'Do I need a GPU?',
      'No. Runs go to serverless NVIDIA GPUs (L4 and A10G for experiments; T4, A10G or A100 for training) that start on demand, and their cost is included in the run’s price.',
    ],
    [
      'Can I use my own model?',
      'Yes, within limits: you can train an Ozera-Nano or Ozera-Mini from scratch on your own text, or upload a .safetensors model in the Ozera architecture (up to 500 MB). Fine-tuning open-weight models and models larger than about 4B parameters are not supported.',
    ],
    [
      'Can Ozera train sparse autoencoders?',
      'No. Ozera loads SAEs rather than training them: Ozera’s own models come with built-in SAEs, and you can load public SAEs (EleutherAI’s sparsify format from HuggingFace, Gemma Scope 2) or upload one trained elsewhere.',
    ],
    [
      'Can I export figures for a paper?',
      'Yes. Charts export as PNG, PDF, SVG or TIFF at the exact width of one of 25 presets (NeurIPS, ICML, ICLR, ACL, CVPR, Nature and others, plus slides and posters), in the venue’s typeface with fonts embedded, at no charge.',
    ],
  ],
  terms: ['mechanisticInterpretability'],
}

const GENERATE: PageContent = {
  name: 'Generate',
  h1: 'Generate: logit lens, attention heatmaps and logit attribution for every completion',
  lead: [
    'Generate in Ozera streams a completion from a language model and opens up how it was produced: the top predictions at every position, attention heatmaps for each head, a logit lens over every layer, and logit attribution by layer and head.',
    'You type a prompt, pick a model and read its internals in the browser, without writing hooks or plotting code.',
  ],
  sections: [
    {
      h2: 'How it works',
      body: [
        'Choose a model, write a prompt, and set the number of tokens (1 to 300, or until the model ends the text, up to 1,000), the temperature (0 to 2) and top-k (1 to 100). A prompt can have 20,000 characters, and more on an open-weight model with a longer context window, as far as its GPU has room; to visualize an Ozera or custom model, prompt and output together have to fit its window, 512 tokens for nano and mini. The completion streams as it is generated and can be stopped; one that is still going when the GPU worker’s time is up (about four minutes, waiting for other runs included; nine on SmolLM3 3B and Qwen3 4B) ends there and is charged for what it wrote. In Visualize mode the run also captures the model’s activations and opens them in four views; in Tokens mode it generates text only.',
        'Every generation is kept in your account for 30 days, or until you delete it once you save it, and can be reopened from its address without running the model again.',
      ],
    },
    {
      h2: 'Views',
      subsections: [
        {
          h3: 'Generation flow',
          body: [
            'Each position of the text with the tokens the model ranked highest as the next token and their probabilities, so you can see which alternatives the model weighed at every step.',
          ],
        },
        {
          h3: 'Attention heatmaps',
          body: [
            'An attention pattern shows how much each token attends to every earlier token in one attention head: where that head reads information from. Ozera shows one layer and one head at a time, for every head of the model.',
          ],
        },
        {
          h3: 'Logit lens',
          body: [
            'The logit lens decodes the residual stream after each layer with the model’s own final normalization and unembedding, as if the model stopped at that layer, to show what each layer would predict next. Ozera draws it as a grid with a row per layer (the embeddings first; the last row is the model’s actual output) and a column per position. Each cell shows that layer’s top prediction, coloured by the probability it gives the token that actually came next.',
            'A token that stays the top prediction from some layer on becomes readable from the residual stream there; that shows when the answer appears, not which layer computed it.',
          ],
        },
        {
          h3: 'Logit attribution',
          body: [
            'Logit attribution (direct logit attribution) splits the logit of a position’s next token into what the embeddings, each layer’s attention, each layer’s MLP and each attention head wrote towards it, with the final normalization’s scale frozen so that the parts add up to the logit. It measures direct effects only: a component that matters by feeding later layers can show little here, which is what patching in [Attribution](/attribution) measures.',
          ],
        },
        {
          h3: 'Probe scores while generating',
          body: [
            'A linear probe saved in the [Probe Lab](/probes) can score every token as it is generated, showing where along the text the probe’s concept reads high or low.',
          ],
        },
      ],
    },
    {
      h2: 'Models',
      body: [`Generate works with every model in Ozera: ${ALL_MODELS}.`],
    },
    {
      h2: 'Cost',
      body: [
        'A generation is priced per token from prepaid credits, with a per-request minimum that covers a GPU cold start ($0.12 on the L4 GPU tier and $0.10 on the A10G tier, as of November 2026). It is charged for its maximum number of tokens when it starts and settled to the tokens actually generated. The logit lens and logit attribution are computed in the same pass at no extra charge, and reopening a stored generation is free.',
      ],
    },
    {
      h2: 'Figures for papers',
      body: [
        'The attention view (one head, or all of a layer’s heads as a grid), the logit lens and logit attribution export as figures in PNG, PDF, SVG or TIFF at a venue’s column or text width, with 25 presets including NeurIPS, ICML, ICLR and ACL. Exporting is free.',
      ],
    },
  ],
  faq: [
    [
      'What is the logit lens?',
      'The logit lens reads a language model’s residual stream after each layer through the model’s final normalization and unembedding, turning each layer’s intermediate state into a next-token prediction. In Ozera it appears as a grid of layers by positions for every captured generation, with no code.',
    ],
    [
      'How can I see attention patterns without writing code?',
      'Generate a completion in Visualize mode, open the attention view and pick a layer and a head: the heatmap shows how much each token attends to every earlier token. Any head of any supported model can be shown, and the view exports as a figure.',
    ],
    [
      'What is the difference between the logit lens and logit attribution?',
      'The logit lens shows what each layer would predict if the model stopped there. Logit attribution shows how much each component (the embeddings, each layer’s attention and MLP, each head) wrote directly towards one next token. Both come with every captured generation.',
    ],
    [
      'Does the logit lens cost extra?',
      'No. A generation is charged for its tokens, with a per-request minimum; the logit lens and logit attribution are computed in the same pass, and reopening a stored generation is free.',
    ],
    [
      'Which models can I generate with?',
      'Ozera-Nano, Ozera-Mini, SmolLM2 135M and 360M, SmolLM3 3B, Gemma 3 270M and 1B, and Qwen3 0.6B, 1.7B and 4B, each base and instruct, plus your own custom model.',
    ],
  ],
  terms: ['logitLens', 'directLogitAttribution', 'attentionPattern', 'residualStream'],
}

const ATTRIBUTION: PageContent = {
  name: 'Attribution',
  h1: 'Attribution: attribution patching and activation patching over prompt pairs',
  lead: [
    'Attribution in Ozera finds which attention heads and layers a model behaviour runs through, using attribution patching over pairs of clean and corrupted prompts, then checks the estimates with exact activation patching and ablation.',
    'It runs on every model in Ozera, with built-in tasks or your own prompt pairs: pick a task, run a sweep, and verify the cells that stand out, with no code.',
  ],
  sections: [
    {
      h2: 'Prompt pairs and the metric',
      body: [
        'An experiment is a set of prompt pairs: a clean prompt, a corrupted prompt that differs just enough to change the answer, and each one’s next word (the correct and the incorrect answer). A pair is usable when its two prompts have the same number of tokens on the model and its two answers start with different tokens; pairs that are not are dropped and listed with the reason.',
        'The built-in tasks:',
        {
          list: [
            'Indirect object identification: two people, and one gives something to the other; in the corrupted prompt the other one gives.',
            'Induction: ten random tokens, then the same tokens again but the last; in the corrupted prompt the first run is other random tokens.',
            'Subject-verb agreement: a subject and a distracting noun before the verb; in the corrupted prompt the subject’s number is flipped.',
            'Capitals: a country before its capital; in the corrupted prompt, another country.',
          ],
        },
        'Your own pairs upload as CSV, TSV, JSON or JSONL with clean and corrupted fields (correct and incorrect optional): up to 200 pairs, each prompt up to 128 tokens.',
        'The metric is the logit difference between the correct and the incorrect answer at the last position; for pairs without answers it is minus the KL divergence from the clean run’s next-token distribution. Effects are normalized so that the corrupted run scores 0 and the clean run 1: a change in the metric divided by the mean clean-minus-corrupted gap over the pairs.',
      ],
    },
    {
      h2: 'Views',
      subsections: [
        {
          h3: 'Sweep: attribution patching',
          body: [
            'Attribution patching is a fast, gradient-based approximation of activation patching: the effect of patching an activation from the clean run into the corrupted run is estimated as the difference between the two activations times the gradient of the metric on the corrupted run. One clean pass, one corrupted pass and one backward pass estimate the effect of every attention head, and of each layer’s residual stream, attention output and MLP output at every position.',
            'The estimates can be wrong in either direction where the metric is not linear in an activation, so a component counts as mattering only once exact patching confirms it.',
          ],
        },
        {
          h3: 'Verify: activation patching',
          body: [
            'Activation patching is a causal intervention: it runs the corrupted prompt with one activation replaced by its value from the clean run and measures how much of the clean behaviour comes back. Verify patches the cells you choose exactly and shows each exact effect, with its standard error, next to its estimate, together with the Spearman rank correlation between estimates and exact effects.',
          ],
        },
        {
          h3: 'Heads',
          body: [
            'For one attention head: its estimated effect, its exact effect, its direct logit attribution (what it wrote that the unembedding reads, in logits, on the clean run) and its attention pattern on a pair. A head that matters by feeding later heads patches large and writes little.',
          ],
        },
        {
          h3: 'Ablate',
          body: [
            'Ablation removes components to test whether the model needs them. The heads or layer outputs you choose (up to 64) are ablated together on the clean prompts by zero ablation (outputs set to zero), mean ablation (set to their mean over the pair set’s prompts) or resample ablation (set to their value on the pair’s corrupted prompt), next to five random sets of as many components of the same kinds.',
          ],
        },
        {
          h3: 'Continuation',
          body: [
            'Generate from a prompt with and without patches or ablations applied, and compare the two texts: this shows whether an intervention changes what the model writes, without a metric.',
          ],
        },
      ],
    },
    {
      h2: 'Models',
      body: [`Attribution runs on every model in Ozera: ${ALL_MODELS}. Pairs are checked against the model’s own tokenizer.`],
    },
    {
      h2: 'Cost',
      body: [
        `Each sweep, verification and ablation is priced from its estimated GPU time and shown before it runs. A sweep on a built-in task, or a verification or ablation of ordinary size, costs ${MINIMUM_NOTE}; larger runs cost more.`,
      ],
    },
  ],
  faq: [
    [
      'Can I do activation patching without writing code?',
      'Yes. On Ozera’s Attribution page you choose a model and a built-in task or upload prompt pairs, run a sweep, then patch the cells you want exactly in the Verify view. Everything runs on cloud GPUs from the browser.',
    ],
    [
      'What is the difference between attribution patching and activation patching?',
      'Activation patching measures one component at a time by actually replacing its activation with the clean run’s. Attribution patching estimates the effect of every component at once from a single backward pass, with a first-order (linear) approximation. Ozera uses the estimate to find candidates and exact patching to confirm them.',
    ],
    [
      'Can I use my own prompt pairs?',
      'Yes. Upload up to 200 pairs as CSV, TSV, JSON or JSONL, each with a clean prompt and a corrupted prompt, and optionally a correct and an incorrect answer (without answers, the metric is the KL divergence from the clean run). Both prompts must have the same number of tokens on the model, and the answers must start with different tokens.',
    ],
    [
      'What does an effect of 1 mean?',
      'Effects are normalized so that the corrupted run is 0 and the clean run is 1. A component with an exact effect of 1 restores the whole clean-minus-corrupted gap in the metric on its own.',
    ],
    [
      'Which models does Attribution support?',
      'Every model in Ozera: Ozera-Nano, Ozera-Mini, the open-weight SmolLM2, SmolLM3, Gemma 3 and Qwen3 models (base and instruct) and your custom model.',
    ],
  ],
  terms: ['attributionPatching', 'activationPatching', 'ablation', 'directLogitAttribution'],
}

const CIRCUITS: PageContent = {
  name: 'Circuit Tracing',
  h1: 'Circuit Tracing: attribution graphs of transcoder features',
  lead: [
    'Circuit Tracing in Ozera shows how a language model arrives at one next word as an attribution graph built from transcoder features, then tests the graph by scaling or ablating its feature nodes in the real model against control features.',
    'Graphs are built with the open-source circuit-tracer library on Gemma 3 270M and Gemma 3 1B, using Gemma Scope 2’s public transcoders, and kept in your account for 30 days unless saved.',
  ],
  sections: [
    {
      h2: 'What is an attribution graph?',
      body: [
        'An attribution graph maps the direct effects between a prompt’s tokens, the features active on the prompt, and the logit of one target token. It is built on a replacement model in which each layer’s MLP is stood in for by a transcoder, which reads the MLP’s input and writes its output as a sum of sparse features.',
        'A graph has four kinds of node: a token node for each position; a feature node for each transcoder feature active at a layer and position; an error node for each layer and position, holding what that layer’s transcoder failed to reconstruct; and the target. An edge is a direct effect: how much its source adds to its target’s input, with attention patterns and normalization scales frozen.',
        'A node’s influence is the share of the target’s attribution that flows through it over every path, without sign; its support keeps the signs along its paths, so it is positive for a node that on balance pushes the target up. The replacement score is the share of the attribution that starts at tokens rather than error nodes, and completeness is the share of the nodes’ inputs that does not come from error nodes.',
        'Up to 7,500 features are traced, the most influential first. The graph is then pruned to the nodes holding 80% of the influence and the edges holding 98%, capped at 600 nodes and 12,000 edges.',
      ],
    },
    {
      h2: 'Views',
      subsections: [
        {
          h3: 'Graph',
          body: [
            'The graph laid out by layer and position, with its replacement and completeness scores. Selecting a node shows the tokens its decoder promotes and where it fires; feature nodes are also ranked by influence, with their support.',
          ],
        },
        {
          h3: 'Intervene',
          body: [
            'Pin feature nodes and multiply their activations by a factor from −4 to 8 (0 ablates them) in the real model, with nothing frozen, then read the target’s logit and probability again. The same change is applied to control sets of as many other active features: features matched in activation, and features at the same layers and positions. A graph is a hypothesis; its nodes matter once changing them moves the target more than the controls do.',
          ],
        },
      ],
    },
    {
      h2: 'Models and inputs',
      body: [
        'Circuit Tracing runs on Gemma 3 270M and Gemma 3 1B, base and instruct, through Gemma Scope 2’s transcoders (16,384 features per layer) in two sets: a sparser low-L0 set, the default, and a denser high-L0 set that leaves less to the error nodes. The other models in Ozera cannot be traced.',
        'A prompt is at most 600 characters and 64 tokens (an instruct model’s prompt goes through its chat template). The target is the next word you give, by its first token, or the model’s top prediction.',
      ],
    },
    {
      h2: 'Cost',
      body: [
        'A graph is built as a GPU job and charged its estimate when it starts; a graph that fails is refunded all but the GPU time it used. As of November 2026 a graph costs about $0.14 to $0.18 and an intervention about $0.14 to $0.15, shown before they run. Reopening a stored graph is free.',
      ],
    },
  ],
  faq: [
    [
      'What is a transcoder?',
      'A transcoder is a sparse model trained to imitate one layer’s MLP: it reads the MLP’s input and reconstructs the MLP’s output from a small number of active features. Replacing the MLPs with transcoders is what lets an attribution graph follow a computation through interpretable features.',
    ],
    [
      'Which models can I trace circuits on?',
      'Gemma 3 270M and Gemma 3 1B, both base and instruct, with Gemma Scope 2 transcoders. They are the only models in Ozera for which it offers transcoders.',
    ],
    [
      'How is Circuit Tracing different from Attribution?',
      '[Attribution](/attribution) measures attention heads and whole layers over many prompt pairs by patching. Circuit Tracing works on one prompt and one target token and follows individual transcoder features through the layers.',
    ],
    [
      'Do I need to install circuit-tracer or have a GPU?',
      'No. Graphs are built on cloud GPUs and drawn in the browser; the model, the prompt, the target and the transcoder set are the only inputs.',
    ],
    [
      'Does an attribution graph prove a circuit?',
      'No. A graph is a hypothesis about which features carry the answer. The Intervene view tests it: ablating or scaling its nodes should move the target more than control sets of other active features.',
    ],
  ],
  terms: ['attributionGraph', 'transcoder'],
}

const SAE: PageContent = {
  name: 'SAE Analysis',
  h1: 'SAE Analysis: sparse autoencoder features, atlases and autointerp',
  lead: [
    'SAE Analysis in Ozera runs text through a sparse autoencoder to show which features fire on each token, lets you browse an SAE’s features with corpus statistics and top contexts, and has Claude write and score explanations of features (autointerp).',
    'It works with the SAEs built into Ozera’s own models and with public SAEs for the open-weight models, loaded from HuggingFace or uploaded. Ozera loads SAEs; it does not train them for you.',
  ],
  sections: [
    {
      h2: 'What is a sparse autoencoder?',
      body: [
        'A sparse autoencoder (SAE) is a model trained to rewrite one layer’s activations as a sparse combination of many learned directions, called features, so that each token is described by a few active features that are often easier to interpret than individual neurons. L0 is the mean number of features active per token, and density is L0 divided by the SAE’s width.',
      ],
    },
    {
      h2: 'Views',
      subsections: [
        {
          h3: 'Analyze',
          body: ['Run a text through an SAE and see the features active on each token with their activations, and the SAE’s average L0 on the text.'],
        },
        {
          h3: 'Browse',
          body: [
            'Page through an SAE’s features. Where the SAE has an atlas, each feature shows its firing frequency, mean and maximum activation, top contexts, the tokens its decoder promotes and suppresses, and its explanation with its scores; without one, Browse lists the features of the last analysis.',
          ],
        },
        {
          h3: 'Compare',
          body: ['Two SAEs, or two layers, on the same text side by side.'],
        },
        {
          h3: 'Autointerp',
          body: [
            'Explain and score features with Claude, one at a time or as a job over many of an SAE’s features (up to 16,384), with a choice of explainer and scorer model, a table of explanations and a summary of their scores.',
          ],
        },
        {
          h3: 'Load',
          body: [
            'Add an SAE from a HuggingFace repository in the EleutherAI sparsify format (TopK SAEs, such as EleutherAI’s SAEs for SmolLM2 135M) or from Gemma Scope 2 (JumpReLU SAEs for Gemma 3 270M and 1B), or upload one .safetensors SAE in Ozera, sparsify or Gemma Scope format (up to 500 MB; one uploaded SAE per account). A loaded SAE reads the model and layer it was trained on.',
          ],
        },
      ],
    },
    {
      h2: 'Built-in SAEs',
      body: [
        'Ozera-Nano and Ozera-Mini come with ReLU SAEs on the residual stream and the MLP output of every layer, 1,536 features wide on Ozera-Nano and 4,096 on Ozera-Mini. The residual stream SAEs are dense (on average 72 to 96% of their features fire per token), so for reading individual features a sparse public SAE is the better choice.',
      ],
    },
    {
      h2: 'Feature atlases',
      body: [
        'An atlas is a GPU job that reads 1, 2 or 5 million tokens of OpenWebText, WikiText-103 or TinyStories through an SAE and stores each feature’s firing frequency, mean and maximum activation and top contexts, with communities of features that fire together (Louvain clustering on co-activation). An atlas serves everyone who has that SAE, and only the built-in corpora go into one, never a user’s text.',
      ],
    },
    {
      h2: 'Autointerp',
      body: [
        'Automated interpretability (autointerp) uses a language model to explain what a feature responds to, then tests the explanation. In Ozera, Claude writes a short explanation from the feature’s top and decile contexts, and a scorer model tests it on held-out contexts. Detection is the balanced accuracy at telling contexts where the feature fires from ones where it does not; fuzzing is the balanced accuracy at telling its true firing tokens from random ones; the score is their mean, and 0.5 is chance. Each feature also has a token baseline (detection with its top three tokens as the explanation) and is ranked against random-direction controls explained and scored the same way.',
        'By default Claude Sonnet 5.5 explains and Claude Haiku 4.5 scores; jobs can also use Claude Opus 5.5. You can score your own hypotheses about a feature and run generation tests, in which Claude writes texts the explanation says should fire the feature and near-misses that should not. Explanations are shared with everyone who has the SAE; hypotheses and generation tests stay private. SAEs whose L0 is above 5% of their width are refused, since their features say little one by one.',
      ],
    },
    {
      h2: 'Cost',
      body: [
        'As of November 2026, an SAE analysis costs from $0.05, explaining one feature about $0.07 and scoring a hypothesis about $0.04; autointerp jobs are cheaper per feature, and atlases are priced by the tokens they read. Every price is shown before the run, and reading stored atlases and explanations is free.',
      ],
    },
  ],
  faq: [
    [
      'Can I train a sparse autoencoder in Ozera?',
      'No. Ozera loads SAEs rather than training them: use the built-in SAEs of Ozera-Nano and Ozera-Mini, load a public SAE from HuggingFace or Gemma Scope 2, or upload one you trained elsewhere as a .safetensors file.',
    ],
    [
      'Which SAEs can I load?',
      'SAEs in the EleutherAI sparsify format from HuggingFace (TopK), Gemma Scope 2 SAEs for Gemma 3 270M and 1B (JumpReLU), and uploaded .safetensors SAEs in Ozera, sparsify or Gemma Scope format, each for a model Ozera runs.',
    ],
    [
      'What is autointerp?',
      'Autointerp (automated interpretability) has a language model explain a feature from the contexts it fires on, then has a model test that explanation on held-out contexts. Ozera reports detection and fuzzing scores against chance, a token baseline and random-direction controls.',
    ],
    [
      'What does L0 mean for an SAE?',
      'L0 is the average number of features active on a token. Divided by the SAE’s width it gives the density: an SAE with a high density has so many features firing on every token that no single feature says much.',
    ],
    [
      'Can I use Gemma Scope in Ozera?',
      'Yes. Gemma Scope 2 SAEs load for Gemma 3 270M and Gemma 3 1B, and Gemma Scope 2 transcoders power [Circuit Tracing](/circuits).',
    ],
  ],
  terms: ['sparseAutoencoder', 'autointerp', 'featureAtlas'],
}

const PROBES: PageContent = {
  name: 'Probe Lab',
  h1: 'Probe Lab: linear probes with controls, steering and directional ablation',
  lead: [
    'Probe Lab in Ozera fits linear probes for a concept at every layer of a language model’s residual stream, checks them against shuffled-label controls, and tests whether the model actually uses the probe’s direction by steering with it and ablating it.',
    'It takes built-in datasets or your own labelled sentences and runs on every model in Ozera, with no code.',
  ],
  sections: [
    {
      h2: 'What is a linear probe?',
      body: [
        'A linear probe is a linear classifier trained on a model’s internal activations to test whether a property, such as sentiment, tense or truth, can be read from them. A probe that reads a concept shows the information is present; it does not show that the model uses it, which is what steering and ablation test.',
      ],
    },
    {
      h2: 'Sweep',
      body: [
        'A sweep fits probes at every residual stream position (position 0 is the embeddings: a baseline for what the tokens alone give away) with two methods, logistic regression with L2 regularization and difference in means (the direction between the two class means), under three poolings of the text’s tokens: the last token, the mean and the max. Test AUROC is measured on a held-out split, with a margin of error for the split’s size.',
        'Each probe is also fit on a control task (after Hewitt and Liang, 2019): the same examples with their labels shuffled. Selectivity, test accuracy minus control accuracy, says how much of a probe’s accuracy comes from the concept rather than from what the probe can learn on its own.',
        'Built-in datasets: subject-verb agreement, language (English vs French), negation, sentiment, tense (present vs past) and true/false facts. Your own rows upload as CSV, TSV, JSON or JSONL with a text and a label (at least 10 per label, at most 2,000 in all), and an instruct model can read them through its chat template.',
      ],
    },
    {
      h2: 'Views',
      subsections: [
        {
          h3: 'Score',
          body: ['Score texts with a probe at every token, with its pooled score for each text.'],
        },
        {
          h3: 'Generalize',
          body: [
            'A matrix of probes trained on one dataset and tested on others (two to six datasets), and between a base model and its instruct sibling: the diagonal is the ordinary test, everything else is transfer.',
          ],
        },
        {
          h3: 'Steer',
          body: [
            'Activation steering adds a vector to the residual stream while the model generates. Steer adds α times the probe’s direction where the probe reads (α measured in gaps between the class means), then reports the probe’s score and the perplexity of each generated text next to an unsteered baseline and, optionally, a generation with the direction ablated. Run through the assistant, a steer can also include up to three random control directions.',
          ],
        },
        {
          h3: 'Ablate',
          body: [
            'Directional ablation projects the probe’s direction out of the residual stream everywhere and measures how far the next-token predictions move (KL divergence) and whether probes at every layer can still read the concept, frozen or refit (amnesic probing). Control directions that remove as much of the stream are ablated the same way.',
          ],
        },
        {
          h3: 'SAE',
          body: [
            'Compare a probe’s direction with an SAE’s features at the same layer: the cosine with each feature’s decoder direction against random and shuffled-label baselines, which features contribute to the probe’s score on the data, and sparse probes on the top 1 to 64 SAE features next to the dense probe.',
          ],
        },
      ],
    },
    {
      h2: 'Saved probes',
      body: [
        'A probe from a sweep can be saved (free), downloaded as JSON, and used to score each token live as a model generates in [Generate](/generate).',
      ],
    },
    {
      h2: 'Models',
      body: [`The Probe Lab runs on every model in Ozera: ${ALL_MODELS}.`],
    },
    {
      h2: 'Cost',
      body: [
        `Each run’s price is shown before it starts. A sweep on a built-in dataset, scoring or an ablation is priced from its estimated GPU time and costs ${MINIMUM_NOTE}. Steering is priced per token, like a generation, for each of its generations: from about $0.14 with the default settings on the smallest models.`,
      ],
    },
  ],
  faq: [
    [
      'How do I train a linear probe on a language model without code?',
      'Open the Probe Lab, choose a model and a built-in dataset or upload labelled sentences, and train: Ozera fits logistic regression and difference-in-means probes at every layer under three poolings, and charts test and control AUROC by layer.',
    ],
    [
      'What is a control task in probing?',
      'A control task trains the same probe on the same examples with shuffled labels. A probe that does well on the real labels but not on shuffled ones has found something in the activations; selectivity (test accuracy minus control accuracy) measures that gap.',
    ],
    [
      'Can I steer a model with a probe?',
      'Yes. The Steer view adds the probe’s direction to the residual stream at several strengths, generates, and compares the probe score and perplexity with an unsteered baseline. Run through the assistant, a steer can also include random control directions.',
    ],
    [
      'How do I know whether the model uses a probe’s direction?',
      'Readable is not the same as used. A direction is used when steering along it moves the probe’s score further than random directions do, or when ablating it changes the model’s predictions more than ablating control directions does.',
    ],
    [
      'Do probes transfer between a base model and its instruct version?',
      'The Generalize view tests exactly that: probes trained on one model and dataset are tested on the other model’s activations and on the other datasets.',
    ],
  ],
  terms: ['linearProbe', 'controlTask', 'activationSteering', 'directionalAblation'],
}

const GEOMETRY: PageContent = {
  name: 'Geometry Lab',
  h1: 'Geometry Lab: the shape of a concept in a model’s residual stream',
  lead: [
    'Geometry Lab in Ozera finds the shape a concept’s values take in a language model’s residual stream, such as whether the days of the week lie on a circle or numbers on a line, tests that shape against shuffled baselines, and steers the model along it.',
    'It takes built-in concepts or your own, reads every layer, and runs on every model in Ozera, with no code.',
  ],
  sections: [
    {
      h2: 'How shape tests work',
      body: [
        'Concept geometry asks how a model arranges a concept’s values relative to each other in its activation space. Geometry Lab puts each value into many templates (such as “It is {x}.”), reads the residual stream at every layer, and averages each value’s activations into a class mean.',
        'Each hypothesis that applies to the concept (a circle and a line for ordered values, clusters for values in groups, a helix for numbers) sets distances between the values, which classical multidimensional scaling turns into an ideal layout. A ridge map from the class means’ top principal components to that layout is fit on some templates and scored by R² on held-out ones, over five folds. A shape counts only when its held-out R² beats the same hypothesis with the values in shuffled orders, and the same test at the embeddings says how much of the layout comes with the tokens alone.',
      ],
    },
    {
      h2: 'Concepts',
      body: [
        'Built-in concepts: ages (5 to 90), colours by hue, days of the week, hours of the day, letters A to Z, months, numbers 0 to 99, and years 1900 to 2020. A custom concept has 5 to 100 values (cyclic, ordinal or categorical) and 4 to 30 templates, up to 2,000 examples in all. A value can be read at its last token, as the mean over its tokens, or at the template’s last token.',
      ],
    },
    {
      h2: 'Views',
      subsections: [
        { h3: 'Shape', body: ['The class means in three dimensions, on their top principal components, at the layer you pick.'] },
        {
          h3: 'Layers',
          body: ['Each hypothesis’s held-out R² at every layer against its shuffled baseline and the embeddings, with how many dimensions the class means span.'],
        },
        {
          h3: 'Similarity',
          body: ['The cosine similarity between the centred class means in value order; a circle shows as bands that fall off and come back.'],
        },
        {
          h3: 'Compare',
          body: [
            'Two runs, such as the same concept in two models or at two layers, aligned by orthogonal Procrustes and compared by linear CKA, against shuffled pairings. Comparing is free.',
          ],
        },
        {
          h3: 'Steer',
          body: [
            'Manifold steering moves a prompt’s activation along the concept’s shape instead of along a straight line. Steer edits an eval prompt (such as “Today is {x}. Tomorrow is”) step by step from a source value to a target value, either along a spline through the class means or along the straight line between them (difference-in-means steering), and reads the probability the model gives every value as the next token.',
          ],
        },
        {
          h3: 'SAE',
          body: [
            'How a sparse autoencoder breaks the shape up: how much of it a growing set of features writes, and a verdict on whether the SAE captures it in a few shared features, dilutes it over many, shatters it into disjoint pieces, or misses it.',
          ],
        },
        {
          h3: 'Atlas',
          body: [
            'An SAE’s features read over a corpus and grouped into communities of features that fire together, with each community’s geometry next to random groups of features, and a map of the features’ decoder directions.',
          ],
        },
      ],
    },
    {
      h2: 'Models',
      body: [`The Geometry Lab runs on every model in Ozera: ${ALL_MODELS}.`],
    },
    {
      h2: 'Cost',
      body: [
        `A run on a built-in concept costs ${MINIMUM_NOTE}. Steering and SAE reads are priced on their own, atlases by the tokens they read, and comparing two runs is free. Every price is shown before anything runs.`,
      ],
    },
  ],
  faq: [
    [
      'Do language models represent the days of the week on a circle?',
      'That is the kind of question the Geometry Lab tests. It fits a circle, a line and clusters (weekdays and the weekend) to the days’ class means at every layer, on held-out templates, and reports whether each fit beats shuffled orders of the same values in the model you choose.',
    ],
    [
      'Can I test a concept of my own?',
      'Yes: give 5 to 100 values (in order, unless the concept is categorical, which needs groups to be tested) and 4 to 30 templates with {x} where a value goes. Ozera runs the same shape tests on it as on the built-in concepts.',
    ],
    [
      'What is manifold steering?',
      'Steering along the curved shape a concept takes instead of along a straight line between two values. The Geometry Lab runs both on the same prompts and reads the probability the model gives each value.',
    ],
    [
      'Can I compare a concept’s shape in two models?',
      'Yes. Run the concept on both models, then the Compare view aligns the two runs with orthogonal Procrustes and linear CKA against shuffled pairings, at no charge.',
    ],
    [
      'Which models does the Geometry Lab support?',
      'Every model in Ozera: Ozera-Nano, Ozera-Mini, SmolLM2, SmolLM3, Gemma 3 and Qwen3 (base and instruct), and your custom model.',
    ],
  ],
  terms: ['conceptGeometry', 'manifoldSteering', 'linearCka'],
}

const DIFF: PageContent = {
  name: 'Model Diff',
  h1: 'Model Diff: where a model and its instruct sibling differ, layer by layer',
  lead: [
    'Model Diff in Ozera shows where two language models of the same shape differ when they read the same tokens: a base model and its instruct version, or an Ozera model and a custom model of the same shape.',
    'It compares the two models layer by layer, finds the directions their difference lies along, and patches one model’s activations into the other, with no code.',
  ],
  sections: [
    {
      h2: 'Pairs and texts',
      body: [
        'The pairs are each open-weight base model with its instruct sibling (SmolLM2 135M, SmolLM2 360M, SmolLM3 3B, Gemma 3 270M, Gemma 3 1B, Qwen3 0.6B, Qwen3 1.7B and Qwen3 4B), and Ozera-Nano or Ozera-Mini with your custom model of the same shape. The base model is the reference.',
        'Both models read a built-in sample (64 texts of prose, or 64 of instructions) or your own texts (4 to 200 texts, up to 256 tokens each and 8,000 in all), as plain text or in the instruct model’s chat template. A text’s first token is never compared, and tokens with massive activations at a layer are left out of that layer’s statistics and counted.',
      ],
    },
    {
      h2: 'Views',
      subsections: [
        {
          h3: 'Layers',
          body: [
            'At every residual stream position: the relative distance between the two models’ activations of the same token (0 for identical models, about 1.4 for unrelated ones), linear CKA with its chance level, and Procrustes R², each also on the two halves of the texts (only the distance on models 2,048 or more wide) so that a profile can be told from an accident of the sample. Per token: the KL divergence between their next-token predictions, and the tokens they disagree on most.',
          ],
        },
        {
          h3: 'Directions',
          body: [
            'The principal components of the difference between the two models at one layer, the tokens at either end of each, and a test on held-out texts: each component’s per-token difference is added to the base model, and the share of the KL between the models that it closes is compared with random directions carrying the same amounts.',
          ],
        },
        {
          h3: 'Patch',
          body: [
            'One model’s residual stream, attention output or MLP output patched into the other on one prompt (up to 64 tokens), by layer and position, and read as the KL from the donor’s prediction at the last position. Patching a layer at every position shows from which layer on the recipient alone reproduces the donor.',
          ],
        },
      ],
    },
    {
      h2: 'The measures',
      body: [
        'Linear CKA (centred kernel alignment) measures how similar two sets of activations are up to rotation and uniform scaling: 1 when one is a rotated and scaled copy of the other, weighted towards the directions that vary most. Its chance level is what randomly paired tokens score, which is not small for a wide model read on few tokens. Procrustes R² is how much of one model’s activations a scaled rotation of the other’s explains. The KL divergence, KL(other ‖ base) in nats per token, measures how far the second model’s next-token distribution is from the base model’s.',
      ],
    },
    {
      h2: 'Cost',
      body: [
        `Each view’s run is priced from its estimated GPU time and shown before it starts; both models run together on one GPU. A layer comparison on a built-in sample costs about $0.13 (as of November 2026).`,
      ],
    },
  ],
  faq: [
    [
      'What changes inside a model when it is instruction-tuned?',
      'Model Diff measures it for the open-weight models in Ozera: where along the layers the instruct model’s activations part from the base model’s, which tokens’ predictions differ most, which directions carry the difference, and whether adding them to the base model moves its predictions towards the instruct model’s.',
    ],
    [
      'Can I compare two different models, such as Qwen3 and Gemma 3?',
      'Not in Model Diff, which needs two models of the same shape reading the same tokens. To compare how two different models represent a concept, run it on both in the [Geometry Lab](/geometry) and compare the runs.',
    ],
    [
      'What is linear CKA?',
      'Linear centred kernel alignment is a similarity score between two sets of activations of the same inputs. It is 1 when one set is a rotated and uniformly scaled copy of the other; Ozera reports it next to the score randomly paired tokens would get.',
    ],
    [
      'Can I diff a model I trained?',
      'Yes, if it is an Ozera custom model: train an Ozera-Nano or Ozera-Mini on your text in [Custom Models](/training), and Model Diff compares it with the Ozera model of the same shape. Fine-tuning open-weight models is not supported.',
    ],
  ],
  terms: ['modelDiffing', 'linearCka', 'procrustes', 'klDivergence'],
}

const TRAINING: PageContent = {
  name: 'Custom Models',
  h1: 'Custom Models: train a small transformer on your own text, or upload weights',
  lead: [
    'Custom Models in Ozera trains an Ozera-Nano or Ozera-Mini transformer from scratch on your own text or a built-in corpus on a cloud GPU, or takes uploaded weights, and makes the result available in Generate, Attribution, the Probe Lab, the Geometry Lab and Model Diff.',
  ],
  sections: [
    {
      h2: 'Training',
      body: [
        'Upload a .txt file (10 KB to 50 MB; one dataset per account) or choose a built-in corpus: TinyStories, OpenWebText, Shakespeare or WikiText-103. Pick the architecture (Ozera-Nano: 6 layers, width 192; Ozera-Mini: 8 layers, width 512; both with the GPT-2 tokenizer), the GPU, and the training settings: epochs (5 to 100), batch size (8 to 64), learning rate, and sequence length (128, 256 or 512 tokens).',
        'The page shows the estimated training time and cost before anything starts, then live progress with the training and validation loss and a Cancel button. The trained model can be downloaded.',
      ],
    },
    {
      h2: 'GPUs and prices',
      body: [
        {
          table: {
            head: ['GPU', 'Price per hour (November 2026)'],
            rows: [
              ['NVIDIA T4', '$0.98'],
              ['NVIDIA A10G', '$1.64'],
              ['NVIDIA A100', '$3.25'],
            ],
          },
        },
        'Training reserves its estimate from your credits and is charged for the time it used. A larger GPU has more memory and is faster; a run that runs out of memory needs a smaller batch size or sequence length, or a larger GPU.',
      ],
    },
    {
      h2: 'Uploading weights',
      body: [
        'Instead of training, upload a .safetensors file of a model in the Ozera architecture, with its layout and parameter names, up to 500 MB. Its text is read with the GPT-2 tokenizer, so its vocabulary has 50,257 entries, or up to 51,200 with padding. Its context window can be about 3,000 tokens long at nano’s size and 2,300 at mini’s, and it can have up to 64 layers and 64 heads if it has the parameters for them. Other architectures, GPT-2 included, are not read.',
      ],
    },
    {
      h2: 'Using a custom model',
      body: [
        'Each account has one custom model; a new one replaces it, and the page asks first. It appears in the model lists of [Generate](/generate), [Attribution](/attribution), the [Probe Lab](/probes) and the [Geometry Lab](/geometry), and [Model Diff](/diff) compares it with the Ozera model of the same shape. Circuit Tracing and SAE Analysis don’t run custom models.',
      ],
    },
  ],
  faq: [
    [
      'Can I train a language model on my own text without code?',
      'Yes. Upload a .txt file of 10 KB to 50 MB, choose Ozera-Nano or Ozera-Mini and a GPU, and start: the estimated time and cost are shown first, then live progress.',
    ],
    [
      'How much does training cost?',
      'Training is charged per GPU hour: $0.98 on an NVIDIA T4, $1.64 on an A10G and $3.25 on an A100 (as of November 2026). The page estimates the total before it starts.',
    ],
    [
      'Can I fine-tune Qwen3, Gemma 3 or SmolLM in Ozera?',
      'No. Custom models are Ozera-Nano or Ozera-Mini trained from scratch, or uploaded weights in the Ozera architecture. Fine-tuning open-weight models is not supported.',
    ],
    [
      'Can I use my custom model in the other instruments?',
      'Yes, in [Generate](/generate), Attribution, the [Probe Lab](/probes) and the Geometry Lab, and Model Diff compares it with the Ozera model of its shape. Circuit Tracing and SAE Analysis don’t run custom models.',
    ],
  ],
  terms: [],
}

const AUTH: PageContent = {
  name: 'Sign in',
  h1: 'Sign in to Ozera',
  lead: [
    'Sign in to Ozera with your email and password, or create a free account. An account is needed to run experiments; runs are paid from prepaid credits, new accounts start with a zero balance, and every run shows its price before it starts.',
  ],
  sections: [],
  faq: [],
  terms: [],
}

const SETTINGS: PageContent = {
  name: 'Settings',
  h1: 'Settings',
  lead: [
    'Settings holds your Ozera account (display name and password), your credit balance with a button to buy credits and a low-balance alert, every transaction, your storage (what is used of the storage limit, and every stored run to open, save, download or delete), and the interface preferences: a dark, light or system theme and the page the app opens on.',
  ],
  sections: [],
  faq: [],
  terms: [],
}

const PAGES: Record<string, PageContent> = {
  '/': HOME,
  '/generate': GENERATE,
  '/attribution': ATTRIBUTION,
  '/circuits': CIRCUITS,
  '/sae': SAE,
  '/probes': PROBES,
  '/geometry': GEOMETRY,
  '/diff': DIFF,
  '/training': TRAINING,
  '/auth': AUTH,
  '/settings': SETTINGS,
}

// For paths the app doesn't have (it redirects them to "/")
const SHELL: PageContent = {
  name: 'Ozera',
  h1: 'Ozera',
  lead: [
    'Ozera is a web workbench for mechanistic interpretability research on language models, with instruments that run experiments on a model’s internals from the browser, with no code to write.',
    {
      list: [
        '[Generate](/generate): top predictions, attention heatmaps, logit lens and logit attribution.',
        '[Attribution](/attribution): attribution patching, activation patching and ablation over prompt pairs.',
        '[Circuit Tracing](/circuits): attribution graphs of transcoder features on Gemma 3.',
        '[SAE Analysis](/sae): sparse autoencoder features, atlases and autointerp.',
        '[Probe Lab](/probes): linear probes with controls, steering and ablation.',
        '[Geometry Lab](/geometry): the shape of a concept in the residual stream.',
        '[Model Diff](/diff): a base model and its instruct sibling compared layer by layer.',
        '[Custom Models](/training): train an Ozera transformer on your text, or upload weights.',
      ],
    },
  ],
  sections: [],
  faq: [],
  terms: [],
}

// ---------------------------------------------------------------------------------------------
// HTML
// ---------------------------------------------------------------------------------------------

function escapeHtml(text: string): string {
  return text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;')
}

/** Escaped text with its [label](href) links and `code` spans */
function inline(text: string): string {
  return escapeHtml(text)
    .replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (_, label: string, href: string) => `<a href="${href}">${label}</a>`)
    .replace(/`([^`]+)`/g, '<code>$1</code>')
}

function renderBlock(block: Block): string {
  if (typeof block === 'string') return `<p>${inline(block)}</p>`
  if ('list' in block) return `<ul>${block.list.map((item) => `<li>${inline(item)}</li>`).join('')}</ul>`
  const head = block.table.head.map((cell) => `<th scope="col">${inline(cell)}</th>`).join('')
  const rows = block.table.rows.map((row) => `<tr>${row.map((cell) => `<td>${inline(cell)}</td>`).join('')}</tr>`).join('')
  return `<table><thead><tr>${head}</tr></thead><tbody>${rows}</tbody></table>`
}

function renderSection(section: Section): string {
  const body = (section.body ?? []).map(renderBlock).join('')
  const subsections = (section.subsections ?? [])
    .map((sub) => `<h3>${inline(sub.h3)}</h3>${sub.body.map(renderBlock).join('')}`)
    .join('')
  return `<section><h2>${inline(section.h2)}</h2>${body}${subsections}</section>`
}

function renderFaq(faq: PageContent['faq']): string {
  if (faq.length === 0) return ''
  const items = faq.map(([question, answer]) => `<h3>${inline(question)}</h3><p>${inline(answer)}</p>`).join('')
  return `<section><h2>Frequently asked questions</h2>${items}</section>`
}

/** The site nav: every indexable page, then Sign in */
function renderHeader(current: string): string {
  const links = [
    ...SEO_PAGES.filter((page) => page.index).map((page) => ({ path: page.path, name: PAGES[page.path]?.name ?? page.name })),
    { path: '/auth', name: AUTH.name },
  ]
  const items = links
    .map(({ path, name }) => `<li><a href="${path}"${path === current ? ' aria-current="page"' : ''}>${escapeHtml(name)}</a></li>`)
    .join('')
  return `<header><nav aria-label="Site"><ul>${items}</ul></nav></header>`
}

function renderFooter(): string {
  return `<footer><p><a href="${GITHUB_URL}">Ozera on GitHub</a></p><p>© ${new Date().getFullYear()} Ozera</p></footer>`
}

/**
 * The HTML the build puts in a page's #root for clients without JavaScript: the page's whole
 * text as semantic markup (one <h1>, sections, links), including a site nav and a footer.
 * Hidden from browsers that run JavaScript, and replaced by the app as it mounts.
 * Paths are those of SEO_PAGES (src/seo/pages.ts); '' is the shell for unlisted paths.
 */
export function staticBody(path: string): string {
  const page = PAGES[path] ?? SHELL
  const main = [
    `<h1>${inline(page.h1)}</h1>`,
    ...page.lead.map(renderBlock),
    ...page.sections.map(renderSection),
    renderFaq(page.faq),
  ].join('')
  return `${renderHeader(path)}<main>${main}</main>${renderFooter()}`
}

// ---------------------------------------------------------------------------------------------
// Structured data
// ---------------------------------------------------------------------------------------------

type JsonLd = Record<string, unknown>

const SITE_DESCRIPTION =
  'A web workbench for mechanistic interpretability research on language models, with no code to write.'

function organization(): JsonLd {
  return {
    '@type': 'Organization',
    '@id': ORGANIZATION_ID,
    name: SITE_NAME,
    url: `${SITE_URL}/`,
    logo: {
      '@type': 'ImageObject',
      '@id': LOGO_ID,
      url: LOGO_URL,
      contentUrl: LOGO_URL,
      width: LOGO_SIZE,
      height: LOGO_SIZE,
      caption: SITE_NAME,
    },
    image: { '@id': LOGO_ID },
    sameAs: [GITHUB_URL],
  }
}

function website(): JsonLd {
  return {
    '@type': 'WebSite',
    '@id': WEBSITE_ID,
    url: `${SITE_URL}/`,
    name: SITE_NAME,
    description: SITE_DESCRIPTION,
    publisher: { '@id': ORGANIZATION_ID },
    inLanguage: 'en',
  }
}

function definedTerm(key: TermKey): JsonLd {
  return { '@type': 'DefinedTerm', name: TERMS[key].name, description: TERMS[key].description }
}

function application(description: string): JsonLd {
  return {
    '@type': 'WebApplication',
    '@id': APP_ID,
    name: SITE_NAME,
    url: `${SITE_URL}/`,
    description,
    applicationCategory: 'DeveloperApplication',
    applicationSubCategory: 'Mechanistic interpretability',
    operatingSystem: 'Any (web browser)',
    browserRequirements: 'Requires JavaScript and a current web browser.',
    inLanguage: 'en',
    image: { '@id': LOGO_ID },
    publisher: { '@id': ORGANIZATION_ID },
    about: definedTerm('mechanisticInterpretability'),
    audience: {
      '@type': 'Audience',
      audienceType: 'Researchers and practitioners in mechanistic interpretability and NLP',
    },
    featureList: [
      'Generate: streamed completions with top predictions, attention heatmaps, logit lens and logit attribution',
      'Attribution: attribution patching, exact activation patching and zero, mean and resample ablation over prompt pairs',
      'Circuit Tracing: attribution graphs of Gemma Scope 2 transcoder features on Gemma 3, with interventions against control features',
      'SAE Analysis: sparse autoencoder features per token, feature atlases and autointerp explanations scored by Claude',
      'Probe Lab: linear probes at every layer with control tasks, steering and directional ablation',
      'Geometry Lab: concept shape tests, manifold steering and SAE feature atlases',
      'Model Diff: base and instruct models compared by distance, linear CKA, Procrustes and KL, difference directions and cross-model patching',
      'Custom Models: train Ozera-Nano or Ozera-Mini on your own text, or upload weights',
      'Assistant powered by Claude that sets up and runs experiments from plain-language requests',
      'Figure export in PNG, PDF, SVG or TIFF with 25 venue presets',
      'Serverless NVIDIA GPUs, paid per run from prepaid credits with prices shown up front',
    ],
    // Pay per run: credits are the only thing sold, so the offer is the credit purchase, not a free app
    offers: {
      '@type': 'Offer',
      name: 'Prepaid credits',
      priceCurrency: 'USD',
      priceSpecification: { '@type': 'PriceSpecification', minPrice: 5, maxPrice: 500, priceCurrency: 'USD' },
      description:
        'Creating an account is free, with no subscription, and new accounts start with a zero balance. Experiments are paid per run from prepaid credits, bought for $5 to $500 at a time; each run shows its price before it starts.',
    },
  }
}

function breadcrumb(path: string, name: string): JsonLd {
  return {
    '@type': 'BreadcrumbList',
    '@id': `${absoluteUrl(path)}#breadcrumb`,
    itemListElement: [
      { '@type': 'ListItem', position: 1, name: SITE_NAME, item: `${SITE_URL}/` },
      { '@type': 'ListItem', position: 2, name, item: absoluteUrl(path) },
    ],
  }
}

/**
 * The JSON-LD objects for a page, each written into its own
 * <script type="application/ld+json"> by the build. Empty for unlisted paths.
 */
export function structuredData(path: string): Record<string, unknown>[] {
  const meta = seoPageFor(path)
  const content = PAGES[path]
  if (!meta || !content || meta.path !== path) return []

  const url = absoluteUrl(path)
  const webPage: JsonLd = {
    '@type': 'WebPage',
    '@id': `${url}#webpage`,
    url,
    name: meta.name,
    description: meta.description,
    isPartOf: { '@id': WEBSITE_ID },
    inLanguage: 'en',
  }

  let graph: JsonLd[]
  if (!meta.index) {
    graph = [webPage]
  } else if (path === '/') {
    graph = [
      organization(),
      website(),
      application(meta.description),
      { ...webPage, about: { '@id': APP_ID }, mainEntity: { '@id': APP_ID }, primaryImageOfPage: { '@id': LOGO_ID } },
    ]
  } else {
    graph = [
      organization(),
      website(),
      {
        ...webPage,
        about: [{ '@id': APP_ID }, ...content.terms.map(definedTerm)],
        breadcrumb: { '@id': `${url}#breadcrumb` },
      },
      breadcrumb(path, content.name),
    ]
  }
  return [{ '@context': 'https://schema.org', '@graph': graph }]
}
