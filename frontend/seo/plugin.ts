/**
 * Build-only Vite plugin: turns the built index.html into one HTML file per page of
 * src/seo/pages.ts, each with its own head (title, description, canonical, robots, Open Graph,
 * Twitter card, JSON-LD) and the page's text inside #root for clients that don't run JavaScript,
 * plus a noindex shell for every other path, and writes sitemap.xml.
 *
 * Files: "/" is index.html (Vercel serves it at "/" from the filesystem), "/generate" is
 * generate.html and so on, and the shell is shell.html. vercel.json rewrites each path to its file
 * and every other path (but /assets/) to the shell; the build fails when the two disagree. Every
 * file loads the same bundle, so the app runs the same whichever one a path gets.
 *
 * Browsers that run JavaScript never see the static text: a script at the top of <head> marks
 * <html> before the body is parsed, a rule hides #oz-static under that mark, and React empties
 * #root when it first renders.
 */

import fs from 'node:fs'
import path from 'node:path'
import type { Plugin } from 'vite'
import { SEO_PAGES, SHELL_PAGE, SITE_NAME, SITE_TITLE, SITE_URL, absoluteUrl, type SeoPage } from '../src/seo/pages'
import { staticBody, structuredData } from './content'

export const SHELL_FILE = 'shell.html'

// The same values as src/hooks/useRouteMeta.ts sets on client-side navigation
const ROBOTS_INDEX = 'index, follow, max-image-preview:large, max-snippet:-1, max-video-preview:-1'
const ROBOTS_NOINDEX = 'noindex, follow'

// public/og.png
const OG_IMAGE = {
  file: 'og.png',
  url: `${SITE_URL}/og.png`,
  type: 'image/png',
  width: 1200,
  height: 630,
  // What the image says
  alt: `${SITE_NAME}: Inspect intelligence. A workbench for interpretability research.`,
}

const JS_MARK = 'oz-js'
const HEAD_SCRIPT = `<script>document.documentElement.classList.add('${JS_MARK}')</script>`
// Hidden where JavaScript runs; for everyone else the page's text, legible on the app's black
// (index.css sets the colors and heading sizes, and resets every margin)
const STATIC_STYLE = [
  `html.${JS_MARK} #oz-static{display:none}`,
  '#oz-static{max-width:48rem;margin:0 auto;padding:3rem 1.5rem 4rem;line-height:1.6}',
  '#oz-static :is(h1,h2,h3,h4,p,ul,ol,dl,table,pre,blockquote,figure){margin:0 0 1rem}',
  '#oz-static :is(h1,h2,h3,h4){line-height:1.25}',
  '#oz-static :is(h2,h3){margin-top:2rem}',
  '#oz-static :is(ul,ol){padding-left:1.5rem}',
  '#oz-static ul{list-style:disc}',
  '#oz-static ol{list-style:decimal}',
  '#oz-static nav ul{list-style:none;padding:0;display:flex;flex-wrap:wrap;gap:.25rem 1.25rem}',
  '#oz-static a{text-decoration:underline}',
  '#oz-static :is(th,td){padding:.25rem 1rem .25rem 0;text-align:left;vertical-align:top}',
  '#oz-static dt{font-weight:600}',
  '#oz-static dd{margin:0 0 .75rem}',
].join('')

/** The file a page is written to: "/" is index.html, "/generate" is generate.html. */
export function pageFile(pagePath: string): string {
  return pagePath === '/' ? 'index.html' : `${pagePath.slice(1)}.html`
}

function escapeHtml(text: string): string {
  return text.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`)
}

// JSON inside <script>: nothing in it can close the tag, open a comment or end a line early
const SCRIPT_UNSAFE = new RegExp(`[<>&${String.fromCharCode(0x2028, 0x2029)}]`, 'g')
function jsonForScript(data: unknown): string {
  return JSON.stringify(data).replace(SCRIPT_UNSAFE, (c) => `\\u${c.charCodeAt(0).toString(16).padStart(4, '0')}`)
}

/** Replaces the one match of pattern in html, or fails the build: the template has changed. */
function replaceOnce(html: string, pattern: RegExp, replace: (match: string) => string, what: string): string {
  const found = html.match(new RegExp(pattern.source, `${pattern.flags.replace('g', '')}g`))?.length ?? 0
  if (found !== 1) throw new Error(`seo: expected one ${what} in the built index.html, found ${found}`)
  return html.replace(pattern, replace)
}

/** Where the bundle connects as it starts: the API (as src/api/client.ts resolves it) and Supabase. */
function preconnectOrigins(env: Record<string, string | undefined>): string[] {
  const api = env.VITE_API_URL || (env.VITE_APP_ENV === 'production' ? 'https://api.ozera.app' : '')
  const origins: string[] = []
  for (const url of [api, env.VITE_SUPABASE_URL]) {
    if (!url) continue
    try {
      const { protocol, origin } = new URL(url)
      if (protocol === 'https:' && !origins.includes(origin)) origins.push(origin)
    } catch {
      // not a URL: nothing to connect to
    }
  }
  return origins
}

function headTags(page: SeoPage, listed: boolean, preconnects: string[]): string[] {
  const url = listed ? absoluteUrl(page.path) : null
  const meta = (attr: 'name' | 'property', key: string, content: string | number) =>
    `<meta ${attr}="${key}" content="${escapeHtml(String(content))}" />`
  return [
    `<title>${escapeHtml(SITE_TITLE)}</title>`,
    meta('name', 'description', page.description),
    ...(url ? [`<link rel="canonical" href="${escapeHtml(url)}" />`] : []),
    meta('name', 'robots', page.index ? ROBOTS_INDEX : ROBOTS_NOINDEX),
    meta('property', 'og:type', 'website'),
    meta('property', 'og:site_name', SITE_NAME),
    meta('property', 'og:locale', 'en_US'),
    meta('property', 'og:title', SITE_TITLE),
    meta('property', 'og:description', page.description),
    ...(url ? [meta('property', 'og:url', url)] : []),
    meta('property', 'og:image', OG_IMAGE.url),
    meta('property', 'og:image:type', OG_IMAGE.type),
    meta('property', 'og:image:width', OG_IMAGE.width),
    meta('property', 'og:image:height', OG_IMAGE.height),
    meta('property', 'og:image:alt', OG_IMAGE.alt),
    meta('name', 'twitter:card', 'summary_large_image'),
    meta('name', 'twitter:title', SITE_TITLE),
    meta('name', 'twitter:description', page.description),
    meta('name', 'twitter:image', OG_IMAGE.url),
    meta('name', 'twitter:image:alt', OG_IMAGE.alt),
    ...preconnects.map((origin) => `<link rel="preconnect" href="${escapeHtml(origin)}" crossorigin />`),
    ...structuredData(page.path).map((data) => `<script type="application/ld+json">${jsonForScript(data)}</script>`),
  ]
}

function renderPage(template: string, page: SeoPage, listed: boolean, preconnects: string[]): string {
  let html = template
  html = replaceOnce(html, /<meta charset="UTF-8"\s*\/?>/i, (tag) =>
    `${tag}\n    ${HEAD_SCRIPT}\n    <style>${STATIC_STYLE}</style>`, 'charset meta')
  html = replaceOnce(html, /\s*<meta name="description"[^>]*>/, () => '', 'description meta')
  html = replaceOnce(html, /<title>[^<]*<\/title>/, () => headTags(page, listed, preconnects).join('\n    '), '<title>')
  html = replaceOnce(html, /<div id="root"><\/div>/, () =>
    `<div id="root"><div id="oz-static">${staticBody(page.path)}</div></div>`, 'empty #root')
  return html
}

function sitemap(): string {
  const urls = SEO_PAGES.filter((page) => page.index).map(
    (page) => `  <url>\n    <loc>${escapeHtml(absoluteUrl(page.path))}</loc>\n  </url>`,
  )
  return `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${urls.join('\n')}\n</urlset>\n`
}

interface VercelRoute { source: string; destination: string }

/** Fails the build unless vercel.json sends each page's path to its file and the rest to the shell. */
function checkVercelRoutes(vercelJson: string, files: Map<string, string>) {
  const config = JSON.parse(fs.readFileSync(vercelJson, 'utf8')) as { rewrites?: VercelRoute[]; redirects?: VercelRoute[] }
  const rewrites = config.rewrites ?? []
  const problems: string[] = []
  if (rewrites.at(-1)?.destination !== `/${SHELL_FILE}`) problems.push(`the last rewrite must send every other path to /${SHELL_FILE}`)
  for (const [pagePath, file] of files) {
    const i = rewrites.findIndex((r) => r.source === pagePath)
    if (i < 0 || i === rewrites.length - 1 || rewrites[i].destination !== `/${file}`) {
      problems.push(`add { "source": "${pagePath}", "destination": "/${file}" } before the last rewrite`)
    }
    if (config.redirects?.some((r) => r.source === pagePath)) problems.push(`${pagePath} is redirected`)
  }
  const written = new Set([...files.values(), SHELL_FILE])
  for (const r of rewrites) {
    if (r.destination.endsWith('.html') && !written.has(r.destination.slice(1))) {
      problems.push(`${r.source} goes to ${r.destination}, which the build doesn't write`)
    }
  }
  if (problems.length) throw new Error(`seo: vercel.json and src/seo/pages.ts disagree:\n  ${problems.join('\n  ')}`)
}

export function seoPages(): Plugin {
  let root = ''
  let publicDir = ''
  let env: Record<string, string | undefined> = {}

  return {
    name: 'ozera-seo-pages',
    apply: 'build',
    // After Vite has written index.html with the bundle's script and stylesheet tags
    enforce: 'post',

    configResolved(config) {
      root = config.root
      publicDir = config.publicDir
      env = config.env
    },

    generateBundle(_options, bundle) {
      const index = bundle['index.html']
      if (!index || index.type !== 'asset') throw new Error('seo: the build has no index.html')
      const template = typeof index.source === 'string' ? index.source : new TextDecoder().decode(index.source)

      const files = new Map(SEO_PAGES.map((page) => [page.path, pageFile(page.path)]))
      if (files.get('/') !== 'index.html') throw new Error('seo: src/seo/pages.ts has no "/" page')
      if (new Set([...files.values(), SHELL_FILE]).size !== files.size + 1) throw new Error('seo: two pages share a file name')
      checkVercelRoutes(path.join(root, 'vercel.json'), files)
      if (publicDir && !fs.existsSync(path.join(publicDir, OG_IMAGE.file))) {
        this.warn(`public/${OG_IMAGE.file} is missing: every page's og:image points at it`)
      }

      const preconnects = preconnectOrigins(env)
      for (const page of SEO_PAGES) {
        const html = renderPage(template, page, true, preconnects)
        if (page.path === '/') index.source = html
        else this.emitFile({ type: 'asset', fileName: pageFile(page.path), source: html })
      }
      this.emitFile({ type: 'asset', fileName: SHELL_FILE, source: renderPage(template, SHELL_PAGE, false, preconnects) })
      this.emitFile({ type: 'asset', fileName: 'sitemap.xml', source: sitemap() })
    },
  }
}
