/**
 * Keeps the document head in step with the route as the app navigates client-side: the title,
 * description, canonical, robots and the Open Graph and Twitter text, from src/seo/pages.ts. The
 * build (seo/plugin.ts) writes the same values into each page's HTML, so on a first load this
 * changes nothing. Only tag values change; a tag is created only when the page has none.
 */

import { useEffect } from 'react'
import { useLocation } from 'react-router-dom'
import { SHELL_PAGE, SITE_TITLE, absoluteUrl, seoPageFor } from '../seo/pages'

// The same values as seo/plugin.ts writes
const ROBOTS_INDEX = 'index, follow, max-image-preview:large, max-snippet:-1, max-video-preview:-1'
const ROBOTS_NOINDEX = 'noindex, follow'

function setMeta(attr: 'name' | 'property', key: string, content: string | null) {
  let tag = document.head.querySelector<HTMLMetaElement>(`meta[${attr}="${key}"]`)
  if (content === null) {
    tag?.remove()
    return
  }
  if (!tag) {
    tag = document.createElement('meta')
    tag.setAttribute(attr, key)
    document.head.appendChild(tag)
  }
  if (tag.content !== content) tag.content = content
}

function setCanonical(href: string | null) {
  let tag = document.head.querySelector<HTMLLinkElement>('link[rel="canonical"]')
  if (href === null) {
    tag?.remove()
    return
  }
  if (!tag) {
    tag = document.createElement('link')
    tag.rel = 'canonical'
    document.head.appendChild(tag)
  }
  if (tag.getAttribute('href') !== href) tag.href = href
}

export function useRouteMeta(): void {
  const { pathname } = useLocation()

  useEffect(() => {
    const listed = seoPageFor(pathname)
    const page = listed ?? SHELL_PAGE
    // A path that isn't listed has no URL of its own (the app sends it on to another page)
    const url = listed ? absoluteUrl(listed.path) : null

    if (document.title !== SITE_TITLE) document.title = SITE_TITLE
    setMeta('name', 'description', page.description)
    setMeta('name', 'robots', page.index ? ROBOTS_INDEX : ROBOTS_NOINDEX)
    setCanonical(url)
    setMeta('property', 'og:title', SITE_TITLE)
    setMeta('property', 'og:description', page.description)
    setMeta('property', 'og:url', url)
    setMeta('name', 'twitter:title', SITE_TITLE)
    setMeta('name', 'twitter:description', page.description)
  }, [pathname])
}
