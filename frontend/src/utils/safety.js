/**
 * URL and external-link safety helpers for rendered paper metadata.
 */

const ALLOWED_PROTOCOLS = new Set(['http:', 'https:'])

/**
 * Validate and normalize an external URL to http/https only.
 * Returns null for empty, malformed, or unsafe protocols (e.g., javascript:, data:).
 *
 * @param {string | null | undefined} rawUrl
 * @returns {string | null}
 */
export function toSafeHttpUrl(rawUrl) {
  if (typeof rawUrl !== 'string') {
    return null
  }
  const trimmed = rawUrl.trim()
  if (!trimmed) {
    return null
  }
  try {
    const parsed = new URL(trimmed)
    if (!ALLOWED_PROTOCOLS.has(parsed.protocol)) {
      return null
    }
    return parsed.toString()
  } catch {
    return null
  }
}

/**
 * Strip common DOI URL prefixes to produce a clean canonical display value.
 *
 * @param {string | null | undefined} rawDoi
 * @returns {string}
 */
export function normalizeDoiDisplay(rawDoi) {
  if (typeof rawDoi !== 'string') {
    return ''
  }
  return rawDoi
    .trim()
    .replace(/^https?:\/\/(?:dx\.)?doi\.org\//i, '')
    .replace(/^doi:\s*/i, '')
    .trim()
}

/**
 * Build a safe HTTPS doi.org URL from a paper's normalized or raw DOI.
 *
 * @param {string | null | undefined} rawDoi
 * @returns {string | null}
 */
export function formatDoiHref(rawDoi) {
  const cleanDoi = normalizeDoiDisplay(rawDoi)
  if (!cleanDoi) {
    return null
  }
  return toSafeHttpUrl(`https://doi.org/${encodeURI(cleanDoi)}`)
}
