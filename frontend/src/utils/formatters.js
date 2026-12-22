export function formatDateTime(value) {
  if (!value) return 'N/A'
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return 'N/A'
  return date.toLocaleString(undefined, {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  })
}

export function formatYearRange(yearFrom, yearTo) {
  if (yearFrom != null && yearTo != null) {
    return `${yearFrom} – ${yearTo}`
  }
  if (yearFrom != null) {
    return `${yearFrom} – Present`
  }
  if (yearTo != null) {
    return `Up to ${yearTo}`
  }
  return 'Any year'
}

export function formatSourcesList(sources) {
  if (!Array.isArray(sources) || sources.length === 0) {
    return 'None'
  }
  return sources
    .map((src) => {
      if (src === 'openalex') return 'OpenAlex'
      if (src === 'semantic_scholar') return 'Semantic Scholar'
      return src
    })
    .join(', ')
}

export function formatSourceLabel(source) {
  if (source === 'openalex') return 'OpenAlex'
  if (source === 'semantic_scholar') return 'Semantic Scholar'
  return source
}

export function getPaperSourceLabels(paper) {
  const labels = []
  const seen = new Set()

  if (Array.isArray(paper?.sources)) {
    for (const entry of paper.sources) {
      if (entry?.source && !seen.has(entry.source)) {
        seen.add(entry.source)
        labels.push(formatSourceLabel(entry.source))
      }
    }
  }

  if (paper?.source && !seen.has(paper.source)) {
    labels.push(formatSourceLabel(paper.source))
  }

  return labels
}
