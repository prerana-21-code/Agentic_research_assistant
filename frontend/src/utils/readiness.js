import { toSafeHttpUrl } from './safety.js'

/**
 * Determine open-access PDF link availability from canonical Paper and PaperSource records.
 *
 * @param {object} paper
 * @returns {{ available: boolean, label: string, primaryPdfUrl: string | null }}
 */
export function getPaperPdfAvailability(paper) {
  if (!paper) {
    return { available: false, label: 'PDF unavailable', primaryPdfUrl: null }
  }

  const directUrl = toSafeHttpUrl(paper.pdf_url)
  let sourcePdfUrl = null
  if (Array.isArray(paper.sources)) {
    for (const src of paper.sources) {
      const candidate = toSafeHttpUrl(src?.source_pdf_url)
      if (candidate) {
        sourcePdfUrl = candidate
        break
      }
    }
  }

  const resolvedUrl = directUrl || sourcePdfUrl
  if (paper.is_open_access && resolvedUrl) {
    return {
      available: true,
      label: 'Open-access PDF available',
      primaryPdfUrl: resolvedUrl,
    }
  }

  if (paper.is_open_access && !resolvedUrl) {
    return {
      available: false,
      label: 'Open access (no PDF link)',
      primaryPdfUrl: null,
    }
  }

  return {
    available: false,
    label: 'No open-access PDF',
    primaryPdfUrl: null,
  }
}

/**
 * Map actual PaperDocument and index-status backend fields into researcher-friendly copy.
 * Never exposes internal database IDs, vector stores, embeddings, or BM25 terms.
 */
export function getPaperReadinessDisplay(
  paper,
  documentStatus = null,
  indexItem = null,
  includeAbstractFallback = false,
) {
  const hasAbstract = typeof paper?.abstract === 'string' && paper.abstract.trim().length > 0
  const chunkingStatus = documentStatus?.chunking_status ?? indexItem?.chunking_status ?? null
  const embeddingStatus = indexItem?.embedding_status ?? 'pending'
  const extractionStatus = documentStatus?.extraction_status ?? null
  const downloadStatus = documentStatus?.download_status ?? null
  const cleaningStatus = documentStatus?.cleaning_status ?? null
  const needsOcr = Boolean(documentStatus?.needs_ocr || extractionStatus === 'needs_ocr')
  const docError = documentStatus?.error_message || indexItem?.error_message || null
  const pageCount = documentStatus?.page_count

  if (chunkingStatus === 'chunked' && embeddingStatus === 'indexed') {
    const pagesText = pageCount ? `${pageCount} ${pageCount === 1 ? 'page' : 'pages'}` : null
    return {
      code: 'ready_full_text',
      isIndexed: true,
      tone: 'ready',
      label: 'Ready for full-text analysis',
      detail: pagesText
        ? `Extracted and prepared full-text sections (${pagesText}).`
        : 'Extracted and prepared full-text sections.',
      hasAbstract,
    }
  }

  if (chunkingStatus === 'chunked' && embeddingStatus === 'failed') {
    return {
      code: 'indexing_failed',
      isIndexed: false,
      tone: 'error',
      label: 'Search preparation failed',
      detail: docError || 'Text was extracted, but preparing it for AI search failed.',
      hasAbstract,
    }
  }

  if (chunkingStatus === 'chunked' && embeddingStatus === 'pending') {
    return {
      code: 'text_extracted_pending_search_prep',
      isIndexed: false,
      tone: 'neutral',
      label: 'Text extracted (awaiting AI preparation)',
      detail: 'PDF text has been extracted and will be prepared for AI search next.',
      hasAbstract,
    }
  }

  if (needsOcr) {
    return {
      code: 'needs_ocr',
      isIndexed: false,
      tone: 'warning',
      label: 'Scanned PDF (OCR required)',
      detail:
        includeAbstractFallback && hasAbstract
          ? 'This PDF appears image-based without selectable text; its abstract will be used.'
          : hasAbstract
            ? 'This PDF appears image-based without selectable text. Enable abstract fallback to include its abstract.'
            : 'This PDF appears image-based without selectable text and has no abstract.',
      hasAbstract,
    }
  }

  if (downloadStatus === 'skipped_closed_access') {
    return {
      code: 'closed_access',
      isIndexed: false,
      tone: 'warning',
      label: 'Closed-access PDF',
      detail:
        includeAbstractFallback && hasAbstract
          ? 'Full PDF requires publisher access; its abstract will be used.'
          : hasAbstract
            ? 'Full PDF requires publisher access. Enable abstract fallback to include its abstract.'
            : 'Full PDF requires publisher access and no abstract is available.',
      hasAbstract,
    }
  }

  if (downloadStatus === 'unavailable') {
    return {
      code: 'unavailable_pdf',
      isIndexed: false,
      tone: 'warning',
      label: 'PDF unavailable',
      detail:
        includeAbstractFallback && hasAbstract
          ? 'No downloadable open-access PDF found; its abstract will be used.'
          : hasAbstract
            ? 'No downloadable open-access PDF found. Enable abstract fallback to include its abstract.'
            : 'No downloadable open-access PDF or abstract is available.',
      hasAbstract,
    }
  }

  if (extractionStatus === 'empty') {
    return {
      code: 'empty_pdf',
      isIndexed: false,
      tone: 'warning',
      label: 'Empty PDF text',
      detail:
        includeAbstractFallback && hasAbstract
          ? 'PDF contained no extractable text; its abstract will be used.'
          : hasAbstract
            ? 'PDF contained no extractable text. Enable abstract fallback to include its abstract.'
            : 'PDF contained no extractable text and no abstract is available.',
      hasAbstract,
    }
  }

  if (
    downloadStatus === 'failed' ||
    extractionStatus === 'failed' ||
    cleaningStatus === 'failed' ||
    chunkingStatus === 'failed' ||
    embeddingStatus === 'failed'
  ) {
    return {
      code: 'failed',
      isIndexed: false,
      tone: 'error',
      label: 'Document preparation failed',
      detail: docError || 'Could not process this PDF.',
      hasAbstract,
    }
  }

  return {
    code: 'pending',
    isIndexed: false,
    tone: 'neutral',
    label: 'Not yet prepared',
    detail: 'Will be checked and prepared when you click Start Research Analysis.',
    hasAbstract,
  }
}

/**
 * Evaluate overall readiness after PDF ingestion and indexing complete.
 * Mirrors backend workflow constraints without inventing client-side overrides.
 */
export function evaluateAnalysisReadiness(
  selectedPapers,
  documentsByPaperId,
  indexItemsByPaperId,
  includeAbstractFallback,
) {
  let indexedCount = 0
  let needsOcrCount = 0
  let unavailableOrClosedCount = 0
  let failedCount = 0
  let abstractFallbackEligibleCount = 0
  let missingAbstractCount = 0

  for (const projectPaper of selectedPapers) {
    const pid = projectPaper.paper_id
    const readiness = getPaperReadinessDisplay(
      projectPaper.paper,
      documentsByPaperId[pid] || null,
      indexItemsByPaperId[pid] || null,
      includeAbstractFallback,
    )

    if (readiness.isIndexed) {
      indexedCount += 1
    } else {
      if (readiness.code === 'needs_ocr') {
        needsOcrCount += 1
      } else if (
        readiness.code === 'closed_access' ||
        readiness.code === 'unavailable_pdf' ||
        readiness.code === 'empty_pdf'
      ) {
        unavailableOrClosedCount += 1
      } else if (readiness.code === 'failed' || readiness.code === 'indexing_failed') {
        failedCount += 1
      }

      if (readiness.hasAbstract) {
        abstractFallbackEligibleCount += 1
      } else {
        missingAbstractCount += 1
      }
    }
  }

  const totalSelected = selectedPapers.length
  const nonIndexedCount = totalSelected - indexedCount

  if (totalSelected === 0) {
    return {
      totalSelected: 0,
      indexedCount: 0,
      nonIndexedCount: 0,
      needsOcrCount: 0,
      unavailableOrClosedCount: 0,
      failedCount: 0,
      abstractFallbackEligibleCount: 0,
      missingAbstractCount: 0,
      canProceed: false,
      stopReason: 'Select at least one research paper before starting analysis.',
      summaryText: null,
    }
  }

  if (indexedCount >= 1) {
    const partialParts = []
    if (nonIndexedCount > 0) {
      partialParts.push(`${indexedCount} of ${totalSelected} selected papers prepared with full text`)
      if (needsOcrCount > 0) partialParts.push(`${needsOcrCount} need OCR`)
      if (unavailableOrClosedCount > 0) {
        partialParts.push(`${unavailableOrClosedCount} had unavailable/closed-access PDFs`)
      }
      if (failedCount > 0) partialParts.push(`${failedCount} failed PDF processing`)
    }
    return {
      totalSelected,
      indexedCount,
      nonIndexedCount,
      needsOcrCount,
      unavailableOrClosedCount,
      failedCount,
      abstractFallbackEligibleCount,
      missingAbstractCount,
      canProceed: true,
      stopReason: null,
      summaryText:
        partialParts.length > 0
          ? `${partialParts.join('; ')}. Proceeding with available evidence.`
          : `All ${indexedCount} selected ${indexedCount === 1 ? 'paper is' : 'papers are'} ready for full-text analysis.`,
    }
  }

  if (includeAbstractFallback && abstractFallbackEligibleCount >= 1) {
    return {
      totalSelected,
      indexedCount: 0,
      nonIndexedCount,
      needsOcrCount,
      unavailableOrClosedCount,
      failedCount,
      abstractFallbackEligibleCount,
      missingAbstractCount,
      canProceed: true,
      stopReason: null,
      summaryText: `No full-text PDFs could be prepared, so analysis will proceed using abstracts from ${abstractFallbackEligibleCount} ${abstractFallbackEligibleCount === 1 ? 'paper' : 'papers'}.`,
    }
  }

  const stopReason =
    abstractFallbackEligibleCount > 0
      ? 'None of the selected papers yielded readable full-text PDFs. Check "Include abstracts for papers without readable PDFs" to analyze using available abstracts, or go back to Discover Papers to select open-access full-text papers.'
      : 'None of the selected papers yielded readable full-text PDFs or usable abstracts. Go back to Discover Papers to select papers with open-access PDFs or abstracts.'

  return {
    totalSelected,
    indexedCount: 0,
    nonIndexedCount,
    needsOcrCount,
    unavailableOrClosedCount,
    failedCount,
    abstractFallbackEligibleCount,
    missingAbstractCount,
    canProceed: false,
    stopReason,
    summaryText: null,
  }
}
