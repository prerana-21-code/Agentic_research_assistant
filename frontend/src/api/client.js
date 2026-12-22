const RAW_BASE_URL = (import.meta.env.VITE_API_BASE_URL || '').trim().replace(/\/+$/, '')

export class ApiError extends Error {
  constructor({
    message,
    status = 0,
    fieldErrors = {},
    isNetworkError = false,
    isTimeout = false,
    isAborted = false,
    rawDetail = null,
  }) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.fieldErrors = fieldErrors
    this.isNetworkError = isNetworkError
    this.isTimeout = isTimeout
    this.isAborted = isAborted
    this.rawDetail = rawDetail
  }
}

function parseValidationDetail(detail) {
  if (!Array.isArray(detail)) {
    return { message: typeof detail === 'string' && detail.trim() ? detail.trim() : null, fieldErrors: {} }
  }

  const fieldErrors = {}
  const messages = []

  for (const issue of detail) {
    if (!issue || typeof issue !== 'object') continue
    const msg = typeof issue.msg === 'string' ? issue.msg : 'Invalid value'
    const loc = Array.isArray(issue.loc) ? issue.loc : []
    const fieldName = loc.filter((part) => part !== 'body' && part !== 'query' && part !== 'path').join('.')
    if (fieldName) {
      fieldErrors[fieldName] = msg
      messages.push(`${fieldName}: ${msg}`)
    } else {
      messages.push(msg)
    }
  }

  return {
    message: messages.length > 0 ? messages.join('; ') : 'Request validation failed.',
    fieldErrors,
  }
}

function buildUrl(path, query) {
  const normalizedPath = path.startsWith('/') ? path : `/${path}`
  const base = RAW_BASE_URL ? `${RAW_BASE_URL}${normalizedPath}` : normalizedPath
  if (!query) return base

  const params = new URLSearchParams()
  for (const [key, value] of Object.entries(query)) {
    if (value !== undefined && value !== null && value !== '') {
      params.set(key, String(value))
    }
  }
  const qs = params.toString()
  return qs ? `${base}?${qs}` : base
}

export async function apiRequest(
  path,
  {
    method = 'GET',
    query = null,
    body = undefined,
    headers = {},
    signal = undefined,
    timeoutMs = 20000,
  } = {},
) {
  const controller = new AbortController()
  let timedOut = false
  let callerAborted = false

  const onCallerAbort = () => {
    callerAborted = true
    controller.abort()
  }

  if (signal) {
    if (signal.aborted) {
      throw new ApiError({
        message: 'Request cancelled.',
        isAborted: true,
      })
    }
    signal.addEventListener('abort', onCallerAbort, { once: true })
  }

  const timerId =
    timeoutMs > 0
      ? setTimeout(() => {
          timedOut = true
          controller.abort()
        }, timeoutMs)
      : null

  const requestHeaders = {
    Accept: 'application/json',
    ...headers,
  }

  let payloadBody = body
  if (body !== undefined && !(body instanceof FormData)) {
    requestHeaders['Content-Type'] = 'application/json'
    payloadBody = JSON.stringify(body)
  }

  try {
    const response = await fetch(buildUrl(path, query), {
      method,
      headers: requestHeaders,
      body: payloadBody,
      signal: controller.signal,
    })

    if (response.status === 204) {
      return null
    }

    const contentType = response.headers.get('content-type') || ''
    let parsed = null
    if (contentType.includes('application/json')) {
      parsed = await response.json().catch(() => null)
    } else {
      const text = await response.text().catch(() => '')
      parsed = text ? { detail: text } : null
    }

    if (!response.ok) {
      const detail = parsed && typeof parsed === 'object' ? parsed.detail : null
      const { message, fieldErrors } = parseValidationDetail(detail)
      throw new ApiError({
        message: message || `Request failed with HTTP ${response.status}.`,
        status: response.status,
        fieldErrors,
        rawDetail: detail,
      })
    }

    return parsed
  } catch (err) {
    if (err instanceof ApiError) {
      throw err
    }
    if (err && err.name === 'AbortError') {
      if (timedOut && !callerAborted) {
        throw new ApiError({
          message: `Request timed out after ${Math.round(timeoutMs / 1000)}s.`,
          isTimeout: true,
        })
      }
      throw new ApiError({
        message: 'Request cancelled.',
        isAborted: true,
      })
    }
    throw new ApiError({
      message:
        'Unable to reach the backend service. Ensure FastAPI is running and accessible.',
      isNetworkError: true,
    })
  } finally {
    if (timerId !== null) clearTimeout(timerId)
    if (signal) signal.removeEventListener('abort', onCallerAbort)
  }
}

export function getConfiguredApiBaseLabel() {
  return RAW_BASE_URL || 'Vite proxy (/api, /health)'
}
