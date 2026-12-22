import { useCallback, useEffect, useState } from 'react'

export function useApiQuery(queryFn, deps = [], { enabled = true } = {}) {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(Boolean(enabled))
  const [error, setError] = useState(null)
  const [reloadNonce, setReloadNonce] = useState(0)

  const refetch = useCallback(() => {
    setReloadNonce((n) => n + 1)
  }, [])

  useEffect(() => {
    if (!enabled) {
      setLoading(false)
      return undefined
    }

    const controller = new AbortController()
    let active = true
    setLoading(true)
    setError(null)

    Promise.resolve()
      .then(() => queryFn(controller.signal))
      .then((result) => {
        if (!active) return
        setData(result)
        setLoading(false)
      })
      .catch((err) => {
        if (!active || (err && err.isAborted)) return
        setError(err)
        setLoading(false)
      })

    return () => {
      active = false
      controller.abort()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [enabled, reloadNonce, ...deps])

  return { data, loading, error, refetch, setData }
}
