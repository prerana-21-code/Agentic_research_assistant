import { useCallback, useEffect, useRef, useState } from 'react'

export function useAsyncMutation(mutationFn) {
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const mountedRef = useRef(true)
  const controllerRef = useRef(null)

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      if (controllerRef.current) {
        controllerRef.current.abort()
      }
    }
  }, [])

  const resetError = useCallback(() => setError(null), [])

  const mutate = useCallback(
    async (...args) => {
      if (controllerRef.current) {
        controllerRef.current.abort()
      }
      const controller = new AbortController()
      controllerRef.current = controller

      setLoading(true)
      setError(null)

      try {
        const result = await mutationFn(...args, controller.signal)
        if (mountedRef.current) {
          setLoading(false)
        }
        return result
      } catch (err) {
        if (mountedRef.current && !(err && err.isAborted)) {
          setError(err)
          setLoading(false)
        }
        throw err
      }
    },
    [mutationFn],
  )

  return { mutate, loading, error, resetError }
}
