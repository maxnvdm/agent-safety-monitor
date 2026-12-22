import { onBeforeUnmount, onMounted, ref } from 'vue'
import { fetchUpdateToken } from './api'

const POLL_MS = 2000

/**
 * Call `refresh` on mount and whenever the results database changes, while the tab is visible.
 *
 * Polls a small token rather than holding a stream open: a stream would keep
 * `uvicorn --reload` from restarting, and use up one of the browser's six
 * connections per open tab. After any failure the next successful poll always
 * refreshes, so nothing written while the server was away is missed.
 */
export function useLiveUpdates(refresh: () => Promise<void>) {
  const live = ref(true)
  let seen = ''
  let stale = true
  let stopped = false
  let polling = false
  let timer: number | undefined

  async function poll() {
    if (stopped || polling || window.document.hidden) return
    polling = true
    try {
      const token = await fetchUpdateToken()
      if (!stopped && (stale || token !== seen)) {
        // Record the token before fetching, so a write that lands during the
        // fetch shows up as another change on the next poll.
        seen = token
        stale = false
        await refresh()
      }
      live.value = true
    } catch {
      stale = true
      live.value = false
    } finally {
      polling = false
      schedule()
    }
  }

  function schedule() {
    window.clearTimeout(timer)
    if (!stopped && !window.document.hidden) timer = window.setTimeout(poll, POLL_MS)
  }

  function onVisibilityChange() {
    window.clearTimeout(timer)
    void poll()
  }

  onMounted(() => {
    window.document.addEventListener('visibilitychange', onVisibilityChange)
    void poll()
  })
  onBeforeUnmount(() => {
    stopped = true
    window.clearTimeout(timer)
    window.document.removeEventListener('visibilitychange', onVisibilityChange)
  })

  /** Refresh on the next poll even if the database hasn't changed. */
  function invalidate() {
    stale = true
  }

  return { live, invalidate }
}
