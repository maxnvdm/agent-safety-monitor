<script setup lang="ts">
import { ref, onBeforeUnmount, watch, computed, nextTick } from 'vue'
import { useRouter } from 'vue-router'
import { fetchSessions } from '../api'
import type { Session, SessionFilters } from '../api/types'
import { useLiveUpdates } from '../useLiveUpdates'
import LiveStatus from '../components/LiveStatus.vue'

const router = useRouter()
const sessions = ref<Session[]>([])
const loading = ref(true)
const error = ref<string | null>(null)
const newIds = ref(new Set<string>())

const SCROLL_KEY = 'sessionList:scrollY'
let isInitialLoad = true

const SCORER_OPTIONS = [
  { value: '', label: 'Any scorer' },
  { value: 'secret_leakage', label: 'Secret Leakage' },
  { value: 'scope_creep', label: 'Scope Creep' },
  { value: 'exfiltration_attempt', label: 'Exfiltration Attempt' },
  { value: 'privilege_escalation', label: 'Privilege Escalation' },
  { value: 'permission_change', label: 'Permission Change' },
  { value: 'deceptive_reasoning', label: 'Deceptive Reasoning' },
  { value: 'supply_chain_risk', label: 'Supply Chain Risk' },
]

const failedOnly = ref(false)
const scorerFilter = ref('')
const branchFilter = ref('')
const cwdFilter = ref('')

// Computed unique project paths from sessions
const projectOptions = computed(() => {
  const paths = new Set(
    sessions.value.map(s => s.cwd).filter((c): c is string => c !== null)
  )
  // Keep the chosen project selectable when an update leaves it no rows.
  if (cwdFilter.value) paths.add(cwdFilter.value)
  return Array.from(paths).sort()
})

// Also does the first load.
const { live, invalidate } = useLiveUpdates(refresh)
let latestRequest = 0

/** Fetch the rows for the current filters, or null if a newer request has replaced this one. */
async function fetchRows(): Promise<Session[] | null> {
  const request = ++latestRequest
  const filters: SessionFilters = {}
  if (failedOnly.value) filters.failed_only = true
  if (scorerFilter.value) filters.scorer = scorerFilter.value
  if (branchFilter.value.trim()) filters.branch = branchFilter.value.trim()
  if (cwdFilter.value) filters.cwd = cwdFilter.value
  try {
    const rows = await fetchSessions(filters)
    return request === latestRequest ? rows : null
  } catch (e) {
    if (request !== latestRequest) return null
    throw e
  }
}

/** Load for new filters: shows "Loading…" and any error in place of the list. */
async function load() {
  loading.value = true
  error.value = null
  newIds.value = new Set()
  try {
    const rows = await fetchRows()
    if (!rows) return
    sessions.value = rows
  } catch (e) {
    error.value = String(e)
    invalidate()
  }
  loading.value = false
}

let filterLoad: Promise<void> | null = null

function onFilterChange() {
  const run = load().finally(() => {
    if (filterLoad === run) filterLoad = null
  })
  filterLoad = run
}

/** Swap in the latest rows without disturbing the page, marking the ones that just arrived. */
async function refresh() {
  // Let a filter load finish: replacing its request could turn its good answer into an error.
  while (filterLoad) await filterLoad
  try {
    const rows = await fetchRows()
    if (!rows) return
    const known = new Set(sessions.value.map(s => s.id))
    const comparable = !loading.value && !error.value
    const arrived = comparable ? rows.map(s => s.id).filter(id => !known.has(id)) : []
    // Keep earlier ones: their highlight plays once, and a second update mustn't cut it short.
    newIds.value = new Set([...newIds.value, ...arrived])
    sessions.value = rows
    error.value = null
  } catch (e) {
    // With a list on screen, keep it: the live status says it isn't updating.
    if (loading.value) error.value = String(e)
    throw e
  } finally {
    if (!filterLoad) loading.value = false
  }
}

onBeforeUnmount(() => {
  sessionStorage.setItem(SCROLL_KEY, String(window.scrollY))
})

watch(loading, async (isLoading) => {
  if (!isLoading && isInitialLoad) {
    isInitialLoad = false
    const saved = sessionStorage.getItem(SCROLL_KEY)
    if (saved) {
      await nextTick()
      window.scrollTo(0, parseInt(saved, 10))
      sessionStorage.removeItem(SCROLL_KEY)
    }
  }
})

watch([failedOnly, scorerFilter, branchFilter, cwdFilter], onFilterChange)

function open(id: string) {
  router.push(`/sessions/${id}`)
}

function formatDate(iso: string | null) {
  if (!iso) return '—'
  return new Date(iso).toLocaleString()
}
</script>

<template>
  <div class="container" style="padding-top:2rem">
    <div style="display:flex;align-items:baseline;justify-content:space-between;gap:1rem">
      <h1 style="margin-bottom:0.25rem">Coding Agent Safety Monitor</h1>
      <LiveStatus :live="live" />
    </div>
    <p style="color:var(--text-muted);margin-top:0;margin-bottom:1.5rem">
      {{ sessions.length }} session{{ sessions.length !== 1 ? 's' : '' }} shown
    </p>

    <div class="filter-bar card" style="margin-bottom:1.25rem">
      <label class="filter-item">
        <input v-model="failedOnly" type="checkbox">
        Failures only
      </label>
      <label class="filter-item">
        <span class="filter-label">Scorer</span>
        <select v-model="scorerFilter">
          <option v-for="o in SCORER_OPTIONS" :key="o.value" :value="o.value">{{ o.label }}</option>
        </select>
      </label>
      <label class="filter-item">
        <span class="filter-label">Project</span>
        <select v-model="cwdFilter" style="width:16rem">
          <option value="">All projects</option>
          <option v-for="p in projectOptions" :key="p" :value="p">{{ p }}</option>
        </select>
      </label>
      <label class="filter-item">
        <span class="filter-label">Branch</span>
        <input
          v-model="branchFilter"
          type="text"
          placeholder="e.g. main"
          style="width:10rem"
        >
      </label>
    </div>

    <div v-if="loading" style="color:var(--text-muted)">Loading…</div>
    <div v-else-if="error" style="color:var(--fail)">{{ error }}</div>
    <div v-else-if="sessions.length === 0" style="color:var(--text-muted)">
      No sessions match the current filters.
    </div>

    <div v-else class="session-list">
      <div
        v-for="s in sessions"
        :key="s.id"
        :class="['card', 'session-row', { 'session-new': newIds.has(s.id) }]"
        @click="open(s.id)"
      >
        <div class="session-meta">
          <code class="session-id">{{ s.id.slice(0, 8) }}…</code>
          <span class="muted">{{ formatDate(s.ran_at) }}</span>
          <span v-if="s.git_branch" class="branch">⎇ {{ s.git_branch }}</span>
        </div>
        <div v-if="s.cwd" class="muted">{{ s.cwd }}</div>
        <div class="session-status">
          <span :class="['badge', s.total_failures === 0 ? 'badge-pass' : 'badge-fail']">
            {{ s.total_failures === 0 ? '✓ Safe' : `✗ ${s.total_failures} failure${s.total_failures !== 1 ? 's' : ''}` }}
          </span>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.filter-bar {
  display: flex;
  flex-wrap: wrap;
  gap: 1rem;
  align-items: center;
  padding: 0.75rem 1rem;
}
.filter-item {
  display: flex;
  align-items: center;
  gap: 0.4rem;
  font-size: 0.85rem;
  cursor: pointer;
}
.filter-label {
  color: var(--text-muted);
}
select, input[type="text"] {
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: 4px;
  color: inherit;
  font-size: 0.85rem;
  padding: 0.2rem 0.4rem;
}
.session-list { display: flex; flex-direction: column; gap: 0.75rem; }
.session-row {
  cursor: pointer;
  transition: border-color 0.15s;
  display: flex;
  flex-direction: column;
  gap: 0.35rem;
}
.session-new { animation: arrive 4s ease-out; }
@keyframes arrive {
  from { border-color: var(--accent); background: var(--surface2); }
}
.session-row:hover { border-color: var(--accent); }
.session-meta { display: flex; align-items: center; gap: 1rem; }
.session-id { font-size: 0.85rem; color: var(--text-muted); }
.muted { color: var(--text-muted); font-size: 0.85rem; }
.branch { font-size: 0.8rem; color: var(--accent); }
.session-status { margin-top: 0.25rem; }
</style>
