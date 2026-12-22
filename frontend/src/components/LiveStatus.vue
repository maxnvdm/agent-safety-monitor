<script setup lang="ts">
defineProps<{ live: boolean }>()
</script>

<template>
  <span
    :class="['live-status', { 'live-off': !live }]"
    role="status"
    :title="live ? 'New results appear here on their own' : 'Can\'t load results from the API right now'"
  >
    <span class="dot" />
    {{ live ? 'Live' : 'Not updating, retrying…' }}
  </span>
</template>

<style scoped>
.live-status {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  color: var(--text-muted);
  font-size: 0.8rem;
  white-space: nowrap;
}
.dot {
  width: 0.5rem;
  height: 0.5rem;
  border-radius: 50%;
  background: var(--pass);
}
.live-off .dot { background: var(--fail); }
</style>
