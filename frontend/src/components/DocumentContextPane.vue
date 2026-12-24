<script setup lang="ts">
import type { HighlightSegment } from '@/lib/highlight'

defineProps<{
  title: string
  documentName: string
  country?: string | null
  samples: Array<{
    lemma: string
    freq?: number
    word_forms?: string[]
    contextSegments: HighlightSegment[][]
  }>
}>()
</script>

<template>
  <div class="flex h-full min-w-0 flex-col">
    <div class="border-b border-slate-200 px-3 py-2">
      <div class="text-sm font-semibold text-slate-800">{{ title }}</div>
      <div class="truncate text-xs text-slate-500">
        {{ documentName }}<span v-if="country"> · {{ country }}</span>
      </div>
    </div>
    <div class="flex-1 space-y-2 overflow-y-auto p-3">
      <div v-for="item in samples" :key="item.lemma" class="rounded-lg border border-slate-100 p-2">
        <div class="flex items-center justify-between gap-2">
          <span class="text-sm font-medium text-slate-800">{{ item.lemma }}</span>
          <span class="text-xs text-slate-400">freq {{ item.freq ?? 0 }}</span>
        </div>
        <div v-if="(item.word_forms?.length ?? 0) > 0" class="mt-1 truncate text-xs text-slate-400">
          {{ (item.word_forms ?? []).join(', ') }}
        </div>
        <p
          v-for="(segments, idx) in item.contextSegments"
          :key="idx"
          class="mt-1 text-xs leading-relaxed text-slate-600"
        >
          <span
            v-for="(seg, sIdx) in segments"
            :key="sIdx"
            :class="seg.highlight ? 'rounded bg-amber-200 px-0.5 text-slate-900' : ''"
          >{{ seg.text }}</span>
        </p>
      </div>
      <p v-if="samples.length === 0" class="text-xs text-slate-500">Уникальных лемм не найдено.</p>
    </div>
  </div>
</template>
