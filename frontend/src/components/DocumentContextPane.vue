<script setup lang="ts">
import { computed, nextTick, ref, watch } from 'vue'
import type { HighlightSegment } from '@/lib/highlight'

interface PaneSample {
  lemma: string
  freq?: number
  word_forms?: string[]
  contextSegments: HighlightSegment[][]
}

const props = defineProps<{
  label: string
  documentName: string
  country?: string | null
  samples: PaneSample[]
  activeLemma?: string | null
  findingLemmas?: string[]
}>()

const filterMode = ref<'all' | 'findings'>('all')
const scroller = ref<HTMLElement | null>(null)

const findingSet = computed(
  () => new Set((props.findingLemmas ?? []).map((lemma) => lemma.toLowerCase())),
)

const visibleSamples = computed(() => {
  const base =
    filterMode.value === 'findings'
      ? props.samples.filter((item) => findingSet.value.has(item.lemma.toLowerCase()))
      : props.samples
  return base.map((item) => {
    const lemmaLower = item.lemma.toLowerCase()
    return {
      ...item,
      differingForms: (item.word_forms ?? []).filter(
        (form) => form && form.toLowerCase() !== lemmaLower,
      ),
    }
  })
})

const activeKey = computed(() => (props.activeLemma ?? '').trim().toLowerCase())

function isActive(lemma: string): boolean {
  return Boolean(activeKey.value) && lemma.toLowerCase() === activeKey.value
}

watch(activeKey, async (key) => {
  if (!key) return
  if (filterMode.value === 'findings' && !findingSet.value.has(key)) {
    filterMode.value = 'all'
  }
  await nextTick()
  const nodes = scroller.value?.querySelectorAll<HTMLElement>('[data-lemma]') ?? []
  const match = Array.from(nodes).find((node) => node.dataset.lemma === key)
  match?.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
})
</script>

<template>
  <div class="flex h-full min-w-0 flex-col">
    <div class="border-b border-slate-200 px-3 py-2">
      <div class="flex items-center gap-2">
        <span
          class="inline-flex h-5 min-w-5 shrink-0 items-center justify-center rounded border border-slate-300 px-1 text-[11px] font-semibold text-slate-700"
        >{{ label }}</span>
        <span class="truncate text-sm font-medium text-slate-800" :title="documentName">
          {{ documentName }}
        </span>
        <span
          v-if="country"
          class="ml-auto shrink-0 rounded border border-slate-200 px-1.5 py-0.5 text-[11px] text-slate-600"
        >{{ country }}</span>
      </div>
      <div class="mt-2 flex flex-wrap items-center gap-1 text-[11px]">
        <button
          type="button"
          class="rounded border px-1.5 py-0.5"
          :class="filterMode === 'all' ? 'border-slate-900 bg-slate-900 text-white' : 'border-slate-200 text-slate-600 hover:border-slate-300'"
          @click="filterMode = 'all'"
        >
          Все
        </button>
        <button
          type="button"
          class="rounded border px-1.5 py-0.5"
          :class="filterMode === 'findings' ? 'border-slate-900 bg-slate-900 text-white' : 'border-slate-200 text-slate-600 hover:border-slate-300'"
          title="Только леммы из пар и регионализмов"
          @click="filterMode = 'findings'"
        >
          Только в находках
        </button>
      </div>
    </div>

    <div ref="scroller" class="flex-1 space-y-2 overflow-y-auto p-3">
      <div
        v-for="item in visibleSamples"
        :key="item.lemma"
        :data-lemma="item.lemma.toLowerCase()"
        class="rounded-md border p-2 transition-colors"
        :class="isActive(item.lemma) ? 'border-slate-900 bg-slate-50' : 'border-slate-200 hover:border-slate-300'"
      >
        <div class="flex items-start justify-between gap-2">
          <span class="wrap-anywhere text-sm font-medium text-slate-800">{{ item.lemma }}</span>
          <span
            v-if="item.freq !== undefined"
            class="shrink-0 text-[11px] tabular-nums text-slate-500"
          >freq {{ item.freq }}</span>
          <span
            v-else
            class="shrink-0 rounded border border-slate-200 px-1.5 py-0.5 text-[11px] text-slate-600"
          >находка</span>
        </div>
        <div
          v-if="item.differingForms.length"
          class="mt-1 flex flex-wrap items-center gap-1 text-[11px] text-slate-600"
        >
          <span
            class="wrap-anywhere rounded border border-slate-200 px-1.5 py-0.5"
            :title="(item.word_forms ?? []).join(', ')"
          >
            ← {{ item.differingForms[0] }}
            <span v-if="item.differingForms.length > 1">+{{ item.differingForms.length - 1 }}</span>
          </span>
        </div>
        <p
          v-for="(segments, idx) in item.contextSegments"
          :key="idx"
          class="wrap-anywhere mt-1 text-xs leading-relaxed text-slate-600"
        >
          <span
            v-for="(seg, sIdx) in segments"
            :key="sIdx"
            :class="seg.highlight ? 'rounded bg-amber-200 px-0.5 text-slate-900' : ''"
          >{{ seg.text }}</span>
        </p>
      </div>
      <p v-if="visibleSamples.length === 0" class="text-xs text-slate-500">
        {{ filterMode === 'findings' ? 'В находках лемм не найдено.' : 'Уникальных лемм не найдено.' }}
      </p>
    </div>
  </div>
</template>
