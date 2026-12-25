<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { Pane, Splitpanes } from 'splitpanes'
import 'splitpanes/dist/splitpanes.css'
import { toast } from 'vue-sonner'
import { Download, LoaderCircle, Save, Search, TriangleAlert } from 'lucide-vue-next'
import { apiV1 } from '@/api/client'
import type {
  CompareJobStartResponse,
  CompareJobStatus,
  CompareResponse,
  SaveCompareResponse,
  UniqueSampleItem,
} from '@/api/types'
import DocumentContextPane from '@/components/DocumentContextPane.vue'
import PageHeader from '@/components/PageHeader.vue'
import { useDocumentsStore } from '@/stores/documents'
import {
  REGION_REVIEW_FLAG,
  divergenceRows,
  filteredRows,
  orthoRows,
  pairRowsFromDictionary,
  pairRowsFromLlm,
  regionalRows,
  regionReviewReason,
  splitLlmForUi,
} from '@/lib/compare'
import { diffHighlight, highlightSegments, type HighlightSegment } from '@/lib/highlight'
import { apiErrorMessage } from '@/lib/errors'

interface PaneSample {
  lemma: string
  freq?: number
  word_forms?: string[]
  contextSegments: HighlightSegment[][]
  fromFindings?: boolean
}

interface ActiveFocus {
  key: string
  lemmaA: string | null
  lemmaB: string | null
}

const docsStore = useDocumentsStore()

const docAId = ref<number | null>(null)
const docBId = ref<number | null>(null)
const useLlm = ref(false)
const limit = ref(0)
const running = ref(false)
const error = ref('')
const errorStage = ref('')
const result = ref<CompareResponse | null>(null)
const jobProgress = ref<CompareJobStatus | null>(null)
const jobId = ref('')
const activeUseLlm = ref(false)
const elapsedSec = ref(0)
const stageStartedElapsed = ref(0)
const cancelRequested = ref(false)
const cancelling = ref(false)
const activeTab = ref<'pairs' | 'ortho' | 'regional' | 'divergence' | 'filtered'>('pairs')
const filterQuery = ref('')
const relationFilter = ref('')
const divergenceSide = ref<'all' | 'A' | 'B'>('all')
const confirmRegion = ref(false)
const saving = ref(false)
const downloading = ref(false)
const activeFocus = ref<ActiveFocus | null>(null)

// --- Асинхронная задача сравнения: polling раз в 800 мс, без WebSocket/SSE ---
const POLL_INTERVAL_MS = 800
const STUCK_HINT_AFTER_SEC = 30
const LLM_STAGES = new Set(['discovery', 'grounding', 'verification'])

let pollTimer: number | null = null
let clockTimer: number | null = null

function clearTimers() {
  if (pollTimer !== null) {
    window.clearTimeout(pollTimer)
    pollTimer = null
  }
  if (clockTimer !== null) {
    window.clearInterval(clockTimer)
    clockTimer = null
  }
}

onMounted(() => {
  void docsStore.ensureLoaded()
})

onBeforeUnmount(clearTimers)

const jobStageLabel = computed(() => jobProgress.value?.stage_label ?? 'В очереди')
const jobPercent = computed(() => jobProgress.value?.percent ?? 0)
const retryAttempt = computed(() => jobProgress.value?.retry_attempt ?? 0)
const retryMax = computed(() => jobProgress.value?.retry_max ?? 0)
const retryWaitSec = computed(() => jobProgress.value?.retry_wait_sec ?? 0)
const retryReason = computed(() => jobProgress.value?.retry_reason ?? '')

const steps = computed(() =>
  activeUseLlm.value
    ? ['Леммы', 'Discovery', 'Контексты', 'Верификация']
    : ['Сравнение'],
)

const currentStepIndex = computed(() => {
  const status = jobProgress.value
  if (!status) return 0
  if (!activeUseLlm.value) return status.stage === 'done' ? 1 : 0
  switch (status.stage) {
    case 'discovery':
      return 1
    case 'grounding':
      return 2
    case 'verification':
      return 3
    case 'done':
      return 4
    default:
      return 0
  }
})

const pulseBar = computed(
  () => LLM_STAGES.has(jobProgress.value?.stage ?? '') && jobProgress.value?.status === 'running',
)

const stuckHint = computed(() => {
  const status = jobProgress.value
  if (!status || status.status !== 'running') return false
  if (!LLM_STAGES.has(status.stage)) return false
  return elapsedSec.value - stageStartedElapsed.value >= STUCK_HINT_AFTER_SEC
})

function stepClass(index: number): string {
  if (index < currentStepIndex.value) return 'bg-slate-100 text-slate-600'
  if (index === currentStepIndex.value) return 'bg-slate-900 text-white'
  return 'bg-slate-50 text-slate-400'
}

function formatElapsed(totalSec: number): string {
  const safe = Math.max(0, Math.floor(totalSec))
  const minutes = String(Math.floor(safe / 60)).padStart(2, '0')
  const seconds = String(safe % 60).padStart(2, '0')
  return `${minutes}:${seconds}`
}

function startClock() {
  if (clockTimer !== null) window.clearInterval(clockTimer)
  clockTimer = window.setInterval(() => {
    elapsedSec.value += 1
  }, 1000)
}

function initialJobStatus(resp: CompareJobStartResponse): CompareJobStatus {
  const now = Date.now() / 1000
  return {
    job_id: resp.job_id,
    status: (resp.status as CompareJobStatus['status']) ?? 'queued',
    stage: 'init',
    stage_label: 'В очереди',
    done: 0,
    total: 0,
    percent: 0,
    retry_attempt: 0,
    retry_max: 0,
    retry_wait_sec: 0,
    retry_reason: '',
    started_at: now,
    updated_at: now,
    elapsed_sec: 0,
    timeout_sec: resp.timeout_sec,
    cancel_requested: false,
    error: null,
    result: null,
  }
}

function applyJobStatus(status: CompareJobStatus) {
  const previousStage = jobProgress.value?.stage
  jobProgress.value = status
  cancelRequested.value = status.cancel_requested
  if (status.status === 'running' && status.stage !== previousStage) {
    stageStartedElapsed.value = Math.ceil(status.elapsed_sec)
  }
}

function finishJobSuccess(status: CompareJobStatus) {
  running.value = false
  clearTimers()
  const response = status.result
  if (!response) {
    error.value = 'Задача завершена без результата'
    errorStage.value = status.stage_label
    return
  }
  result.value = response
  activeTab.value = 'pairs'
  toast.success('Сравнение выполнено')
}

function finishJobError(status: CompareJobStatus) {
  running.value = false
  clearTimers()
  jobProgress.value = status
  errorStage.value = status.stage_label || ''
  error.value = status.error || 'Ошибка сравнения'
  toast.error(`Ошибка сравнения: ${error.value}`)
}

function finishJobCancelled() {
  running.value = false
  clearTimers()
  toast.warning('Сравнение отменено')
}

function schedulePoll(id: string) {
  pollTimer = window.setTimeout(() => {
    void pollJob(id)
  }, POLL_INTERVAL_MS)
}

async function pollJob(id: string) {
  pollTimer = null
  try {
    const { data } = await apiV1.get<CompareJobStatus>(`/compare/jobs/${id}`)
    elapsedSec.value = Math.max(elapsedSec.value, Math.ceil(data.elapsed_sec))
    applyJobStatus(data)
    if (data.status === 'done') {
      finishJobSuccess(data)
      return
    }
    if (data.status === 'error') {
      finishJobError(data)
      return
    }
    if (data.status === 'cancelled') {
      finishJobCancelled()
      return
    }
  } catch (err) {
    running.value = false
    clearTimers()
    errorStage.value = jobProgress.value?.stage_label ?? ''
    error.value = apiErrorMessage(err)
    toast.error(`Ошибка сравнения: ${error.value}`)
    return
  }
  schedulePoll(id)
}

async function cancelJob() {
  const id = jobId.value
  if (!id || cancelRequested.value || cancelling.value) return
  cancelling.value = true
  try {
    await apiV1.post(`/compare/jobs/${id}/cancel`)
    cancelRequested.value = true
  } catch (err) {
    toast.error(`Не удалось отменить: ${apiErrorMessage(err)}`)
  } finally {
    cancelling.value = false
  }
}

const compare = computed(() => result.value?.compare ?? null)
const llmItems = computed(() => result.value?.llm_items ?? null)
const llmUsed = computed(() => llmItems.value !== null)
const split = computed(() => splitLlmForUi(llmItems.value))

const pairRows = computed(() => {
  if (!compare.value) return []
  return llmUsed.value
    ? pairRowsFromLlm(split.value.pairs)
    : pairRowsFromDictionary(compare.value)
})
const ortho = computed(() => (compare.value ? orthoRows(compare.value) : []))
const regional = computed(() =>
  compare.value ? regionalRows(compare.value, split.value.regional) : [],
)
const divergence = computed(() => divergenceRows(result.value))
const filteredList = computed(() => filteredRows(result.value))

const relationTypes = computed(() =>
  Array.from(new Set(pairRows.value.map((row) => row.relation_type).filter(Boolean))).sort(),
)

const findingLemmasA = computed(() =>
  Array.from(
    new Set([
      ...pairRows.value.map((row) => row.lemma_a),
      ...regional.value.filter((row) => row.side === 'A').map((row) => row.lemma),
    ]),
  ),
)
const findingLemmasB = computed(() =>
  Array.from(
    new Set([
      ...pairRows.value.map((row) => row.lemma_b),
      ...regional.value.filter((row) => row.side === 'B').map((row) => row.lemma),
    ]),
  ),
)

function buildPaneSamples(
  samples: UniqueSampleItem[] | undefined,
  extraLemmas: string[],
): PaneSample[] {
  const items: PaneSample[] = (samples ?? []).map((item) => ({
    ...item,
    contextSegments: (item.contexts ?? []).map((context) =>
      highlightSegments(context, [item.lemma, ...(item.word_forms ?? [])]),
    ),
  }))
  const seen = new Set(items.map((item) => item.lemma.toLowerCase()))
  for (const lemma of extraLemmas) {
    const clean = (lemma ?? '').trim()
    if (!clean) continue
    const key = clean.toLowerCase()
    if (seen.has(key)) continue
    seen.add(key)
    items.push({ lemma: clean, contextSegments: [], fromFindings: true })
  }
  return items
}

const samplesA = computed(() =>
  buildPaneSamples(compare.value?.unique_a_sample, [
    ...findingLemmasA.value,
    ...ortho.value.map((row) => row.word_a),
  ]),
)
const samplesB = computed(() =>
  buildPaneSamples(compare.value?.unique_b_sample, [
    ...findingLemmasB.value,
    ...ortho.value.map((row) => row.word_b),
  ]),
)

const normalizedFilter = computed(() => filterQuery.value.trim().toLowerCase())

function matches(values: Array<string | number | null | undefined>, query: string): boolean {
  if (!query) return true
  return values.some((value) => String(value ?? '').toLowerCase().includes(query))
}

const filteredPairs = computed(() =>
  pairRows.value
    .filter((row) =>
      matches(
        [row.lemma_a, row.lemma_b, row.relation_type, row.concept, row.meaning, row.comment],
        normalizedFilter.value,
      ),
    )
    .filter((row) => !relationFilter.value || row.relation_type === relationFilter.value),
)
const filteredOrtho = computed(() =>
  ortho.value.filter((row) => matches([row.word_a, row.word_b], normalizedFilter.value)),
)
const filteredRegional = computed(() =>
  regional.value.filter((row) =>
    matches([row.lemma, row.meaning, row.country, row.comment, row.side], normalizedFilter.value),
  ),
)
const filteredDivergence = computed(() =>
  divergence.value
    .filter((row) => divergenceSide.value === 'all' || row.side === divergenceSide.value)
    .filter((row) =>
      matches(
        [row.lemma, row.pos, row.side, row.freq_own, row.freq_other, row.ratio],
        normalizedFilter.value,
      ),
    ),
)
const filteredRejected = computed(() =>
  filteredList.value.filter((row) =>
    matches(
      [row.lemma_a, row.lemma_b, row.lemma, row.type, row.relation_type, row.country, row.meaning, row.comment],
      normalizedFilter.value,
    ),
  ),
)

const pairsWithSegments = computed(() =>
  filteredPairs.value.map((row, index) => ({
    ...row,
    key: `pair-${row.lemma_a}-${row.lemma_b}-${index}`,
    contextASegments: highlightSegments(row.context_a, [row.lemma_a]),
    contextBSegments: highlightSegments(row.context_b, [row.lemma_b]),
  })),
)
const orthoWithDiff = computed(() =>
  filteredOrtho.value.map((row, index) => ({
    ...row,
    key: `ortho-${row.word_a}-${row.word_b}-${index}`,
    diff: diffHighlight(row.word_a, row.word_b),
  })),
)
const regionalWithKeys = computed(() =>
  filteredRegional.value.map((row, index) => ({
    ...row,
    key: `regional-${row.side}-${row.lemma}-${index}`,
  })),
)
const divergenceWithKeys = computed(() =>
  filteredDivergence.value.map((row, index) => ({
    ...row,
    key: `div-${row.side}-${row.lemma}-${index}`,
  })),
)
const rejectedWithKeys = computed(() =>
  filteredRejected.value.map((row, index) => ({
    ...row,
    key: `rej-${row.lemma_a}-${row.lemma_b}-${row.lemma}-${index}`,
  })),
)

const countryA = computed(() => compare.value?.doc_a.country ?? null)
const countryB = computed(() => compare.value?.doc_b.country ?? null)
const flaggedItems = computed(() => {
  const items = llmItems.value
  if (!items) return []
  return items.filter((item) => regionReviewReason(item, countryA.value, countryB.value))
})

const saveDisabledReason = computed(() => {
  if (!llmItems.value || llmItems.value.length === 0) {
    return 'LLM-результатов нет — сохранять нечего'
  }
  if (flaggedItems.value.length > 0 && !confirmRegion.value) {
    return 'Подтвердите региональную привязку помеченных элементов'
  }
  return ''
})

const saveDisabled = computed(() => saving.value || Boolean(saveDisabledReason.value))

function swapDocuments() {
  const previousA = docAId.value
  docAId.value = docBId.value
  docBId.value = previousA
  activeFocus.value = null
}

function focusFinding(key: string, lemmaA: string | null, lemmaB: string | null) {
  activeFocus.value = { key, lemmaA, lemmaB }
}

async function runCompare() {
  if (!docAId.value || !docBId.value) {
    toast.warning('Выберите документы A и B')
    return
  }
  if (docAId.value === docBId.value) {
    toast.warning('Выберите два разных документа')
    return
  }
  if (running.value) return
  running.value = true
  error.value = ''
  errorStage.value = ''
  confirmRegion.value = false
  filterQuery.value = ''
  relationFilter.value = ''
  activeFocus.value = null
  result.value = null
  jobProgress.value = null
  jobId.value = ''
  activeUseLlm.value = useLlm.value
  elapsedSec.value = 0
  stageStartedElapsed.value = 0
  cancelRequested.value = false
  cancelling.value = false
  clearTimers()
  try {
    const { data } = await apiV1.post<CompareJobStartResponse>('/compare/jobs', {
      doc_a_id: docAId.value,
      doc_b_id: docBId.value,
      use_llm: useLlm.value,
      limit: Number(limit.value) || 0,
    })
    jobId.value = data.job_id
    jobProgress.value = initialJobStatus(data)
    startClock()
    schedulePoll(data.job_id)
  } catch (err) {
    running.value = false
    clearTimers()
    error.value = apiErrorMessage(err)
    toast.error(`Ошибка сравнения: ${error.value}`)
  }
}

async function downloadXlsx() {
  if (!result.value) return
  downloading.value = true
  try {
    const response = await apiV1.get<Blob>(
      `/compare/${result.value.run_id}/export.xlsx`,
      { responseType: 'blob' },
    )
    const blob = new Blob([response.data], {
      type: 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
    })
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = `comparison_${result.value.run_id.slice(0, 8)}.xlsx`
    document.body.appendChild(link)
    link.click()
    link.remove()
    URL.revokeObjectURL(url)
    toast.success('Отчёт .xlsx скачан')
  } catch (err) {
    toast.error(`Не удалось скачать .xlsx: ${apiErrorMessage(err)}`)
  } finally {
    downloading.value = false
  }
}

async function saveToDictionary() {
  const current = result.value
  const items = llmItems.value
  if (!current || !items || items.length === 0) {
    toast.warning('LLM-результатов нет — сохранять нечего')
    return
  }
  if (flaggedItems.value.length > 0 && !confirmRegion.value) {
    toast.warning('Подтвердите региональную привязку помеченных элементов')
    return
  }
  saving.value = true
  try {
    const { data } = await apiV1.post<SaveCompareResponse>('/compare/save', {
      run_id: current.run_id,
      items,
      region_confirmed: confirmRegion.value && flaggedItems.value.length > 0,
    })
    toast.success(
      `Сохранено: сравнения ${data.comparison_results}, пары ${data.lexical_pairs}, ` +
        `сдвиги ${data.semantic_shifts}, регионализмы ${data.regional_dictionary}`,
    )
  } catch (err) {
    toast.error(`Ошибка сохранения: ${apiErrorMessage(err)}`)
  } finally {
    saving.value = false
  }
}

function selectTab(tab: 'pairs' | 'ortho' | 'regional' | 'divergence' | 'filtered') {
  activeTab.value = tab
  filterQuery.value = ''
  relationFilter.value = ''
  divergenceSide.value = 'all'
  activeFocus.value = null
}
</script>

<template>
  <div class="space-y-4">
    <PageHeader
      title="Сравнение документов"
      subtitle="DE / AT / CH: пары A↔B, орфография ß↔ss, регионализмы."
    />

    <section class="rounded-xl border border-hairline bg-white">
      <div class="flex flex-nowrap items-center gap-2 overflow-x-auto px-3 py-2.5">
        <label class="flex min-w-[190px] flex-1 items-center gap-2 text-xs text-slate-500">
          <span class="shrink-0 font-medium text-slate-600">A</span>
          <select
            v-model="docAId"
            class="h-9 min-w-0 flex-1 rounded-md border border-slate-200 bg-white px-2 text-sm text-slate-700"
          >
            <option :value="null">выберите документ…</option>
            <option v-for="doc in docsStore.items" :key="doc.id" :value="doc.id">
              {{ doc.display_name }}{{ doc.country ? ` (${doc.country})` : '' }}
            </option>
          </select>
        </label>
        <button
          type="button"
          class="inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-md border border-slate-200 text-base text-slate-600 hover:bg-slate-50"
          title="Поменять A и B"
          aria-label="Поменять A и B"
          @click="swapDocuments"
        >
          ⇄
        </button>
        <label class="flex min-w-[190px] flex-1 items-center gap-2 text-xs text-slate-500">
          <span class="shrink-0 font-medium text-slate-600">B</span>
          <select
            v-model="docBId"
            class="h-9 min-w-0 flex-1 rounded-md border border-slate-200 bg-white px-2 text-sm text-slate-700"
          >
            <option :value="null">выберите документ…</option>
            <option v-for="doc in docsStore.items" :key="doc.id" :value="doc.id">
              {{ doc.display_name }}{{ doc.country ? ` (${doc.country})` : '' }}
            </option>
          </select>
        </label>
        <span class="hidden h-6 w-px bg-slate-200 sm:block" aria-hidden="true"></span>
        <label class="inline-flex items-center gap-2 text-xs text-slate-600">
          <input v-model="useLlm" type="checkbox" class="h-4 w-4 rounded border-slate-300" />
          LLM-проверка
        </label>
        <label
          class="inline-flex items-center gap-2 text-xs text-slate-500"
          title="Лимит терминов на сторону (0 = Авто, до 600)"
        >
          Лимит
          <input
            v-model.number="limit"
            type="number"
            min="0"
            max="600"
            :disabled="!useLlm"
            class="h-9 w-20 rounded-md border border-slate-200 bg-white px-2 text-sm tabular-nums text-slate-700 disabled:bg-slate-100"
          />
        </label>
        <button
          type="button"
          class="inline-flex h-9 shrink-0 items-center gap-2 rounded-md bg-slate-900 px-4 text-sm font-medium text-white hover:bg-slate-800 disabled:opacity-50"
          :disabled="running"
          @click="runCompare"
        >
          <LoaderCircle v-if="running" class="h-4 w-4 animate-spin" />
          Запустить сравнение
        </button>
      </div>
      <div
        v-if="running"
        class="space-y-2 border-t border-slate-100 px-3 py-2.5"
      >
        <div class="flex flex-wrap items-center gap-2 text-xs">
          <span class="font-medium text-slate-700">{{ jobStageLabel }}</span>
          <span class="tabular-nums text-slate-500">{{ jobPercent }}%</span>
          <span class="tabular-nums text-slate-500">Прошло: {{ formatElapsed(elapsedSec) }}</span>
          <button
            v-if="jobId && !cancelRequested"
            type="button"
            class="ml-auto inline-flex h-7 shrink-0 items-center rounded-md border border-slate-200 px-2.5 text-xs font-medium text-slate-600 hover:bg-slate-50 disabled:opacity-50"
            :disabled="cancelling"
            @click="cancelJob"
          >
            {{ cancelling ? 'Отменяем…' : 'Отменить' }}
          </button>
          <span v-else-if="cancelRequested" class="ml-auto text-xs text-slate-500">
            Отмена запрошена…
          </span>
        </div>
        <div class="h-1.5 w-full overflow-hidden rounded-full bg-slate-100">
          <div
            class="h-full rounded-full bg-slate-900 transition-all"
            :class="pulseBar ? 'animate-pulse' : ''"
            :style="{ width: `${jobPercent}%` }"
          />
        </div>
        <ol class="flex flex-wrap items-center gap-1.5 text-[11px]">
          <li v-for="(step, idx) in steps" :key="step" class="flex items-center gap-1.5">
            <span class="rounded px-1.5 py-0.5" :class="stepClass(idx)">{{ step }}</span>
            <span v-if="idx < steps.length - 1" class="text-slate-300" aria-hidden="true">→</span>
          </li>
        </ol>
        <p
          v-if="retryAttempt > 0"
          class="rounded border border-amber-200 bg-amber-50 px-2 py-1.5 text-[11px] text-amber-900"
        >
          Повтор запроса к LLM (попытка {{ retryAttempt }}/{{ retryMax }}, пауза
          {{ retryWaitSec }} с): {{ retryReason }}
        </p>
        <p v-if="stuckHint" class="text-[11px] text-slate-500">Ожидаем ответ LLM…</p>
      </div>
      <div
        v-if="error"
        class="flex flex-wrap items-center gap-2 border-t border-rose-100 bg-rose-50 px-3 py-2 text-sm text-rose-700"
      >
        <div class="min-w-0 flex-1">
          <p class="wrap-anywhere">{{ error }}</p>
          <p v-if="errorStage" class="text-[11px] text-rose-600">{{ errorStage }}</p>
        </div>
        <button
          type="button"
          class="inline-flex h-8 shrink-0 items-center rounded-md border border-rose-200 bg-white px-3 text-xs font-medium text-rose-700 hover:bg-rose-100 disabled:opacity-50"
          :disabled="running"
          @click="runCompare"
        >
          Повторить
        </button>
      </div>
    </section>

    <div v-if="compare" class="space-y-4">
      <div class="grid grid-cols-2 divide-slate-200 rounded-xl border border-slate-200 bg-white sm:grid-cols-4 sm:divide-x">
        <div class="px-4 py-2.5">
          <div class="text-[11px] uppercase tracking-wide text-slate-500">Общих</div>
          <div class="mt-0.5 text-lg font-semibold tabular-nums text-slate-800">
            {{ compare.shared_total }}
          </div>
        </div>
        <div class="px-4 py-2.5">
          <div class="text-[11px] uppercase tracking-wide text-slate-500">Уникальных A</div>
          <div class="mt-0.5 text-lg font-semibold tabular-nums text-slate-800">
            {{ compare.unique_a_total }}
          </div>
        </div>
        <div class="px-4 py-2.5">
          <div class="text-[11px] uppercase tracking-wide text-slate-500">Уникальных B</div>
          <div class="mt-0.5 text-lg font-semibold tabular-nums text-slate-800">
            {{ compare.unique_b_total }}
          </div>
        </div>
        <div class="px-4 py-2.5">
          <div class="text-[11px] uppercase tracking-wide text-slate-500">Находок P/O/R</div>
          <div class="mt-0.5 text-lg font-semibold tabular-nums text-slate-800">
            {{ pairRows.length }} / {{ ortho.length }} / {{ regional.length }}
          </div>
        </div>
      </div>

      <div class="h-[660px] overflow-hidden rounded-xl border border-slate-200 bg-white">
        <Splitpanes class="h-full">
          <Pane :size="24" min-size="12">
            <DocumentContextPane
              label="A"
              :document-name="compare.doc_a.display_name"
              :country="compare.doc_a.country"
              :samples="samplesA"
              :active-lemma="activeFocus?.lemmaA ?? null"
              :finding-lemmas="findingLemmasA"
            />
          </Pane>
          <Pane :size="24" min-size="12">
            <DocumentContextPane
              label="B"
              :document-name="compare.doc_b.display_name"
              :country="compare.doc_b.country"
              :samples="samplesB"
              :active-lemma="activeFocus?.lemmaB ?? null"
              :finding-lemmas="findingLemmasB"
            />
          </Pane>
          <Pane :size="52" min-size="30">
            <div class="flex h-full min-w-0 flex-col">
              <div class="flex flex-wrap items-center gap-2 border-b border-slate-200 px-3 py-2">
                <button
                  type="button"
                  class="inline-flex h-8 items-center gap-2 rounded-md border border-slate-200 px-3 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
                  :disabled="downloading || !result"
                  :title="result ? 'Скачать XLSX-отчёт из кэша run_id' : 'Сначала выполните сравнение'"
                  @click="downloadXlsx"
                >
                  <LoaderCircle v-if="downloading" class="h-4 w-4 animate-spin" />
                  <Download v-else class="h-4 w-4" />
                  {{ downloading ? 'Готовим .xlsx…' : 'Скачать .xlsx' }}
                </button>
                <button
                  type="button"
                  class="inline-flex h-8 items-center gap-2 rounded-md bg-slate-900 px-3 text-xs font-medium text-white hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-50"
                  :disabled="saveDisabled"
                  :title="saveDisabledReason || 'Сохранить подтверждённые находки в справочники БД'"
                  @click="saveToDictionary"
                >
                  <LoaderCircle v-if="saving" class="h-4 w-4 animate-spin" />
                  <Save v-else class="h-4 w-4" />
                  {{ saving ? 'Сохраняем…' : 'Сохранить в словарь БД' }}
                </button>
                <div class="relative ml-auto w-44">
                  <Search class="pointer-events-none absolute left-2 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-500" />
                  <input
                    v-model="filterQuery"
                    type="search"
                    placeholder="Поиск по находкам…"
                    class="h-8 w-full rounded-md border border-slate-200 pl-7 pr-2 text-xs text-slate-700"
                  />
                </div>
                <select
                  v-if="activeTab === 'pairs' && relationTypes.length"
                  v-model="relationFilter"
                  class="h-8 rounded-md border border-slate-200 bg-white px-2 text-xs text-slate-700"
                  aria-label="Фильтр по типу связи"
                >
                  <option value="">Все типы</option>
                  <option v-for="type in relationTypes" :key="type" :value="type">{{ type }}</option>
                </select>
              </div>
              <p
                v-if="saveDisabledReason"
                class="border-b border-slate-100 px-3 py-1.5 text-[11px] text-slate-500"
              >
                {{ saveDisabledReason }}
              </p>

              <div v-if="flaggedItems.length > 0" class="border-b border-amber-200 bg-amber-50 px-3 py-2">
                <div class="flex items-start gap-2 text-xs text-amber-900">
                  <TriangleAlert class="mt-0.5 h-4 w-4 shrink-0" />
                  <div>
                    <p>
                      Элементов с пометкой «{{ REGION_REVIEW_FLAG }}»: {{ flaggedItems.length }}.
                      Ложный регионализм не должен попадать в словарь без проверки.
                    </p>
                    <label class="mt-1 inline-flex items-center gap-2">
                      <input
                        v-model="confirmRegion"
                        type="checkbox"
                        class="h-4 w-4 rounded border-amber-300"
                      />
                      Подтверждаю региональную привязку помеченных элементов ({{ flaggedItems.length }})
                    </label>
                  </div>
                </div>
              </div>

              <div class="flex gap-4 border-b border-slate-200 px-3 text-xs">
                <button
                  type="button"
                  class="-mb-px border-b-2 px-1 py-2"
                  :class="activeTab === 'pairs' ? 'border-slate-900 font-medium text-slate-900' : 'border-transparent text-slate-500 hover:text-slate-800'"
                  @click="selectTab('pairs')"
                >
                  Пары A↔B <span class="ml-1 tabular-nums text-slate-500">{{ pairRows.length }}</span>
                </button>
                <button
                  type="button"
                  class="-mb-px border-b-2 px-1 py-2"
                  :class="activeTab === 'ortho' ? 'border-slate-900 font-medium text-slate-900' : 'border-transparent text-slate-500 hover:text-slate-800'"
                  @click="selectTab('ortho')"
                >
                  Орфография ß↔ss <span class="ml-1 tabular-nums text-slate-500">{{ ortho.length }}</span>
                </button>
                <button
                  type="button"
                  class="-mb-px border-b-2 px-1 py-2"
                  :class="activeTab === 'regional' ? 'border-slate-900 font-medium text-slate-900' : 'border-transparent text-slate-500 hover:text-slate-800'"
                  @click="selectTab('regional')"
                >
                  Регионализмы <span class="ml-1 tabular-nums text-slate-500">{{ regional.length }}</span>
                </button>
                <button
                  type="button"
                  class="-mb-px border-b-2 px-1 py-2"
                  :class="activeTab === 'divergence' ? 'border-slate-900 font-medium text-slate-900' : 'border-transparent text-slate-500 hover:text-slate-800'"
                  @click="selectTab('divergence')"
                >
                  Расхождение <span class="ml-1 tabular-nums text-slate-500">{{ divergence.length }}</span>
                </button>
                <button
                  type="button"
                  class="-mb-px border-b-2 px-1 py-2"
                  :class="activeTab === 'filtered' ? 'border-slate-900 font-medium text-slate-900' : 'border-transparent text-slate-500 hover:text-slate-800'"
                  @click="selectTab('filtered')"
                >
                  Отсеяно <span class="ml-1 tabular-nums text-slate-500">{{ filteredList.length }}</span>
                </button>
              </div>

              <div class="flex-1 overflow-y-auto p-3">
                <div v-if="activeTab === 'pairs'" class="space-y-2">
                  <div
                    v-for="row in pairsWithSegments"
                    :key="row.key"
                    class="cursor-pointer rounded-lg border p-3 transition-colors"
                    :class="activeFocus?.key === row.key ? 'border-slate-900 bg-slate-50' : 'border-slate-200 hover:border-slate-300'"
                    @click="focusFinding(row.key, row.lemma_a, row.lemma_b)"
                  >
                    <div class="flex flex-wrap items-start justify-between gap-2">
                      <div class="flex flex-wrap items-center gap-2">
                        <span class="wrap-anywhere text-sm font-semibold text-slate-900">{{ row.lemma_a }}</span>
                        <span class="text-slate-500">↔</span>
                        <span class="wrap-anywhere text-sm font-semibold text-slate-900">{{ row.lemma_b }}</span>
                      </div>
                      <div class="flex flex-wrap items-center gap-1.5">
                        <span
                          v-if="row.relation_type"
                          class="rounded border border-slate-200 px-1.5 py-0.5 text-[11px] text-slate-600"
                        >{{ row.relation_type }}</span>
                        <span
                          v-if="row.confidence !== ''"
                          class="rounded border border-slate-200 px-1.5 py-0.5 text-[11px] tabular-nums text-slate-600"
                        >conf {{ row.confidence }}</span>
                        <button
                          type="button"
                          class="rounded border border-slate-200 px-1.5 py-0.5 text-[11px] font-medium text-slate-700 hover:bg-white"
                          @click.stop="focusFinding(row.key, row.lemma_a, row.lemma_b)"
                        >
                          Показать в тексте
                        </button>
                      </div>
                    </div>
                    <p v-if="row.concept || row.meaning" class="mt-1 text-xs text-slate-600">
                      <span v-if="row.concept" class="font-medium text-slate-800">{{ row.concept }}</span>
                      <span v-if="row.concept && row.meaning"> — </span>
                      <span v-if="row.meaning" class="wrap-anywhere">{{ row.meaning }}</span>
                    </p>
                    <p v-if="row.comment" class="wrap-anywhere mt-1 text-xs text-slate-500">{{ row.comment }}</p>
                    <div class="mt-2 grid gap-2 md:grid-cols-2">
                      <div class="rounded-md border border-slate-200 bg-slate-50 p-2">
                        <div class="mb-1 flex items-center gap-1.5 text-[11px] text-slate-600">
                          <span class="font-semibold text-slate-700">A</span>
                          <span v-if="countryA" class="rounded border border-slate-200 px-1.5 py-0.5">{{ countryA }}</span>
                        </div>
                        <p v-if="row.context_a" class="wrap-anywhere text-xs leading-relaxed text-slate-700">
                          <span
                            v-for="(seg, sIdx) in row.contextASegments"
                            :key="sIdx"
                            :class="seg.highlight ? 'rounded bg-amber-200 px-0.5 text-slate-900' : ''"
                          >{{ seg.text }}</span>
                        </p>
                        <p v-else class="text-xs text-slate-500">Контекст не найден.</p>
                      </div>
                      <div class="rounded-md border border-slate-200 bg-slate-50 p-2">
                        <div class="mb-1 flex items-center gap-1.5 text-[11px] text-slate-600">
                          <span class="font-semibold text-slate-700">B</span>
                          <span v-if="countryB" class="rounded border border-slate-200 px-1.5 py-0.5">{{ countryB }}</span>
                        </div>
                        <p v-if="row.context_b" class="wrap-anywhere text-xs leading-relaxed text-slate-700">
                          <span
                            v-for="(seg, sIdx) in row.contextBSegments"
                            :key="sIdx"
                            :class="seg.highlight ? 'rounded bg-amber-200 px-0.5 text-slate-900' : ''"
                          >{{ seg.text }}</span>
                        </p>
                        <p v-else class="text-xs text-slate-500">Контекст не найден.</p>
                      </div>
                    </div>
                  </div>
                  <p v-if="pairsWithSegments.length === 0" class="text-xs text-slate-500">
                    Подтверждённых пар A ↔ B не найдено.
                  </p>
                </div>

                <div v-else-if="activeTab === 'ortho'" class="space-y-2">
                  <p class="text-xs text-slate-500">
                    Детерминированные пары ß ↔ ss (в LLM не отправляются); отличия подсвечены.
                  </p>
                  <div
                    v-for="row in orthoWithDiff"
                    :key="row.key"
                    class="cursor-pointer rounded-lg border p-3 transition-colors"
                    :class="activeFocus?.key === row.key ? 'border-slate-900 bg-slate-50' : 'border-slate-200 hover:border-slate-300'"
                    @click="focusFinding(row.key, row.word_a, row.word_b)"
                  >
                    <div class="flex flex-wrap items-center gap-2 text-sm">
                      <span class="wrap-anywhere font-medium text-slate-900">
                        <span
                          v-for="(seg, sIdx) in row.diff.a"
                          :key="sIdx"
                          :class="seg.highlight ? 'rounded bg-rose-100 px-0.5 text-slate-900' : ''"
                        >{{ seg.text }}</span>
                      </span>
                      <span class="text-slate-500">↔</span>
                      <span class="wrap-anywhere font-medium text-slate-900">
                        <span
                          v-for="(seg, sIdx) in row.diff.b"
                          :key="sIdx"
                          :class="seg.highlight ? 'rounded bg-emerald-100 px-0.5 text-slate-900' : ''"
                        >{{ seg.text }}</span>
                      </span>
                      <span class="rounded border border-slate-200 px-1.5 py-0.5 text-[11px] text-slate-600">
                        {{ row.confidence }}
                      </span>
                      <button
                        type="button"
                        class="ml-auto rounded border border-slate-200 px-1.5 py-0.5 text-[11px] font-medium text-slate-700 hover:bg-white"
                        @click.stop="focusFinding(row.key, row.word_a, row.word_b)"
                      >
                        Показать в тексте
                      </button>
                    </div>
                  </div>
                  <p v-if="orthoWithDiff.length === 0" class="text-xs text-slate-500">
                    Орфографических пар не найдено.
                  </p>
                </div>

                <div v-else-if="activeTab === 'regional'" class="space-y-2">
                  <div
                    v-for="row in regionalWithKeys"
                    :key="row.key"
                    class="cursor-pointer rounded-lg border p-3 transition-colors"
                    :class="activeFocus?.key === row.key ? 'border-slate-900 bg-slate-50' : 'border-slate-200 hover:border-slate-300'"
                    @click="focusFinding(row.key, row.side === 'A' ? row.lemma : null, row.side === 'B' ? row.lemma : null)"
                  >
                    <div class="flex flex-wrap items-center gap-2">
                      <span class="rounded border border-slate-200 px-1.5 py-0.5 text-[11px] font-medium text-slate-600">
                        {{ row.side }}
                      </span>
                      <span class="wrap-anywhere text-sm font-semibold text-slate-900">{{ row.lemma }}</span>
                      <span
                        v-if="row.country"
                        class="rounded border border-slate-200 px-1.5 py-0.5 text-[11px] text-slate-600"
                      >{{ row.country }}</span>
                      <span
                        v-if="row.confidence !== ''"
                        class="rounded border border-slate-200 px-1.5 py-0.5 text-[11px] text-slate-600"
                      >{{ row.confidence }}</span>
                      <button
                        type="button"
                        class="ml-auto rounded border border-slate-200 px-1.5 py-0.5 text-[11px] font-medium text-slate-700 hover:bg-white"
                        @click.stop="focusFinding(row.key, row.side === 'A' ? row.lemma : null, row.side === 'B' ? row.lemma : null)"
                      >
                        Показать в тексте
                      </button>
                    </div>
                    <p v-if="row.meaning" class="wrap-anywhere mt-1 text-xs text-slate-600">{{ row.meaning }}</p>
                    <p v-if="row.comment" class="wrap-anywhere mt-1 text-xs text-slate-500">{{ row.comment }}</p>
                    <p v-if="row.region_review" class="mt-1 inline-flex items-center gap-1 text-xs text-amber-800">
                      <TriangleAlert class="h-3.5 w-3.5" />
                      <span class="wrap-anywhere">{{ row.region_review }}</span>
                    </p>
                  </div>
                  <p v-if="regionalWithKeys.length === 0" class="text-xs text-slate-500">
                    Регионализмов не найдено.
                  </p>
                </div>

                <div v-else-if="activeTab === 'divergence'" class="space-y-2">
                  <p class="text-xs text-slate-500">
                    Односторонние перепредставленные общие термины (NOUN/VERB): слово есть в обоих документах, но сильно перекошено по частоте.
                  </p>
                  <div class="flex gap-1.5 text-[11px]">
                    <button
                      type="button"
                      class="rounded border px-2 py-0.5 font-medium"
                      :class="divergenceSide === 'all' ? 'border-slate-900 bg-slate-900 text-white' : 'border-slate-200 text-slate-600 hover:bg-slate-50'"
                      @click="divergenceSide = 'all'"
                    >Все</button>
                    <button
                      type="button"
                      class="rounded border px-2 py-0.5 font-medium"
                      :class="divergenceSide === 'A' ? 'border-slate-900 bg-slate-900 text-white' : 'border-slate-200 text-slate-600 hover:bg-slate-50'"
                      @click="divergenceSide = 'A'"
                    >A</button>
                    <button
                      type="button"
                      class="rounded border px-2 py-0.5 font-medium"
                      :class="divergenceSide === 'B' ? 'border-slate-900 bg-slate-900 text-white' : 'border-slate-200 text-slate-600 hover:bg-slate-50'"
                      @click="divergenceSide = 'B'"
                    >B</button>
                  </div>
                  <div
                    v-for="row in divergenceWithKeys"
                    :key="row.key"
                    class="rounded-lg border border-slate-200 p-2.5"
                  >
                    <div class="flex flex-wrap items-center gap-2">
                      <span class="rounded border border-slate-200 px-1.5 py-0.5 text-[11px] font-medium text-slate-600">{{ row.side }}</span>
                      <span class="wrap-anywhere text-sm font-semibold text-slate-900">{{ row.lemma }}</span>
                      <span v-if="row.pos" class="rounded border border-slate-200 px-1.5 py-0.5 text-[11px] text-slate-600">{{ row.pos }}</span>
                      <span class="ml-auto tabular-nums text-[11px] text-slate-600">{{ row.freq_own }} : {{ row.freq_other }}</span>
                      <span v-if="row.ratio !== ''" class="rounded border border-slate-200 px-1.5 py-0.5 text-[11px] tabular-nums text-slate-600">×{{ row.ratio }}</span>
                    </div>
                  </div>
                  <p v-if="divergenceWithKeys.length === 0" class="text-xs text-slate-500">
                    Частотных расхождений не найдено.
                  </p>
                </div>

                <div v-else class="space-y-2">
                  <p class="text-xs text-slate-500">
                    Отсеяно детерминированным фильтром (домен/URL, гео) или верификатором — это НЕ grounding-аудит (QA_Rejects).
                  </p>
                  <div
                    v-for="row in rejectedWithKeys"
                    :key="row.key"
                    class="rounded-lg border border-slate-200 p-2.5"
                  >
                    <div class="flex flex-wrap items-center gap-2">
                      <span class="rounded border border-slate-200 px-1.5 py-0.5 text-[11px] font-medium text-slate-600">{{ row.type }}</span>
                      <span class="wrap-anywhere text-sm font-semibold text-slate-900">{{ row.lemma_a || row.lemma }}<template v-if="row.lemma_b"> ↔ {{ row.lemma_b }}</template></span>
                      <span v-if="row.relation_type" class="rounded border border-slate-200 px-1.5 py-0.5 text-[11px] text-slate-600">{{ row.relation_type }}</span>
                      <span v-if="row.country" class="rounded border border-slate-200 px-1.5 py-0.5 text-[11px] text-slate-600">{{ row.country }}</span>
                    </div>
                    <p v-if="row.comment" class="wrap-anywhere mt-1 text-xs text-slate-500">{{ row.comment }}</p>
                  </div>
                  <p v-if="rejectedWithKeys.length === 0" class="text-xs text-slate-500">
                    Отсеянных элементов нет.
                  </p>
                </div>
              </div>
            </div>
          </Pane>
        </Splitpanes>
      </div>
    </div>
  </div>
</template>
