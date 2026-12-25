<script setup lang="ts">
import { computed, onActivated, onMounted, reactive, ref, watch } from 'vue'
import { storeToRefs } from 'pinia'
import { toast } from 'vue-sonner'
import {
  ChevronDown,
  ChevronRight,
  LoaderCircle,
  Play,
  RefreshCw,
  RotateCcw,
  Sparkles,
  TriangleAlert,
} from 'lucide-vue-next'
import { apiV1 } from '@/api/client'
import type {
  DisambiguateStats,
  HitContextDto,
  LlmFilterResult,
  ParameterDto,
  ParameterPayload,
  ParameterStatisticsDto,
  PendingResponse,
  RunPayload,
  RunResultDto,
} from '@/api/types'
import PageHeader from '@/components/PageHeader.vue'
import { useDocumentsStore } from '@/stores/documents'
import { useJobsStore } from '@/stores/jobs'
import { useReferenceStore } from '@/stores/reference'
import { apiErrorMessage, apiErrorStatus } from '@/lib/errors'
import { highlightSegments } from '@/lib/highlight'
import { downloadBlob } from '@/lib/download'

const CUSTOM_QUERY_TYPES = ['LEMMA_SET', 'LEMMA_AND', 'WORD_REGEX', 'TEXT_REGEX']

const LLM_FILTER_HINTS: Record<string, string> = {
  deontic:
    'P1: LLM оставляет только предложения с долженствованием / предписанием (deontische Modalität).',
  possibility:
    'P3: LLM оставляет только предложения с возможностью / вероятностью (эпистемическая модальность).',
  feminine:
    'P9: LLM отделяет реальные феминитивы (-in/-innen) от Berlin, Medizin, Termin и подобных.',
}

type HitWithSegments = HitContextDto & {
  segments: ReturnType<typeof highlightSegments>
}

interface HitGroup {
  word: string
  count: number
  items: HitWithSegments[]
}

const referenceStore = useReferenceStore()
const { parameters: params } = storeToRefs(referenceStore)
const documentsStore = useDocumentsStore()
const jobs = useJobsStore()
const {
  items: documents,
  loaded: documentsLoaded,
  loading: documentsLoading,
} = storeToRefs(documentsStore)
const selectedDocId = ref<number | null>(null)
const selectedCode = ref('')
const stats = ref<ParameterStatisticsDto | null>(null)
const pending = ref<PendingResponse | null>(null)
const loading = ref(false)
const running = ref(false)
const runningAll = computed(() => jobs.matrix.active)
const disambiguating = ref(false)
const filtering = ref(false)
const groupMode = ref<'words' | 'sentences'>('words')
const expandedGroups = ref<Set<string>>(new Set())
const bulkWithLlm = ref(false)
const freqMin = ref(1)
const freqMax = ref(5)
const freqMinLetters = ref(4)
const freqSearch = ref('')

const filterCountry = ref('')
const filterDocument = ref('')
const filterMarker = ref('')
const filterResolution = ref('')

const newParam = reactive({
  code: '',
  name: '',
  query_type: 'LEMMA_SET',
  markers: '',
})
const creating = ref(false)

const selectedParam = computed(
  () => params.value.find((param) => param.code === selectedCode.value) ?? null,
)
const hits = computed<HitContextDto[]>(() => stats.value?.hits ?? [])

function facetCounts(items: HitContextDto[], pick: (item: HitContextDto) => string) {
  const map = new Map<string, number>()
  for (const item of items) {
    const key = pick(item)
    map.set(key, (map.get(key) ?? 0) + 1)
  }
  return Array.from(map.entries())
    .sort((a, b) => a[0].localeCompare(b[0]))
    .map(([value, count]) => ({ value, count }))
}

const countryFacets = computed(() => facetCounts(hits.value, (hit) => hit.country ?? '—'))
const documentFacets = computed(() => facetCounts(hits.value, (hit) => hit.document))
const markerFacets = computed(() => facetCounts(hits.value, (hit) => hit.marker ?? '—'))
const resolutionFacets = computed(
  () => facetCounts(hits.value, (hit) => hit.resolution ?? '—'),
)

const filteredHits = computed(() =>
  hits.value.filter((hit) => {
    if (filterCountry.value && (hit.country ?? '—') !== filterCountry.value) return false
    if (filterDocument.value && hit.document !== filterDocument.value) return false
    if (filterMarker.value && (hit.marker ?? '—') !== filterMarker.value) return false
    if (filterResolution.value && (hit.resolution ?? '—') !== filterResolution.value) {
      return false
    }
    return true
  }),
)

const hitsWithSegments = computed<HitWithSegments[]>(() =>
  filteredHits.value.map((hit) => ({
    ...hit,
    segments: highlightSegments(hit.sentence, [hit.word_form, hit.marker]),
  })),
)

const hasDocument = computed(() => selectedDocId.value !== null)
const selectedDocLabel = computed(
  () => documents.value.find((doc) => doc.id === selectedDocId.value)?.filename ?? '—',
)
const selectedDocCountry = computed(
  () => documents.value.find((doc) => doc.id === selectedDocId.value)?.country ?? '—',
)
const isFreqParam = computed(() => selectedParam.value?.query_type === 'FREQUENCY_RANGE')
const freqWordRows = computed(() => {
  const rows = (stats.value?.by_marker ?? []).map((row) => {
    const parsed = /^(.*?)\s+x\s+(\d+)$/.exec(row.marker)
    return {
      word: parsed ? parsed[1].trim() : row.marker,
      frequency: parsed ? Number(parsed[2]) : 0,
      documents: row.hits,
    }
  })
  return rows.sort((a, b) => b.frequency - a.frequency || a.word.localeCompare(b.word))
})
const filteredFreqRows = computed(() => {
  const query = freqSearch.value.trim().toLowerCase()
  if (!query) return freqWordRows.value
  return freqWordRows.value.filter((row) => row.word.toLowerCase().includes(query))
})
const llmFilter = computed(() => stats.value?.llm_filter ?? null)
const llmFilterHint = computed(() => {
  const mode = llmFilter.value?.mode ?? ''
  return LLM_FILTER_HINTS[mode] ?? ''
})

const groupedHits = computed<HitGroup[]>(() => {
  const groups = new Map<string, HitGroup>()
  for (const hit of hitsWithSegments.value) {
    const word = (hit.word || hit.word_form || hit.marker || '—').trim() || '—'
    let group = groups.get(word)
    if (!group) {
      group = { word, count: 0, items: [] }
      groups.set(word, group)
    }
    group.count += 1
    group.items.push(hit)
  }
  return Array.from(groups.values()).sort(
    (a, b) => b.count - a.count || a.word.localeCompare(b.word),
  )
})

const pendingWithSegments = computed(() =>
  (pending.value?.items ?? []).map((item) => ({
    ...item,
    segments: highlightSegments(item.sentence, [item.word_form, item.marker]),
  })),
)

const maxCountryHits = computed(() =>
  Math.max(1, ...(stats.value?.by_country ?? []).map((row) => row.hits)),
)

function resetFilters() {
  filterCountry.value = ''
  filterDocument.value = ''
  filterMarker.value = ''
  filterResolution.value = ''
}

function resetGroups() {
  expandedGroups.value = new Set()
}

function isGroupOpen(word: string) {
  return expandedGroups.value.has(word)
}

function toggleGroup(word: string) {
  const next = new Set(expandedGroups.value)
  if (next.has(word)) next.delete(word)
  else next.add(word)
  expandedGroups.value = next
}

function documentParams() {
  return selectedDocId.value !== null ? { document_id: selectedDocId.value } : {}
}

function numericOrUndefined(value: number | string): number | undefined {
  const num = Number(value)
  return Number.isFinite(num) ? num : undefined
}

function runPayload(): RunPayload {
  const payload: RunPayload = {}
  if (selectedDocId.value !== null) payload.document_ids = [selectedDocId.value]
  if (isFreqParam.value) {
    payload.min_freq = numericOrUndefined(freqMin.value)
    payload.max_freq = numericOrUndefined(freqMax.value)
    payload.min_letters = numericOrUndefined(freqMinLetters.value)
  }
  return payload
}

function syncSelectedDocument() {
  if (documents.value.length === 0) {
    selectedDocId.value = null
    return
  }
  if (
    selectedDocId.value === null ||
    !documents.value.some((doc) => doc.id === selectedDocId.value)
  ) {
    selectedDocId.value = documents.value[0].id
  }
}

async function loadDocuments(force = false) {
  await documentsStore.ensureLoaded(force)
  syncSelectedDocument()
}

function syncSelectedCode() {
  if (!selectedCode.value || !params.value.some((param) => param.code === selectedCode.value)) {
    selectedCode.value = params.value[0]?.code ?? ''
  }
}

async function loadParameters(force = false) {
  await referenceStore.loadParameters(force)
  syncSelectedCode()
}

async function refreshAll() {
  try {
    await loadDocuments(true)
    await loadParameters(true)
    await loadStats()
  } catch (error) {
    toast.error(`Ошибка обновления: ${apiErrorMessage(error)}`)
  }
}

async function loadPending() {
  if (!selectedCode.value || selectedParam.value?.query_type !== 'SEMANTIC_SHIFT') {
    pending.value = null
    return
  }
  try {
    const { data } = await apiV1.get<PendingResponse>(
      `/pending/${encodeURIComponent(selectedCode.value)}`,
      { params: documentParams() },
    )
    pending.value = data
  } catch (error) {
    pending.value = null
    toast.error(`Не удалось получить очередь P7: ${apiErrorMessage(error)}`)
  }
}

async function loadStats() {
  if (!selectedCode.value || !hasDocument.value) {
    stats.value = null
    pending.value = null
    return
  }
  loading.value = true
  try {
    const { data } = await apiV1.get<ParameterStatisticsDto>(
      `/statistics/${encodeURIComponent(selectedCode.value)}`,
      { params: documentParams() },
    )
    stats.value = data
    await loadPending()
  } catch (error) {
    stats.value = null
    toast.error(`Ошибка загрузки статистики: ${apiErrorMessage(error)}`)
  } finally {
    loading.value = false
  }
}

async function onSelectParam() {
  resetFilters()
  resetGroups()
  await loadStats()
}

async function seedDefaults() {
  try {
    await apiV1.post('/parameters/seed')
    await loadParameters(true)
    await loadStats()
    toast.success('Пресеты P1–P9 созданы')
  } catch (error) {
    toast.error(`Ошибка seed: ${apiErrorMessage(error)}`)
  }
}

async function runSelected() {
  if (!selectedCode.value || !hasDocument.value) return
  running.value = true
  try {
    const { data } = await apiV1.post<RunResultDto>(
      `/run/${encodeURIComponent(selectedCode.value)}`,
      runPayload(),
    )
    toast.success(`${data.parameter}: документов ${data.documents}, попаданий ${data.hits}`)
    resetFilters()
    resetGroups()
    await loadStats()
  } catch (error) {
    toast.error(`Ошибка прогона: ${apiErrorMessage(error)}`)
  } finally {
    running.value = false
  }
}

async function runAll() {
  if (params.value.length === 0) {
    toast.warning('Нет параметров для прогона')
    return
  }
  if (!hasDocument.value) {
    toast.warning('Выберите документ для прогона матрицы')
    return
  }
  if (runningAll.value) return
  resetGroups()
  await jobs.startMatrixRun({
    params: params.value,
    documentId: selectedDocId.value,
    useLlm: bulkWithLlm.value,
    freq: {
      minFreq: numericOrUndefined(freqMin.value) ?? 1,
      maxFreq: numericOrUndefined(freqMax.value) ?? 5,
      minLetters: numericOrUndefined(freqMinLetters.value) ?? 4,
    },
  })
  await loadStats()
}

async function disambiguate() {
  if (!selectedCode.value) return
  disambiguating.value = true
  try {
    const { data } = await apiV1.post<DisambiguateStats>(
      `/disambiguate/${encodeURIComponent(selectedCode.value)}`,
    )
    toast.success(
      `Разбор P7: всего ${data.total}, определено ${data.resolved}, ` +
        `unknown ${data.unknown}, без ответа ${data.failed}`,
    )
    await loadStats()
  } catch (error) {
    toast.error(`Ошибка LLM-разбора: ${apiErrorMessage(error)}`)
  } finally {
    disambiguating.value = false
  }
}

async function runLlmFilter() {
  if (!selectedCode.value) return
  filtering.value = true
  try {
    const { data } = await apiV1.post<LlmFilterResult>(
      `/llm-filter/${encodeURIComponent(selectedCode.value)}`,
      { document_id: selectedDocId.value, batch_size: null },
    )
    const parts = [`осталось ${data.remaining} из ${data.total}`]
    if (data.words !== undefined) parts.push(`уникальных слов: ${data.words}`)
    if (data.failed_batches) parts.push(`сбоев батчей: ${data.failed_batches}`)
    toast.success(`LLM-фильтр ${data.parameter}: ${parts.join(', ')}`)
    resetGroups()
    await loadStats()
  } catch (error) {
    toast.error(`Ошибка LLM-фильтра: ${apiErrorMessage(error)}`)
  } finally {
    filtering.value = false
  }
}

async function resetLlmFilter() {
  if (!selectedCode.value) return
  filtering.value = true
  try {
    const { data } = await apiV1.delete<LlmFilterResult>(
      `/llm-filter/${encodeURIComponent(selectedCode.value)}`,
      { params: documentParams() },
    )
    toast.success(`Фильтр сброшен: возвращено ${data.restored ?? 0} попаданий`)
    resetGroups()
    await loadStats()
  } catch (error) {
    toast.error(`Не удалось сбросить фильтр: ${apiErrorMessage(error)}`)
  } finally {
    filtering.value = false
  }
}

async function createParameter() {
  const code = newParam.code.trim()
  const name = newParam.name.trim()
  const markers = newParam.markers
    .split(',')
    .map((item) => item.trim())
    .filter(Boolean)
  if (!code || !name) {
    toast.warning('Заполните код и название параметра')
    return
  }
  if (markers.length === 0) {
    toast.warning('Укажите хотя бы один маркер через запятую')
    return
  }
  creating.value = true
  try {
    const payload: ParameterPayload = {
      code,
      name,
      query_type: newParam.query_type,
      markers,
    }
    await apiV1.post<ParameterDto>('/parameters', payload)
    toast.success(`Параметр ${code} добавлен`)
    newParam.code = ''
    newParam.name = ''
    newParam.markers = ''
    await loadParameters(true)
    selectedCode.value = code
    await onSelectParam()
  } catch (error) {
    if (apiErrorStatus(error) === 409) {
      toast.error(`Параметр с кодом ${code} уже существует`)
    } else {
      toast.error(`Не удалось сохранить параметр: ${apiErrorMessage(error)}`)
    }
  } finally {
    creating.value = false
  }
}

async function downloadFile(url: string, filename: string, label: string) {
  try {
    const { data } = await apiV1.get<Blob>(url, { responseType: 'blob' })
    downloadBlob(new Blob([data]), filename)
    toast.success(`${label} скачан`)
  } catch (error) {
    toast.error(`Не удалось скачать ${label}: ${apiErrorMessage(error)}`)
  }
}

function downloadParameterCsv() {
  const code = selectedCode.value
  if (!code) return
  void downloadFile(
    `/export/${encodeURIComponent(code)}.csv`,
    `${code.replace(/\//g, '_')}.csv`,
    'CSV параметра',
  )
}

function downloadAllCsv() {
  void downloadFile('/export/all.csv', 'matrix_all.csv', 'CSV всей матрицы')
}

function downloadWorkbook() {
  void downloadFile('/export/workbook.xlsx', 'matrix_workbook.xlsx', 'XLSX всей матрицы')
}

watch(selectedDocId, async (value, previous) => {
  if (value === previous) return
  resetFilters()
  resetGroups()
  await loadStats()
})

let firstActivation = true
onActivated(async () => {
  if (firstActivation) {
    firstActivation = false
    return
  }
  // В фоне мог загрузиться новый документ — обновляем список без сброса
  // выбранного документа, фильтров, раскрытых групп и результатов.
  await documentsStore.fetchAll()
  syncSelectedDocument()
})

onMounted(async () => {
  try {
    await loadDocuments()
    await loadParameters()
    await loadStats()
  } catch (error) {
    toast.error(`Ошибка инициализации: ${apiErrorMessage(error)}`)
  }
})
</script>

<template>
  <div class="space-y-5">
    <PageHeader
      title="Матрица P1–P9"
      subtitle="Прогон параметров по корпусу, статистика по странам и контексты попаданий."
    >
      <template #actions>
        <button
          type="button"
          class="inline-flex h-8 items-center gap-2 rounded-md border border-hairline bg-white px-3 text-xs text-slate-600 hover:bg-slate-50"
          :disabled="loading"
          @click="refreshAll"
        >
          <RefreshCw class="h-3.5 w-3.5" :class="{ 'animate-spin': loading }" />
          Обновить
        </button>
      </template>
    </PageHeader>

    <div v-if="params.length === 0" class="rounded-xl border border-hairline bg-white p-6 text-center">
      <p class="text-sm text-slate-500">Параметры матрицы не найдены.</p>
      <button
        type="button"
        class="mt-3 inline-flex h-9 items-center rounded-md bg-accent px-3 text-sm font-medium text-white hover:bg-accent-hover"
        @click="seedDefaults"
      >
        Создать пресеты P1–P9
      </button>
    </div>

    <div v-else class="space-y-5">
      <section class="rounded-xl border border-hairline bg-white">
        <div class="flex flex-nowrap items-center gap-2 overflow-x-auto px-3 py-2.5">
          <select
            v-model="selectedDocId"
            class="h-9 max-w-[320px] shrink-0 rounded-md border border-hairline bg-white px-2 text-sm text-slate-700 disabled:opacity-50"
            aria-label="Документ"
            :disabled="documents.length === 0"
          >
            <option v-if="documents.length === 0" :value="null">
              {{ documentsLoading ? 'Загрузка документов…' : 'Нет загруженных документов' }}
            </option>
            <option v-for="doc in documents" :key="doc.id" :value="doc.id">
              {{ doc.filename }} · {{ doc.country || '—' }}
            </option>
          </select>
          <select
            v-model="selectedCode"
            class="h-9 min-w-[260px] flex-1 rounded-md border border-hairline bg-white px-2 text-sm text-slate-700"
            aria-label="Параметр матрицы"
            @change="onSelectParam"
          >
            <option v-for="param in params" :key="param.code" :value="param.code">
              {{ param.code }} — {{ param.name }} ({{ param.query_type }})
            </option>
          </select>
          <template v-if="isFreqParam">
            <label class="inline-flex h-9 shrink-0 items-center gap-1 text-xs text-slate-600">
              Частота от
              <input
                v-model.number="freqMin"
                type="number"
                min="0"
                class="h-9 w-16 rounded-md border border-hairline px-2 text-sm tabular-nums text-slate-700"
              />
            </label>
            <label class="inline-flex h-9 shrink-0 items-center gap-1 text-xs text-slate-600">
              до
              <input
                v-model.number="freqMax"
                type="number"
                min="0"
                class="h-9 w-16 rounded-md border border-hairline px-2 text-sm tabular-nums text-slate-700"
              />
            </label>
            <label class="inline-flex h-9 shrink-0 items-center gap-1 text-xs text-slate-600">
              Мин. букв
              <input
                v-model.number="freqMinLetters"
                type="number"
                min="0"
                class="h-9 w-16 rounded-md border border-hairline px-2 text-sm tabular-nums text-slate-700"
              />
            </label>
          </template>
          <button
            type="button"
            class="inline-flex h-9 shrink-0 items-center gap-2 rounded-md bg-accent px-3 text-sm font-medium text-white hover:bg-accent-hover disabled:opacity-50"
            :disabled="running || !hasDocument"
            @click="runSelected"
          >
            <LoaderCircle v-if="running" class="h-4 w-4 animate-spin" />
            <Play v-else class="h-4 w-4" />
            Запустить параметр
          </button>
          <button
            type="button"
            class="inline-flex h-9 shrink-0 items-center gap-2 rounded-md border border-hairline px-3 text-sm text-slate-700 hover:bg-slate-50 disabled:opacity-50"
            :disabled="runningAll || !hasDocument"
            @click="runAll"
          >
            <LoaderCircle v-if="runningAll" class="h-4 w-4 animate-spin" />
            <Play v-else class="h-4 w-4" />
            Вся матрица
          </button>
          <label
            class="inline-flex h-9 shrink-0 items-center gap-1.5 text-xs text-slate-600"
            title="После детерминированного прогона запустить LLM-фильтрацию P1, P3 и P9 по выбранному документу"
          >
            <input
              v-model="bulkWithLlm"
              type="checkbox"
              class="h-4 w-4 rounded border-slate-300"
            />
            + LLM (P1, P3, P9)
          </label>
          <span class="h-6 w-px shrink-0 bg-hairline" aria-hidden="true"></span>
          <button
            type="button"
            class="inline-flex h-9 shrink-0 items-center rounded-md border border-hairline px-3 text-xs text-slate-700 hover:bg-slate-50"
            @click="downloadParameterCsv"
          >
            CSV параметра
          </button>
          <button
            type="button"
            class="inline-flex h-9 shrink-0 items-center rounded-md border border-hairline px-3 text-xs text-slate-700 hover:bg-slate-50"
            @click="downloadAllCsv"
          >
            CSV матрицы
          </button>
          <button
            type="button"
            class="inline-flex h-9 shrink-0 items-center rounded-md border border-hairline px-3 text-xs text-slate-700 hover:bg-slate-50"
            @click="downloadWorkbook"
          >
            XLSX матрицы
          </button>
        </div>
        <div
          v-if="jobs.matrix.active"
          class="space-y-1.5 border-t border-hairline px-3 py-2"
        >
          <div class="flex flex-wrap items-center gap-2 text-xs">
            <LoaderCircle class="h-3.5 w-3.5 shrink-0 animate-spin text-accent" />
            <span class="font-medium text-slate-700">{{ jobs.matrix.message }}</span>
            <span class="tabular-nums text-slate-500">{{ jobs.matrix.percent }}%</span>
            <span class="tabular-nums text-slate-500">
              ({{ jobs.matrix.done }}/{{ jobs.matrix.total }})
            </span>
          </div>
          <div class="h-1.5 w-full overflow-hidden rounded-full bg-slate-100">
            <div
              class="h-full rounded-full bg-accent transition-all"
              :style="{ width: `${jobs.matrix.percent}%` }"
            />
          </div>
          <p v-if="jobs.matrix.detail" class="text-[11px] text-slate-500">
            {{ jobs.matrix.detail }}
          </p>
        </div>
        <p
          v-else-if="jobs.matrix.summary"
          class="border-t border-hairline px-3 py-1.5 text-xs text-slate-500"
        >
          {{ jobs.matrix.summary }}
        </p>
      </section>

      <section
        v-if="documentsLoaded && documents.length === 0"
        class="rounded-xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900"
      >
        В БД нет загруженных документов. Загрузите документ во вкладке «Документы»,
        затем вернитесь на «Матрицу» — расчёт идёт по выбранному документу.
      </section>

      <section class="rounded-xl border border-hairline bg-white p-4">
        <h2 class="mb-3 text-sm font-semibold text-slate-700">Добавить свой параметр</h2>
        <div class="grid gap-2 md:grid-cols-4">
          <input
            v-model="newParam.code"
            type="text"
            placeholder="Код (CUSTOM-01)"
            class="h-9 rounded-md border border-hairline px-3 text-sm text-slate-700"
          />
          <input
            v-model="newParam.name"
            type="text"
            placeholder="Название"
            class="h-9 rounded-md border border-hairline px-3 text-sm text-slate-700"
          />
          <select
            v-model="newParam.query_type"
            class="h-9 rounded-md border border-hairline bg-white px-2 text-sm text-slate-700"
          >
            <option v-for="type in CUSTOM_QUERY_TYPES" :key="type" :value="type">
              {{ type }}
            </option>
          </select>
          <input
            v-model="newParam.markers"
            type="text"
            placeholder="Маркеры через запятую"
            class="h-9 rounded-md border border-hairline px-3 text-sm text-slate-700"
          />
        </div>
        <button
          type="button"
          class="mt-3 inline-flex h-9 items-center gap-2 rounded-md bg-accent px-3 text-sm font-medium text-white hover:bg-accent-hover disabled:opacity-50"
          :disabled="creating"
          @click="createParameter"
        >
          <LoaderCircle v-if="creating" class="h-4 w-4 animate-spin" />
          Сохранить параметр
        </button>
      </section>

      <div v-if="stats && selectedParam" class="space-y-5">
        <div class="grid divide-slate-200 rounded-xl border border-hairline bg-white lg:grid-cols-3 lg:divide-x">
          <section class="p-4">
            <h2 class="mb-3 text-sm font-semibold text-slate-700">Попадания по странам</h2>
            <div v-if="stats.by_country.length" class="space-y-2">
              <div v-for="row in stats.by_country" :key="row.country">
                <div class="flex justify-between text-xs text-slate-600">
                  <span>{{ row.country }}</span>
                  <span class="tabular-nums">{{ row.hits }}</span>
                </div>
                <div class="mt-1 h-1.5 overflow-hidden rounded bg-slate-100">
                  <div
                    class="h-1.5 rounded bg-accent"
                    :style="{ width: `${Math.round((row.hits / maxCountryHits) * 100)}%` }"
                  ></div>
                </div>
              </div>
            </div>
            <p v-else class="text-xs text-slate-500">Попаданий нет — запустите параметр.</p>
          </section>

          <section class="p-4">
            <h2 class="mb-3 text-sm font-semibold text-slate-700">По маркерам</h2>
            <div v-if="stats.by_marker.length" class="space-y-1 text-xs text-slate-600">
              <div
                v-for="row in stats.by_marker.slice(0, 12)"
                :key="row.marker"
                class="flex justify-between gap-2"
              >
                <span class="wrap-anywhere">{{ row.marker }}</span>
                <span class="shrink-0 tabular-nums">{{ row.hits }}</span>
              </div>
            </div>
            <p v-else class="text-xs text-slate-500">Маркеров нет.</p>
          </section>

          <section class="p-4">
            <h2 class="mb-3 text-sm font-semibold text-slate-700">Разрешение вхождений</h2>
            <dl class="space-y-1 text-xs text-slate-600">
              <div class="flex justify-between">
                <dt>rule</dt>
                <dd class="tabular-nums">{{ stats.resolution.rule }}</dd>
              </div>
              <div class="flex justify-between">
                <dt>vector</dt>
                <dd class="tabular-nums">{{ stats.resolution.vector }}</dd>
              </div>
              <div class="flex justify-between">
                <dt>llm</dt>
                <dd class="tabular-nums">{{ stats.resolution.llm }}</dd>
              </div>
              <div class="flex justify-between">
                <dt>llm_pending</dt>
                <dd class="tabular-nums">{{ stats.resolution.llm_pending }}</dd>
              </div>
              <div class="flex justify-between border-t border-slate-100 pt-1 font-medium text-slate-700">
                <dt>всего</dt>
                <dd class="tabular-nums">{{ stats.resolution.total }}</dd>
              </div>
            </dl>
          </section>
        </div>

        <section
          v-if="selectedParam.query_type === 'SEMANTIC_SHIFT'"
          class="rounded-xl border border-amber-200 bg-amber-50 p-4"
        >
          <div class="flex flex-wrap items-center justify-between gap-2">
            <h2 class="flex items-center gap-2 text-sm font-semibold text-amber-900">
              <TriangleAlert class="h-4 w-4" />
              P7 · Спорные вхождения: {{ pending?.total ?? 0 }}
              <span class="rounded border border-amber-300 px-1.5 py-0.5 text-[11px] font-normal">
                {{ (pending?.total ?? 0) > 0 ? 'ожидает LLM-разбора' : 'обработано' }}
              </span>
            </h2>
            <button
              type="button"
              class="inline-flex h-8 items-center gap-2 rounded-md border border-amber-300 bg-white px-3 text-xs font-medium text-amber-900 hover:bg-amber-100 disabled:opacity-50"
              :disabled="disambiguating || (pending?.total ?? 0) === 0"
              @click="disambiguate"
            >
              <LoaderCircle v-if="disambiguating" class="h-4 w-4 animate-spin" />
              Разобрать через LLM
            </button>
          </div>
          <div v-if="pendingWithSegments.length" class="mt-3 space-y-2">
            <div
              v-for="item in pendingWithSegments"
              :key="item.hit_id"
              class="rounded-md border border-amber-200 bg-white p-2 text-xs text-slate-700"
            >
              <p class="wrap-anywhere leading-relaxed">
                <span
                  v-for="(seg, idx) in item.segments"
                  :key="idx"
                  :class="seg.highlight ? 'rounded bg-amber-200 px-0.5 text-slate-900' : ''"
                >{{ seg.text }}</span>
              </p>
              <p class="mt-1 tabular-nums text-slate-500">
                #{{ item.hit_id }} · {{ item.document_country || '—' }} · {{ item.marker || '' }}
              </p>
            </div>
          </div>
          <p v-else class="mt-2 text-xs text-amber-900">
            Спорных вхождений нет — правила и LLM закрыли все случаи.
          </p>
        </section>

        <section
          v-if="llmFilter?.supported"
          class="rounded-xl border border-sky-200 bg-sky-50 p-4"
        >
          <div class="flex flex-wrap items-center justify-between gap-2">
            <h2 class="flex flex-wrap items-center gap-2 text-sm font-semibold text-sky-900">
              <Sparkles class="h-4 w-4" />
              LLM-проверка употребления
              <span class="rounded border border-sky-300 bg-white px-1.5 py-0.5 text-[11px] font-normal tabular-nums">
                осталось {{ llmFilter.remaining }} из {{ llmFilter.total }}
              </span>
              <span
                v-if="llmFilter.rejected > 0"
                class="rounded border border-sky-300 bg-white px-1.5 py-0.5 text-[11px] font-normal tabular-nums"
              >
                отсеяно {{ llmFilter.rejected }}
              </span>
            </h2>
            <div class="flex flex-wrap items-center gap-2">
              <button
                type="button"
                class="inline-flex h-8 items-center gap-2 rounded-md border border-sky-300 bg-white px-3 text-xs font-medium text-sky-900 hover:bg-sky-100 disabled:opacity-50"
                :disabled="filtering || llmFilter.total === 0"
                @click="runLlmFilter"
              >
                <LoaderCircle v-if="filtering" class="h-4 w-4 animate-spin" />
                <Sparkles v-else class="h-4 w-4" />
                Проверить через LLM
              </button>
              <button
                v-if="llmFilter.active"
                type="button"
                class="inline-flex h-8 items-center gap-2 rounded-md border border-sky-300 bg-white px-3 text-xs font-medium text-sky-900 hover:bg-sky-100 disabled:opacity-50"
                :disabled="filtering"
                @click="resetLlmFilter"
              >
                <LoaderCircle v-if="filtering" class="h-4 w-4 animate-spin" />
                <RotateCcw v-else class="h-4 w-4" />
                Сбросить фильтр
              </button>
            </div>
          </div>
          <p v-if="llmFilterHint" class="mt-2 text-xs text-sky-900">{{ llmFilterHint }}</p>
        </section>

        <section class="rounded-xl border border-hairline bg-white">
          <div class="flex flex-nowrap items-center gap-2 overflow-x-auto border-b border-hairline px-3 py-2">
            <select
              v-model="filterCountry"
              class="h-8 shrink-0 rounded-md border border-hairline bg-white px-2 text-xs text-slate-700"
              aria-label="Фильтр по стране"
            >
              <option value="">Страна: все</option>
              <option v-for="facet in countryFacets" :key="facet.value" :value="facet.value">
                {{ facet.value }} ({{ facet.count }})
              </option>
            </select>
            <select
              v-model="filterDocument"
              class="h-8 max-w-52 shrink-0 rounded-md border border-hairline bg-white px-2 text-xs text-slate-700"
              aria-label="Фильтр по документу"
            >
              <option value="">Документ: все</option>
              <option v-for="facet in documentFacets" :key="facet.value" :value="facet.value">
                {{ facet.value }} ({{ facet.count }})
              </option>
            </select>
            <select
              v-model="filterMarker"
              class="h-8 shrink-0 rounded-md border border-hairline bg-white px-2 text-xs text-slate-700"
              aria-label="Фильтр по маркеру"
            >
              <option value="">Маркер: все</option>
              <option v-for="facet in markerFacets" :key="facet.value" :value="facet.value">
                {{ facet.value }} ({{ facet.count }})
              </option>
            </select>
            <select
              v-model="filterResolution"
              class="h-8 shrink-0 rounded-md border border-hairline bg-white px-2 text-xs text-slate-700"
              aria-label="Фильтр по разрешению"
            >
              <option value="">Разрешение: все</option>
              <option v-for="facet in resolutionFacets" :key="facet.value" :value="facet.value">
                {{ facet.value }} ({{ facet.count }})
              </option>
            </select>
            <div class="ml-auto flex shrink-0 items-center gap-2">
              <template v-if="isFreqParam">
                <input
                  v-model="freqSearch"
                  type="search"
                  placeholder="Поиск по слову…"
                  class="h-8 w-52 rounded-md border border-hairline px-2 text-xs text-slate-700"
                  aria-label="Поиск по найденным словам"
                />
                <span class="text-xs tabular-nums text-slate-500">
                  слов: {{ filteredFreqRows.length }} из {{ freqWordRows.length }}
                </span>
              </template>
              <template v-else>
                <div class="flex overflow-hidden rounded-md border border-hairline text-xs">
                  <button
                    type="button"
                    class="h-8 px-2.5"
                    :class="groupMode === 'words' ? 'bg-accent text-white' : 'text-slate-600 hover:bg-slate-50'"
                    @click="groupMode = 'words'"
                  >
                    По словам
                  </button>
                  <button
                    type="button"
                    class="h-8 border-l border-hairline px-2.5"
                    :class="groupMode === 'sentences' ? 'bg-accent text-white' : 'text-slate-600 hover:bg-slate-50'"
                    @click="groupMode = 'sentences'"
                  >
                    Все предложения
                  </button>
                </div>
                <span class="text-xs tabular-nums text-slate-500">
                  показано {{ hitsWithSegments.length }} из {{ hits.length }}
                </span>
              </template>
            </div>
          </div>
          <div v-if="isFreqParam" class="overflow-x-auto">
            <table class="min-w-full divide-y divide-slate-200 text-sm">
              <thead class="bg-slate-50 text-left text-xs uppercase tracking-wide text-slate-500">
                <tr>
                  <th class="px-3 py-1.5 font-medium">Слово / лемма</th>
                  <th class="px-3 py-1.5 font-medium">Частота</th>
                  <th class="px-3 py-1.5 font-medium">Документ</th>
                  <th class="px-3 py-1.5 font-medium">Страна</th>
                </tr>
              </thead>
              <tbody class="divide-y divide-slate-100">
                <tr v-for="row in filteredFreqRows" :key="row.word" class="hover:bg-slate-50">
                  <td class="px-3 py-1.5 font-medium text-slate-700">{{ row.word }}</td>
                  <td class="px-3 py-1.5 tabular-nums text-slate-600">
                    <span class="rounded bg-slate-100 px-1.5 py-0.5 text-xs">
                      {{ row.frequency }}
                    </span>
                  </td>
                  <td class="px-3 py-1.5 text-xs text-slate-600">{{ selectedDocLabel }}</td>
                  <td class="px-3 py-1.5 text-xs text-slate-600">{{ selectedDocCountry }}</td>
                </tr>
              </tbody>
            </table>
            <p v-if="filteredFreqRows.length === 0" class="px-3 py-6 text-sm text-slate-500">
              {{ freqWordRows.length === 0
                ? 'Попаданий нет — запустите параметр.'
                : 'Ничего не найдено по поиску.' }}
            </p>
          </div>
          <div v-else-if="groupMode === 'words'" class="divide-y divide-slate-100">
            <div v-for="group in groupedHits" :key="group.word">
              <button
                type="button"
                class="flex w-full items-center gap-2 px-3 py-2 text-left text-sm hover:bg-slate-50"
                :aria-expanded="isGroupOpen(group.word)"
                @click="toggleGroup(group.word)"
              >
                <ChevronDown
                  v-if="isGroupOpen(group.word)"
                  class="h-4 w-4 shrink-0 text-slate-400"
                />
                <ChevronRight v-else class="h-4 w-4 shrink-0 text-slate-400" />
                <span class="font-medium text-slate-700">{{ group.word }}</span>
                <span class="rounded bg-slate-100 px-1.5 py-0.5 text-xs tabular-nums text-slate-600">
                  {{ group.count }}
                </span>
              </button>
              <div
                v-if="isGroupOpen(group.word)"
                class="space-y-2 border-t border-slate-100 bg-slate-50/60 px-3 py-2"
              >
                <div
                  v-for="(item, idx) in group.items"
                  :key="idx"
                  class="rounded-md border border-hairline bg-white p-2 text-xs text-slate-700"
                >
                  <p class="wrap-anywhere leading-relaxed">
                    <span
                      v-for="(seg, sIdx) in item.segments"
                      :key="sIdx"
                      :class="seg.highlight ? 'rounded bg-amber-200 px-0.5 text-slate-900' : ''"
                    >{{ seg.text }}</span>
                  </p>
                  <p class="mt-1 flex flex-wrap gap-x-2 text-slate-500">
                    <span>{{ item.document }}</span>
                    <span>{{ item.country || '—' }}</span>
                    <span v-if="item.page !== null && item.page !== undefined" class="tabular-nums">
                      стр. {{ item.page }}
                    </span>
                    <span v-if="item.marker">{{ item.marker }}</span>
                    <span v-if="item.word_form">· {{ item.word_form }}</span>
                  </p>
                </div>
              </div>
            </div>
            <p v-if="groupedHits.length === 0" class="px-3 py-6 text-sm text-slate-500">
              Попаданий нет.
            </p>
          </div>
          <div v-else class="overflow-x-auto">
            <table class="min-w-full divide-y divide-slate-200 text-sm">
              <thead class="bg-slate-50 text-left text-xs uppercase tracking-wide text-slate-500">
                <tr>
                  <th class="px-3 py-1.5 font-medium">Документ</th>
                  <th class="px-3 py-1.5 font-medium">Страна</th>
                  <th class="px-3 py-1.5 font-medium">Маркер</th>
                  <th class="px-3 py-1.5 font-medium">Форма</th>
                  <th class="px-3 py-1.5 font-medium">Разрешение</th>
                  <th class="px-3 py-1.5 font-medium">Контекст</th>
                </tr>
              </thead>
              <tbody class="divide-y divide-slate-100">
                <tr
                  v-for="(hit, index) in hitsWithSegments"
                  :key="index"
                  class="align-top hover:bg-slate-50"
                >
                  <td class="px-3 py-1.5 text-slate-700">{{ hit.document }}</td>
                  <td class="px-3 py-1.5 text-slate-600">{{ hit.country || '—' }}</td>
                  <td class="px-3 py-1.5 text-slate-600">{{ hit.marker || '—' }}</td>
                  <td class="px-3 py-1.5 text-slate-600">{{ hit.word_form || '—' }}</td>
                  <td class="px-3 py-1.5 text-slate-600">{{ hit.resolution || '—' }}</td>
                  <td class="wrap-anywhere px-3 py-1.5 text-slate-700">
                    <span
                      v-for="(seg, sIdx) in hit.segments"
                      :key="sIdx"
                      :class="seg.highlight ? 'rounded bg-amber-200 px-0.5 text-slate-900' : ''"
                    >{{ seg.text }}</span>
                  </td>
                </tr>
              </tbody>
            </table>
            <p v-if="hitsWithSegments.length === 0" class="px-3 py-6 text-sm text-slate-500">
              Попаданий нет.
            </p>
          </div>
        </section>
      </div>
    </div>
  </div>
</template>
