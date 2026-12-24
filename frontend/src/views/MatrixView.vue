<script setup lang="ts">
import { computed, onMounted, reactive, ref } from 'vue'
import { toast } from 'vue-sonner'
import {
  Download,
  FileText,
  ListFilter,
  LoaderCircle,
  Play,
  Plus,
  RefreshCw,
  Search,
  TriangleAlert,
} from 'lucide-vue-next'
import { apiV1 } from '@/api/client'
import type {
  DisambiguateStats,
  HitContextDto,
  ParameterDto,
  ParameterPayload,
  ParameterStatisticsDto,
  PendingResponse,
  RunResultDto,
} from '@/api/types'
import { apiErrorMessage, apiErrorStatus } from '@/lib/errors'
import { highlightSegments } from '@/lib/highlight'
import { downloadBlob } from '@/lib/download'

const CUSTOM_QUERY_TYPES = ['LEMMA_SET', 'LEMMA_AND', 'WORD_REGEX', 'TEXT_REGEX']

const params = ref<ParameterDto[]>([])
const selectedCode = ref('')
const stats = ref<ParameterStatisticsDto | null>(null)
const pending = ref<PendingResponse | null>(null)
const loading = ref(false)
const running = ref(false)
const runningAll = ref(false)
const disambiguating = ref(false)
const progress = ref('')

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

const hitsWithSegments = computed(() =>
  filteredHits.value.map((hit) => ({
    ...hit,
    segments: highlightSegments(hit.sentence, [hit.word_form, hit.marker]),
  })),
)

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

async function loadParameters() {
  const { data } = await apiV1.get<ParameterDto[]>('/parameters')
  params.value = data
  if (!selectedCode.value || !data.some((param) => param.code === selectedCode.value)) {
    selectedCode.value = data[0]?.code ?? ''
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
    )
    pending.value = data
  } catch (error) {
    pending.value = null
    toast.error(`Не удалось получить очередь P7: ${apiErrorMessage(error)}`)
  }
}

async function loadStats() {
  if (!selectedCode.value) {
    stats.value = null
    pending.value = null
    return
  }
  loading.value = true
  try {
    const { data } = await apiV1.get<ParameterStatisticsDto>(
      `/statistics/${encodeURIComponent(selectedCode.value)}`,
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
  await loadStats()
}

async function seedDefaults() {
  try {
    await apiV1.post('/parameters/seed')
    await loadParameters()
    await loadStats()
    toast.success('Пресеты P1–P9 созданы')
  } catch (error) {
    toast.error(`Ошибка seed: ${apiErrorMessage(error)}`)
  }
}

async function runSelected() {
  if (!selectedCode.value) return
  running.value = true
  try {
    const { data } = await apiV1.post<RunResultDto>(
      `/run/${encodeURIComponent(selectedCode.value)}`,
    )
    toast.success(`${data.parameter}: документов ${data.documents}, попаданий ${data.hits}`)
    resetFilters()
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
  runningAll.value = true
  let done = 0
  const errors: string[] = []
  try {
    for (const param of params.value) {
      progress.value = `Прогон ${param.code} (${done + 1}/${params.value.length})…`
      try {
        await apiV1.post<RunResultDto>(`/run/${encodeURIComponent(param.code)}`)
      } catch (error) {
        errors.push(`${param.code}: ${apiErrorMessage(error)}`)
      }
      done += 1
    }
  } finally {
    runningAll.value = false
    progress.value = ''
  }
  if (errors.length) {
    toast.error(`Часть параметров не прогнана: ${errors.join('; ')}`)
  } else {
    toast.success(`Матрица прогнана: параметров ${done}`)
  }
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
    await loadParameters()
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

onMounted(async () => {
  try {
    await loadParameters()
    await loadStats()
  } catch (error) {
    toast.error(`Ошибка инициализации: ${apiErrorMessage(error)}`)
  }
})
</script>

<template>
  <div class="space-y-5">
    <div class="flex flex-wrap items-center justify-between gap-3">
      <div>
        <h1 class="text-lg font-semibold">Матрица P1–P9</h1>
        <p class="text-sm text-slate-500">
          Прогон параметров по корпусу, статистика по странам и контексты попаданий.
        </p>
      </div>
      <button
        type="button"
        class="inline-flex h-9 items-center gap-2 rounded-md border border-slate-200 bg-white px-3 text-sm text-slate-600 hover:bg-slate-50"
        :disabled="loading"
        @click="loadStats"
      >
        <RefreshCw class="h-4 w-4" :class="{ 'animate-spin': loading }" />
        Обновить
      </button>
    </div>

    <div
      v-if="params.length === 0"
      class="rounded-xl border border-slate-200 bg-white p-6 text-center"
    >
      <FileText class="mx-auto h-8 w-8 text-slate-300" />
      <p class="mt-2 text-sm text-slate-500">Параметры матрицы не найдены.</p>
      <button
        type="button"
        class="mt-3 inline-flex h-9 items-center gap-2 rounded-md bg-slate-900 px-3 text-sm font-medium text-white hover:bg-slate-800"
        @click="seedDefaults"
      >
        <Plus class="h-4 w-4" />
        Создать пресеты P1–P9
      </button>
    </div>

    <div v-else class="space-y-5">
      <section class="rounded-xl border border-slate-200 bg-white p-4">
        <div class="grid gap-3 md:grid-cols-[2fr_1fr]">
          <label class="text-xs text-slate-500">
            Параметр
            <select
              v-model="selectedCode"
              class="mt-1 h-9 w-full rounded-md border border-slate-200 bg-white px-2 text-sm text-slate-700"
              @change="onSelectParam"
            >
              <option v-for="param in params" :key="param.code" :value="param.code">
                {{ param.code }} — {{ param.name }} ({{ param.query_type }})
              </option>
            </select>
          </label>
          <div class="flex items-end gap-2">
            <button
              type="button"
              class="inline-flex h-9 flex-1 items-center justify-center gap-2 rounded-md bg-slate-900 px-3 text-sm font-medium text-white hover:bg-slate-800 disabled:opacity-50"
              :disabled="running"
              @click="runSelected"
            >
              <LoaderCircle v-if="running" class="h-4 w-4 animate-spin" />
              <Play v-else class="h-4 w-4" />
              Запустить параметр
            </button>
            <button
              type="button"
              class="inline-flex h-9 flex-1 items-center justify-center gap-2 rounded-md border border-slate-200 px-3 text-sm text-slate-700 hover:bg-slate-50 disabled:opacity-50"
              :disabled="runningAll"
              @click="runAll"
            >
              <LoaderCircle v-if="runningAll" class="h-4 w-4 animate-spin" />
              <Play v-else class="h-4 w-4" />
              Вся матрица
            </button>
          </div>
        </div>
        <p v-if="progress" class="mt-2 text-xs text-slate-500">{{ progress }}</p>
        <div class="mt-3 flex flex-wrap gap-2">
          <button
            type="button"
            class="inline-flex h-8 items-center gap-2 rounded-md border border-slate-200 px-3 text-xs text-slate-700 hover:bg-slate-50"
            @click="downloadParameterCsv"
          >
            <Download class="h-4 w-4" />
            CSV параметра
          </button>
          <button
            type="button"
            class="inline-flex h-8 items-center gap-2 rounded-md border border-slate-200 px-3 text-xs text-slate-700 hover:bg-slate-50"
            @click="downloadAllCsv"
          >
            <Download class="h-4 w-4" />
            CSV всей матрицы
          </button>
          <button
            type="button"
            class="inline-flex h-8 items-center gap-2 rounded-md border border-slate-200 px-3 text-xs text-slate-700 hover:bg-slate-50"
            @click="downloadWorkbook"
          >
            <Download class="h-4 w-4" />
            XLSX всей матрицы
          </button>
        </div>
      </section>

      <section class="rounded-xl border border-slate-200 bg-white p-4">
        <h2 class="mb-3 flex items-center gap-2 text-sm font-semibold text-slate-700">
          <Plus class="h-4 w-4" />
          Добавить свой параметр
        </h2>
        <div class="grid gap-2 md:grid-cols-4">
          <input
            v-model="newParam.code"
            type="text"
            placeholder="Код (CUSTOM-01)"
            class="h-9 rounded-md border border-slate-200 px-3 text-sm text-slate-700"
          />
          <input
            v-model="newParam.name"
            type="text"
            placeholder="Название"
            class="h-9 rounded-md border border-slate-200 px-3 text-sm text-slate-700"
          />
          <select
            v-model="newParam.query_type"
            class="h-9 rounded-md border border-slate-200 bg-white px-2 text-sm text-slate-700"
          >
            <option v-for="type in CUSTOM_QUERY_TYPES" :key="type" :value="type">
              {{ type }}
            </option>
          </select>
          <input
            v-model="newParam.markers"
            type="text"
            placeholder="Маркеры через запятую"
            class="h-9 rounded-md border border-slate-200 px-3 text-sm text-slate-700"
          />
        </div>
        <button
          type="button"
          class="mt-3 inline-flex h-9 items-center gap-2 rounded-md bg-slate-900 px-3 text-sm font-medium text-white hover:bg-slate-800 disabled:opacity-50"
          :disabled="creating"
          @click="createParameter"
        >
          <LoaderCircle v-if="creating" class="h-4 w-4 animate-spin" />
          <Plus v-else class="h-4 w-4" />
          Сохранить параметр
        </button>
      </section>

      <div v-if="stats && selectedParam" class="space-y-5">
        <div class="grid gap-3 lg:grid-cols-3">
          <section class="rounded-xl border border-slate-200 bg-white p-4">
            <h2 class="mb-3 text-sm font-semibold text-slate-700">Попадания по странам</h2>
            <div v-if="stats.by_country.length" class="space-y-2">
              <div v-for="row in stats.by_country" :key="row.country">
                <div class="flex justify-between text-xs text-slate-600">
                  <span>{{ row.country }}</span>
                  <span class="tabular-nums">{{ row.hits }}</span>
                </div>
                <div class="mt-1 h-2 overflow-hidden rounded bg-slate-100">
                  <div
                    class="h-2 rounded bg-slate-700"
                    :style="{ width: `${Math.round((row.hits / maxCountryHits) * 100)}%` }"
                  ></div>
                </div>
              </div>
            </div>
            <p v-else class="text-xs text-slate-500">Попаданий нет — запустите параметр.</p>
          </section>

          <section class="rounded-xl border border-slate-200 bg-white p-4">
            <h2 class="mb-3 text-sm font-semibold text-slate-700">По маркерам</h2>
            <div v-if="stats.by_marker.length" class="space-y-1 text-xs text-slate-600">
              <div
                v-for="row in stats.by_marker.slice(0, 12)"
                :key="row.marker"
                class="flex justify-between gap-2"
              >
                <span class="truncate">{{ row.marker }}</span>
                <span class="tabular-nums">{{ row.hits }}</span>
              </div>
            </div>
            <p v-else class="text-xs text-slate-500">Маркеров нет.</p>
          </section>

          <section class="rounded-xl border border-slate-200 bg-white p-4">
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
            <h2 class="flex items-center gap-2 text-sm font-semibold text-amber-800">
              <Search class="h-4 w-4" />
              Спорные вхождения (P7, llm_pending): {{ pending?.total ?? 0 }}
            </h2>
            <button
              type="button"
              class="inline-flex h-8 items-center gap-2 rounded-md border border-amber-300 bg-white px-3 text-xs font-medium text-amber-800 hover:bg-amber-100 disabled:opacity-50"
              :disabled="disambiguating || (pending?.total ?? 0) === 0"
              @click="disambiguate"
            >
              <LoaderCircle v-if="disambiguating" class="h-4 w-4 animate-spin" />
              <TriangleAlert v-else class="h-4 w-4" />
              Разобрать через LLM
            </button>
          </div>
          <div v-if="pendingWithSegments.length" class="mt-3 space-y-2">
            <div
              v-for="item in pendingWithSegments"
              :key="item.hit_id"
              class="rounded-lg bg-white p-2 text-xs text-slate-700"
            >
              <p class="leading-relaxed">
                <span
                  v-for="(seg, idx) in item.segments"
                  :key="idx"
                  :class="seg.highlight ? 'rounded bg-amber-200 px-0.5 text-slate-900' : ''"
                >{{ seg.text }}</span>
              </p>
              <p class="mt-1 text-slate-400">
                #{{ item.hit_id }} · {{ item.document_country || '—' }} · {{ item.marker || '' }}
              </p>
            </div>
          </div>
          <p v-else class="mt-2 text-xs text-amber-800">
            Спорных вхождений нет — правила закрыли все случаи.
          </p>
        </section>

        <section class="rounded-xl border border-slate-200 bg-white">
          <div class="flex flex-wrap items-center gap-2 border-b border-slate-200 px-4 py-3">
            <ListFilter class="h-4 w-4 text-slate-400" />
            <select
              v-model="filterCountry"
              class="h-8 rounded-md border border-slate-200 bg-white px-2 text-xs text-slate-700"
            >
              <option value="">Страна: все</option>
              <option v-for="facet in countryFacets" :key="facet.value" :value="facet.value">
                {{ facet.value }} ({{ facet.count }})
              </option>
            </select>
            <select
              v-model="filterDocument"
              class="h-8 max-w-52 rounded-md border border-slate-200 bg-white px-2 text-xs text-slate-700"
            >
              <option value="">Документ: все</option>
              <option v-for="facet in documentFacets" :key="facet.value" :value="facet.value">
                {{ facet.value }} ({{ facet.count }})
              </option>
            </select>
            <select
              v-model="filterMarker"
              class="h-8 rounded-md border border-slate-200 bg-white px-2 text-xs text-slate-700"
            >
              <option value="">Маркер: все</option>
              <option v-for="facet in markerFacets" :key="facet.value" :value="facet.value">
                {{ facet.value }} ({{ facet.count }})
              </option>
            </select>
            <select
              v-model="filterResolution"
              class="h-8 rounded-md border border-slate-200 bg-white px-2 text-xs text-slate-700"
            >
              <option value="">Разрешение: все</option>
              <option v-for="facet in resolutionFacets" :key="facet.value" :value="facet.value">
                {{ facet.value }} ({{ facet.count }})
              </option>
            </select>
            <span class="ml-auto text-xs text-slate-400">
              показано {{ hitsWithSegments.length }} из {{ hits.length }}
            </span>
          </div>
          <div class="space-y-2 p-4">
            <p v-if="hitsWithSegments.length === 0" class="text-sm text-slate-500">
              Попаданий нет.
            </p>
            <div
              v-for="(hit, index) in hitsWithSegments"
              :key="index"
              class="rounded-lg border border-slate-200 p-3"
            >
              <p class="text-sm leading-relaxed text-slate-700">
                <span
                  v-for="(seg, sIdx) in hit.segments"
                  :key="sIdx"
                  :class="seg.highlight ? 'rounded bg-amber-200 px-0.5 text-slate-900' : ''"
                >{{ seg.text }}</span>
              </p>
              <p class="mt-1 flex flex-wrap gap-2 text-xs text-slate-400">
                <span>{{ hit.document }}</span>
                <span v-if="hit.country">· {{ hit.country }}</span>
                <span v-if="hit.code">· {{ hit.code }}</span>
                <span v-if="hit.marker">· маркер: {{ hit.marker }}</span>
                <span v-if="hit.word_form">· форма: {{ hit.word_form }}</span>
                <span v-if="hit.resolution">· {{ hit.resolution }}</span>
              </p>
            </div>
          </div>
        </section>
      </div>
    </div>
  </div>
</template>
