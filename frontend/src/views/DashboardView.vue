<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import VChart from 'vue-echarts'
import type { EChartsOption } from 'echarts'
import {
  FlexRender,
  createColumnHelper,
  createSortedRowModel,
  rowSortingFeature,
  sortFn_alphanumeric,
  sortFn_basic,
  tableFeatures,
  useTable,
} from '@tanstack/vue-table'
import { toast } from 'vue-sonner'
import { BookOpen, Check, Columns2, FileText, RefreshCw } from 'lucide-vue-next'
import { apiV1 } from '@/api/client'
import type {
  CorpusStatisticsDto,
  DictionaryCounts,
  DocumentDto,
  ParameterDto,
} from '@/api/types'
import { useDocumentsStore } from '@/stores/documents'
import { apiErrorMessage } from '@/lib/errors'
import '@/lib/echarts'

const docsStore = useDocumentsStore()
const counts = ref<DictionaryCounts | null>(null)
const parameters = ref<ParameterDto[]>([])
const stats = ref<CorpusStatisticsDto | null>(null)
const loading = ref(false)
const countryFilter = ref('')

async function loadDashboard() {
  loading.value = true
  try {
    await docsStore.fetchAll()
    const [countsResp, paramsResp, statsResp] = await Promise.all([
      apiV1.get<DictionaryCounts>('/dictionaries/counts'),
      apiV1.get<ParameterDto[]>('/parameters'),
      apiV1.get<CorpusStatisticsDto>('/statistics'),
    ])
    counts.value = countsResp.data
    parameters.value = paramsResp.data
    stats.value = statsResp.data
  } catch (error) {
    toast.error(`Ошибка загрузки дашборда: ${apiErrorMessage(error)}`)
  } finally {
    loading.value = false
  }
}

onMounted(loadDashboard)

const documents = computed(() => docsStore.items)
const indexedCount = computed(
  () => documents.value.filter((doc) => doc.sentences_count > 0).length,
)
const sentencesTotal = computed(
  () => documents.value.reduce((sum, doc) => sum + (doc.sentences_count || 0), 0),
)

const countryFacets = computed(() => {
  const map = new Map<string, number>()
  for (const doc of documents.value) {
    const key = doc.country || '—'
    map.set(key, (map.get(key) ?? 0) + 1)
  }
  return Array.from(map.entries()).sort((a, b) => a[0].localeCompare(b[0]))
})

const filteredDocuments = computed(() => {
  if (!countryFilter.value) return documents.value
  if (countryFilter.value === '—') {
    return documents.value.filter((doc) => !doc.country)
  }
  return documents.value.filter((doc) => doc.country === countryFilter.value)
})

// TanStack Table v9: сортируемый реестр документов
const features = tableFeatures({
  rowSortingFeature,
  sortedRowModel: createSortedRowModel(),
  sortFns: { alphanumeric: sortFn_alphanumeric, basic: sortFn_basic },
})
const columnHelper = createColumnHelper<typeof features, DocumentDto>()
const columns = columnHelper.columns([
  columnHelper.accessor('display_name', { header: 'Документ', sortFn: 'alphanumeric' }),
  columnHelper.accessor((row) => row.country ?? '—', {
    id: 'country',
    header: 'Страна',
    sortFn: 'alphanumeric',
  }),
  columnHelper.accessor((row) => row.external_code ?? '—', {
    id: 'external_code',
    header: 'Код',
    sortFn: 'alphanumeric',
  }),
  columnHelper.accessor((row) => row.doc_type ?? '—', {
    id: 'doc_type',
    header: 'Тип',
    sortFn: 'alphanumeric',
  }),
  columnHelper.accessor('sentences_count', { header: 'Предложений', sortFn: 'basic' }),
])
const table = useTable({
  features,
  data: computed(() => filteredDocuments.value),
  columns,
})

const chartOption = computed<EChartsOption>(() => {
  const rows = stats.value?.by_parameter_country ?? []
  const parameterCodes = Array.from(new Set(rows.map((row) => row.parameter))).sort()
  const countries = Array.from(new Set(rows.map((row) => row.country)))
  const lookup = new Map<string, number>()
  for (const row of rows) {
    lookup.set(`${row.parameter}::${row.country}`, row.hits)
  }
  return {
    tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
    legend: { top: 0 },
    grid: { left: 48, right: 16, top: 40, bottom: 64 },
    xAxis: { type: 'category', data: parameterCodes, axisLabel: { rotate: 30 } },
    yAxis: { type: 'value' },
    series: countries.map((country) => ({
      name: country,
      type: 'bar',
      stack: 'hits',
      emphasis: { focus: 'series' },
      data: parameterCodes.map((code) => lookup.get(`${code}::${country}`) ?? 0),
    })),
  }
})
const hasChartData = computed(
  () => (stats.value?.by_parameter_country?.length ?? 0) > 0,
)
</script>

<template>
  <div class="space-y-5">
    <div class="flex flex-wrap items-center justify-between gap-3">
      <div>
        <h1 class="text-lg font-semibold">Дашборд</h1>
        <p class="text-sm text-slate-500">Сводка по корпусу, словарям и матрице параметров.</p>
      </div>
      <button
        type="button"
        class="inline-flex h-9 items-center gap-2 rounded-md border border-slate-200 bg-white px-3 text-sm text-slate-600 hover:bg-slate-50"
        :disabled="loading"
        @click="loadDashboard"
      >
        <RefreshCw class="h-4 w-4" :class="{ 'animate-spin': loading }" />
        Обновить
      </button>
    </div>

    <div class="grid grid-cols-2 gap-3 lg:grid-cols-4">
      <div class="rounded-xl border border-slate-200 bg-white p-4">
        <div class="flex items-center justify-between text-xs text-slate-500">
          Документов <FileText class="h-4 w-4 text-slate-400" />
        </div>
        <div class="mt-2 text-2xl font-semibold text-slate-800">{{ documents.length }}</div>
      </div>
      <div class="rounded-xl border border-slate-200 bg-white p-4">
        <div class="flex items-center justify-between text-xs text-slate-500">
          Проиндексировано <Check class="h-4 w-4 text-emerald-500" />
        </div>
        <div class="mt-2 text-2xl font-semibold text-slate-800">{{ indexedCount }}</div>
      </div>
      <div class="rounded-xl border border-slate-200 bg-white p-4">
        <div class="flex items-center justify-between text-xs text-slate-500">
          Предложений <FileText class="h-4 w-4 text-slate-400" />
        </div>
        <div class="mt-2 text-2xl font-semibold text-slate-800">{{ sentencesTotal }}</div>
      </div>
      <div class="rounded-xl border border-slate-200 bg-white p-4">
        <div class="flex items-center justify-between text-xs text-slate-500">
          Параметров матрицы <Columns2 class="h-4 w-4 text-slate-400" />
        </div>
        <div class="mt-2 text-2xl font-semibold text-slate-800">{{ parameters.length }}</div>
      </div>
    </div>

    <div class="grid grid-cols-1 gap-3 sm:grid-cols-3">
      <div class="rounded-xl border border-slate-200 bg-white p-4">
        <div class="flex items-center justify-between text-xs text-slate-500">
          Регионализмы <BookOpen class="h-4 w-4 text-slate-400" />
        </div>
        <div class="mt-2 text-xl font-semibold text-slate-800">
          {{ counts?.RegionalWord ?? 0 }}
        </div>
      </div>
      <div class="rounded-xl border border-slate-200 bg-white p-4">
        <div class="flex items-center justify-between text-xs text-slate-500">
          Лексические пары <Columns2 class="h-4 w-4 text-slate-400" />
        </div>
        <div class="mt-2 text-xl font-semibold text-slate-800">
          {{ counts?.LexicalPair ?? 0 }}
        </div>
      </div>
      <div class="rounded-xl border border-slate-200 bg-white p-4">
        <div class="flex items-center justify-between text-xs text-slate-500">
          Semantic shifts (P7) <BookOpen class="h-4 w-4 text-slate-400" />
        </div>
        <div class="mt-2 text-xl font-semibold text-slate-800">
          {{ counts?.SemanticShift ?? 0 }}
        </div>
      </div>
    </div>

    <section class="rounded-xl border border-slate-200 bg-white p-4">
      <div class="mb-3 flex items-center justify-between">
        <h2 class="text-sm font-semibold text-slate-700">Попадания параметров по странам</h2>
        <span class="text-xs text-slate-400">/api/v1/statistics</span>
      </div>
      <VChart v-if="hasChartData" class="h-80 w-full" :option="chartOption" autoresize />
      <p v-else class="py-10 text-center text-sm text-slate-500">
        Нет прогнанных параметров — график появится после запуска матрицы.
      </p>
    </section>

    <section class="overflow-hidden rounded-xl border border-slate-200 bg-white">
      <div class="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-4 py-3">
        <h2 class="text-sm font-semibold text-slate-700">Документы</h2>
        <label class="text-xs text-slate-500">
          Страна
          <select
            v-model="countryFilter"
            class="ml-2 h-8 rounded-md border border-slate-200 bg-white px-2 text-sm text-slate-700"
          >
            <option value="">все ({{ documents.length }})</option>
            <option v-for="[country, count] in countryFacets" :key="country" :value="country">
              {{ country }} ({{ count }})
            </option>
          </select>
        </label>
      </div>
      <table class="min-w-full divide-y divide-slate-200 text-sm">
        <thead class="bg-slate-50 text-left text-xs uppercase tracking-wide text-slate-500">
          <tr v-for="headerGroup in table.getHeaderGroups()" :key="headerGroup.id">
            <th
              v-for="header in headerGroup.headers"
              :key="header.id"
              class="cursor-pointer select-none px-4 py-2 font-medium hover:text-slate-700"
              @click="header.column.toggleSorting(header.column.getIsSorted() === 'asc')"
            >
              <FlexRender :header="header" />
              <span v-if="header.column.getIsSorted() === 'asc'"> ▲</span>
              <span v-else-if="header.column.getIsSorted() === 'desc'"> ▼</span>
            </th>
          </tr>
        </thead>
        <tbody class="divide-y divide-slate-100">
          <tr v-for="row in table.getRowModel().rows" :key="row.id" class="hover:bg-slate-50">
            <td v-for="cell in row.getAllCells()" :key="cell.id" class="px-4 py-2 text-slate-700">
              <FlexRender :cell="cell" />
            </td>
          </tr>
        </tbody>
      </table>
      <p
        v-if="table.getRowModel().rows.length === 0"
        class="px-4 py-8 text-center text-sm text-slate-500"
      >
        Документов пока нет.
      </p>
    </section>
  </div>
</template>
