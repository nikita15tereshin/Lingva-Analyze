<script setup lang="ts">
import { computed, defineAsyncComponent, onMounted, ref } from 'vue'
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
import { storeToRefs } from 'pinia'
import { toast } from 'vue-sonner'
import { RefreshCw } from 'lucide-vue-next'
import type { DocumentDto } from '@/api/types'
import PageHeader from '@/components/PageHeader.vue'
import { useDocumentsStore } from '@/stores/documents'
import { useReferenceStore } from '@/stores/reference'
import { apiErrorMessage } from '@/lib/errors'

// ECharts грузим лениво: отдельный чанк подключается только при наличии данных графика.
const VChart = defineAsyncComponent(async () => {
  await import('@/lib/echarts')
  const module = await import('vue-echarts')
  return module.default
})

const docsStore = useDocumentsStore()
const referenceStore = useReferenceStore()
const { counts, parameters, corpusStats: stats } = storeToRefs(referenceStore)
const loading = ref(false)
const countryFilter = ref('')

async function loadDashboard(force = false) {
  loading.value = true
  try {
    await docsStore.ensureLoaded(force)
    await Promise.all([
      referenceStore.loadCounts(force),
      referenceStore.loadParameters(force),
      referenceStore.loadCorpusStats(force),
    ])
  } catch (error) {
    toast.error(`Ошибка загрузки дашборда: ${apiErrorMessage(error)}`)
  } finally {
    loading.value = false
  }
}

onMounted(() => {
  void loadDashboard()
})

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
    <PageHeader title="Дашборд" subtitle="Сводка по корпусу, словарям и матрице параметров.">
      <template #actions>
        <button
          type="button"
          class="inline-flex h-8 items-center gap-2 rounded-md border border-hairline bg-white px-3 text-xs text-slate-600 hover:bg-slate-50"
          :disabled="loading"
          @click="loadDashboard(true)"
        >
          <RefreshCw class="h-3.5 w-3.5" :class="{ 'animate-spin': loading }" />
          Обновить
        </button>
      </template>
    </PageHeader>

    <div class="grid grid-cols-2 divide-slate-200 rounded-xl border border-hairline bg-white sm:grid-cols-4 sm:divide-x">
      <div class="px-4 py-2.5">
        <div class="text-[11px] uppercase tracking-wide text-slate-500">Документов</div>
        <div class="mt-0.5 text-lg font-semibold tabular-nums text-slate-800">{{ documents.length }}</div>
      </div>
      <div class="px-4 py-2.5">
        <div class="text-[11px] uppercase tracking-wide text-slate-500">Проиндексировано</div>
        <div class="mt-0.5 text-lg font-semibold tabular-nums text-slate-800">{{ indexedCount }}</div>
      </div>
      <div class="px-4 py-2.5">
        <div class="text-[11px] uppercase tracking-wide text-slate-500">Предложений</div>
        <div class="mt-0.5 text-lg font-semibold tabular-nums text-slate-800">{{ sentencesTotal }}</div>
      </div>
      <div class="px-4 py-2.5">
        <div class="text-[11px] uppercase tracking-wide text-slate-500">Параметров матрицы</div>
        <div class="mt-0.5 text-lg font-semibold tabular-nums text-slate-800">{{ parameters.length }}</div>
      </div>
    </div>

    <div class="grid grid-cols-3 divide-x divide-slate-200 rounded-xl border border-hairline bg-white">
      <div class="px-4 py-2.5">
        <div class="text-[11px] uppercase tracking-wide text-slate-500">Регионализмы</div>
        <div class="mt-0.5 text-lg font-semibold tabular-nums text-slate-800">{{ counts?.RegionalWord ?? 0 }}</div>
      </div>
      <div class="px-4 py-2.5">
        <div class="text-[11px] uppercase tracking-wide text-slate-500">Лексические пары</div>
        <div class="mt-0.5 text-lg font-semibold tabular-nums text-slate-800">{{ counts?.LexicalPair ?? 0 }}</div>
      </div>
      <div class="px-4 py-2.5">
        <div class="text-[11px] uppercase tracking-wide text-slate-500">Semantic shifts (P7)</div>
        <div class="mt-0.5 text-lg font-semibold tabular-nums text-slate-800">{{ counts?.SemanticShift ?? 0 }}</div>
      </div>
    </div>

    <section class="rounded-xl border border-hairline bg-white p-4">
      <div class="mb-3">
        <h2 class="text-sm font-semibold text-slate-700">Попадания параметров по странам</h2>
      </div>
      <VChart v-if="hasChartData" class="h-80 w-full" :option="chartOption" autoresize />
      <p v-else class="py-10 text-center text-sm text-slate-500">
        Нет прогнанных параметров — график появится после запуска матрицы.
      </p>
    </section>

    <section class="overflow-hidden rounded-xl border border-hairline bg-white">
      <div class="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-3 py-2">
        <h2 class="text-sm font-semibold text-slate-700">Документы</h2>
        <label class="text-xs text-slate-500">
          Страна
          <select
            v-model="countryFilter"
            class="ml-2 h-8 rounded-md border border-hairline bg-white px-2 text-sm text-slate-700"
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
              class="cursor-pointer select-none px-3 py-1.5 font-medium hover:text-slate-700"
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
            <td v-for="cell in row.getAllCells()" :key="cell.id" class="px-3 py-1.5 text-slate-700">
              <FlexRender :cell="cell" />
            </td>
          </tr>
        </tbody>
      </table>
      <p
        v-if="table.getRowModel().rows.length === 0"
        class="px-3 py-6 text-center text-sm text-slate-500"
      >
        Документов пока нет.
      </p>
    </section>
  </div>
</template>
