<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { Pane, Splitpanes } from 'splitpanes'
import 'splitpanes/dist/splitpanes.css'
import { toast } from 'vue-sonner'
import { Download, LoaderCircle, Save, Search, TriangleAlert } from 'lucide-vue-next'
import { apiV1 } from '@/api/client'
import type { CompareResponse, SaveCompareResponse, UniqueSampleItem } from '@/api/types'
import DocumentContextPane from '@/components/DocumentContextPane.vue'
import { useDocumentsStore } from '@/stores/documents'
import {
  REGION_REVIEW_FLAG,
  orthoRows,
  pairRowsFromDictionary,
  pairRowsFromLlm,
  regionalRows,
  regionReviewReason,
  splitLlmForUi,
} from '@/lib/compare'
import { diffHighlight, highlightSegments } from '@/lib/highlight'
import { apiErrorMessage } from '@/lib/errors'

const docsStore = useDocumentsStore()

const docAId = ref<number | null>(null)
const docBId = ref<number | null>(null)
const useLlm = ref(false)
const limit = ref(120)
const running = ref(false)
const error = ref('')
const result = ref<CompareResponse | null>(null)
const activeTab = ref<'pairs' | 'ortho' | 'regional'>('pairs')
const filterQuery = ref('')
const confirmRegion = ref(false)
const saving = ref(false)
const downloading = ref(false)

onMounted(() => {
  void docsStore.fetchAll()
})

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

function samplesWithContexts(samples: UniqueSampleItem[] | undefined) {
  return (samples ?? []).map((item) => ({
    ...item,
    contextSegments: (item.contexts ?? []).map((context) =>
      highlightSegments(context, [item.lemma, ...(item.word_forms ?? [])]),
    ),
  }))
}
const samplesA = computed(() => samplesWithContexts(compare.value?.unique_a_sample))
const samplesB = computed(() => samplesWithContexts(compare.value?.unique_b_sample))

const normalizedFilter = computed(() => filterQuery.value.trim().toLowerCase())

function matches(values: Array<string | number | null | undefined>, query: string): boolean {
  if (!query) return true
  return values.some((value) => String(value ?? '').toLowerCase().includes(query))
}

const filteredPairs = computed(() =>
  pairRows.value.filter((row) =>
    matches(
      [row.lemma_a, row.lemma_b, row.relation_type, row.concept, row.meaning, row.comment],
      normalizedFilter.value,
    ),
  ),
)
const filteredOrtho = computed(() =>
  ortho.value.filter((row) => matches([row.word_a, row.word_b], normalizedFilter.value)),
)
const filteredRegional = computed(() =>
  regional.value.filter((row) =>
    matches([row.lemma, row.meaning, row.country, row.comment, row.side], normalizedFilter.value),
  ),
)

const pairsWithSegments = computed(() =>
  filteredPairs.value.map((row) => ({
    ...row,
    contextASegments: highlightSegments(row.context_a, [row.lemma_a]),
    contextBSegments: highlightSegments(row.context_b, [row.lemma_b]),
  })),
)
const orthoWithDiff = computed(() =>
  filteredOrtho.value.map((row) => ({
    ...row,
    diff: diffHighlight(row.word_a, row.word_b),
  })),
)

const countryA = computed(() => compare.value?.doc_a.country ?? null)
const countryB = computed(() => compare.value?.doc_b.country ?? null)
const flaggedItems = computed(() => {
  const items = llmItems.value
  if (!items) return []
  return items.filter((item) => regionReviewReason(item, countryA.value, countryB.value))
})

async function runCompare() {
  if (!docAId.value || !docBId.value) {
    toast.warning('Выберите документы A и B')
    return
  }
  if (docAId.value === docBId.value) {
    toast.warning('Выберите два разных документа')
    return
  }
  running.value = true
  error.value = ''
  confirmRegion.value = false
  filterQuery.value = ''
  try {
    const { data } = await apiV1.post<CompareResponse>('/compare', {
      doc_a_id: docAId.value,
      doc_b_id: docBId.value,
      use_llm: useLlm.value,
      limit: Number(limit.value) || 0,
    })
    result.value = data
    activeTab.value = 'pairs'
    toast.success('Сравнение выполнено')
  } catch (err) {
    error.value = apiErrorMessage(err)
    toast.error(`Ошибка сравнения: ${error.value}`)
  } finally {
    running.value = false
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

function selectTab(tab: 'pairs' | 'ortho' | 'regional') {
  activeTab.value = tab
  filterQuery.value = ''
}
</script>

<template>
  <div class="space-y-5">
    <div>
      <h1 class="text-lg font-semibold">Сравнение документов</h1>
      <p class="text-sm text-slate-500">DE / AT / CH: пары A↔B, орфография ß↔ss, регионализмы.</p>
    </div>

    <section class="rounded-xl border border-slate-200 bg-white p-4">
      <div class="grid gap-3 md:grid-cols-2">
        <label class="text-xs text-slate-500">
          Документ A
          <select
            v-model="docAId"
            class="mt-1 h-9 w-full rounded-md border border-slate-200 bg-white px-2 text-sm text-slate-700"
          >
            <option :value="null">выберите документ…</option>
            <option v-for="doc in docsStore.items" :key="doc.id" :value="doc.id">
              {{ doc.display_name }}{{ doc.country ? ` (${doc.country})` : '' }}
            </option>
          </select>
        </label>
        <label class="text-xs text-slate-500">
          Документ B
          <select
            v-model="docBId"
            class="mt-1 h-9 w-full rounded-md border border-slate-200 bg-white px-2 text-sm text-slate-700"
          >
            <option :value="null">выберите документ…</option>
            <option v-for="doc in docsStore.items" :key="doc.id" :value="doc.id">
              {{ doc.display_name }}{{ doc.country ? ` (${doc.country})` : '' }}
            </option>
          </select>
        </label>
      </div>
      <div class="mt-3 flex flex-wrap items-center gap-4">
        <label class="inline-flex items-center gap-2 text-sm text-slate-600">
          <input v-model="useLlm" type="checkbox" class="h-4 w-4 rounded border-slate-300" />
          Проверить кандидатов через LLM
        </label>
        <label class="inline-flex items-center gap-2 text-xs text-slate-500">
          Лимит терминов на сторону
          <input
            v-model.number="limit"
            type="number"
            min="0"
            max="280"
            :disabled="!useLlm"
            class="h-9 w-24 rounded-md border border-slate-200 bg-white px-2 text-sm text-slate-700 disabled:bg-slate-100"
          />
        </label>
        <button
          type="button"
          class="ml-auto inline-flex h-9 items-center gap-2 rounded-md bg-slate-900 px-4 text-sm font-medium text-white hover:bg-slate-800 disabled:opacity-50"
          :disabled="running"
          @click="runCompare"
        >
          <LoaderCircle v-if="running" class="h-4 w-4 animate-spin" />
          Запустить сравнение
        </button>
      </div>
      <p v-if="error" class="mt-3 rounded-md bg-rose-50 px-3 py-2 text-sm text-rose-600">
        {{ error }}
      </p>
    </section>

    <div v-if="compare" class="space-y-4">
      <div class="grid grid-cols-2 gap-3 md:grid-cols-4">
        <div class="rounded-xl border border-slate-200 bg-white p-3">
          <div class="text-xs text-slate-500">Общих лемм</div>
          <div class="mt-1 text-xl font-semibold text-slate-800">{{ compare.shared_total }}</div>
        </div>
        <div class="rounded-xl border border-slate-200 bg-white p-3">
          <div class="text-xs text-slate-500">Уникальных A</div>
          <div class="mt-1 text-xl font-semibold text-slate-800">{{ compare.unique_a_total }}</div>
        </div>
        <div class="rounded-xl border border-slate-200 bg-white p-3">
          <div class="text-xs text-slate-500">Уникальных B</div>
          <div class="mt-1 text-xl font-semibold text-slate-800">{{ compare.unique_b_total }}</div>
        </div>
        <div class="rounded-xl border border-slate-200 bg-white p-3">
          <div class="text-xs text-slate-500">Пары / Орфография / Регионализмы</div>
          <div class="mt-1 text-xl font-semibold text-slate-800">
            {{ pairRows.length }} / {{ ortho.length }} / {{ regional.length }}
          </div>
        </div>
      </div>

      <div class="h-[640px] overflow-hidden rounded-xl border border-slate-200 bg-white">
        <Splitpanes class="h-full">
          <Pane :size="24" min-size="12">
            <DocumentContextPane
              title="Документ A"
              :document-name="compare.doc_a.display_name"
              :country="compare.doc_a.country"
              :samples="samplesA"
            />
          </Pane>
          <Pane :size="24" min-size="12">
            <DocumentContextPane
              title="Документ B"
              :document-name="compare.doc_b.display_name"
              :country="compare.doc_b.country"
              :samples="samplesB"
            />
          </Pane>
          <Pane :size="52" min-size="30">
            <div class="flex h-full min-w-0 flex-col">
              <div class="flex flex-wrap items-center gap-2 border-b border-slate-200 px-3 py-2">
                <button
                  type="button"
                  class="inline-flex h-8 items-center gap-2 rounded-md border border-slate-200 px-3 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
                  :disabled="downloading"
                  @click="downloadXlsx"
                >
                  <LoaderCircle v-if="downloading" class="h-4 w-4 animate-spin" />
                  <Download v-else class="h-4 w-4" />
                  Скачать .xlsx
                </button>
                <button
                  type="button"
                  class="inline-flex h-8 items-center gap-2 rounded-md bg-slate-900 px-3 text-xs font-medium text-white hover:bg-slate-800 disabled:opacity-50"
                  :disabled="saving || !llmItems || llmItems.length === 0"
                  @click="saveToDictionary"
                >
                  <LoaderCircle v-if="saving" class="h-4 w-4 animate-spin" />
                  <Save v-else class="h-4 w-4" />
                  Сохранить в словарь БД
                </button>
                <div class="relative ml-auto w-48">
                  <Search class="pointer-events-none absolute left-2 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-400" />
                  <input
                    v-model="filterQuery"
                    type="search"
                    placeholder="фильтр…"
                    class="h-8 w-full rounded-md border border-slate-200 pl-7 pr-2 text-xs text-slate-700"
                  />
                </div>
              </div>

              <div v-if="flaggedItems.length > 0" class="border-b border-amber-200 bg-amber-50 px-3 py-2">
                <div class="flex items-start gap-2 text-xs text-amber-800">
                  <TriangleAlert class="mt-0.5 h-4 w-4 shrink-0" />
                  <div>
                    <p>
                      Элементов с пометкой «{{ REGION_REVIEW_FLAG }}»: {{ flaggedItems.length }}.
                      Ложный регионализм не должен попадать в словарь без проверки.
                    </p>
                    <label class="mt-1 inline-flex items-center gap-2">
                      <input v-model="confirmRegion" type="checkbox" class="h-4 w-4 rounded border-amber-300" />
                      Подтверждаю региональную привязку помеченных элементов ({{ flaggedItems.length }})
                    </label>
                  </div>
                </div>
              </div>

              <div class="flex gap-1 border-b border-slate-200 px-3 pt-2 text-xs">
                <button
                  type="button"
                  class="rounded-t-md px-3 py-1.5"
                  :class="activeTab === 'pairs' ? 'border border-b-white border-slate-200 bg-white font-medium text-slate-900' : 'text-slate-500 hover:text-slate-800'"
                  @click="selectTab('pairs')"
                >
                  Пары A↔B ({{ pairRows.length }})
                </button>
                <button
                  type="button"
                  class="rounded-t-md px-3 py-1.5"
                  :class="activeTab === 'ortho' ? 'border border-b-white border-slate-200 bg-white font-medium text-slate-900' : 'text-slate-500 hover:text-slate-800'"
                  @click="selectTab('ortho')"
                >
                  Орфография ß↔ss ({{ ortho.length }})
                </button>
                <button
                  type="button"
                  class="rounded-t-md px-3 py-1.5"
                  :class="activeTab === 'regional' ? 'border border-b-white border-slate-200 bg-white font-medium text-slate-900' : 'text-slate-500 hover:text-slate-800'"
                  @click="selectTab('regional')"
                >
                  Регионализмы ({{ regional.length }})
                </button>
              </div>

              <div class="flex-1 overflow-y-auto p-3">
                <div v-if="activeTab === 'pairs'" class="space-y-2">
                  <div
                    v-for="(row, index) in pairsWithSegments"
                    :key="index"
                    class="rounded-lg border border-slate-200 p-3"
                  >
                    <div class="flex flex-wrap items-center gap-2">
                      <span class="text-sm font-semibold text-slate-800">{{ row.lemma_a }}</span>
                      <span class="text-slate-400">↔</span>
                      <span class="text-sm font-semibold text-slate-800">{{ row.lemma_b }}</span>
                      <span
                        v-if="row.relation_type"
                        class="rounded bg-slate-100 px-2 py-0.5 text-[11px] text-slate-600"
                      >{{ row.relation_type }}</span>
                      <span
                        v-if="row.confidence !== ''"
                        class="rounded bg-emerald-50 px-2 py-0.5 text-[11px] text-emerald-700"
                      >conf {{ row.confidence }}</span>
                    </div>
                    <p v-if="row.concept || row.meaning" class="mt-1 text-xs text-slate-600">
                      <span v-if="row.concept" class="font-medium text-slate-700">{{ row.concept }}</span>
                      <span v-if="row.concept && row.meaning"> — </span>
                      <span v-if="row.meaning">{{ row.meaning }}</span>
                    </p>
                    <p v-if="row.comment" class="mt-1 text-xs text-slate-500">{{ row.comment }}</p>
                    <div class="mt-2 grid gap-2 md:grid-cols-2">
                      <p v-if="row.context_a" class="rounded bg-slate-50 p-2 text-xs leading-relaxed text-slate-600">
                        <span class="font-medium text-slate-500">A: </span>
                        <span
                          v-for="(seg, sIdx) in row.contextASegments"
                          :key="sIdx"
                          :class="seg.highlight ? 'rounded bg-amber-200 px-0.5 text-slate-900' : ''"
                        >{{ seg.text }}</span>
                      </p>
                      <p v-if="row.context_b" class="rounded bg-slate-50 p-2 text-xs leading-relaxed text-slate-600">
                        <span class="font-medium text-slate-500">B: </span>
                        <span
                          v-for="(seg, sIdx) in row.contextBSegments"
                          :key="sIdx"
                          :class="seg.highlight ? 'rounded bg-amber-200 px-0.5 text-slate-900' : ''"
                        >{{ seg.text }}</span>
                      </p>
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
                    v-for="(row, index) in orthoWithDiff"
                    :key="index"
                    class="flex flex-wrap items-center gap-2 rounded-lg border border-slate-200 p-3 text-sm"
                  >
                    <span class="font-medium text-slate-800">
                      <span
                        v-for="(seg, sIdx) in row.diff.a"
                        :key="sIdx"
                        :class="seg.highlight ? 'rounded bg-rose-200 px-0.5' : ''"
                      >{{ seg.text }}</span>
                    </span>
                    <span class="text-slate-400">↔</span>
                    <span class="font-medium text-slate-800">
                      <span
                        v-for="(seg, sIdx) in row.diff.b"
                        :key="sIdx"
                        :class="seg.highlight ? 'rounded bg-emerald-200 px-0.5' : ''"
                      >{{ seg.text }}</span>
                    </span>
                    <span class="rounded bg-slate-100 px-2 py-0.5 text-[11px] text-slate-600">
                      {{ row.confidence }}
                    </span>
                  </div>
                  <p v-if="orthoWithDiff.length === 0" class="text-xs text-slate-500">
                    Орфографических пар не найдено.
                  </p>
                </div>

                <div v-else class="space-y-2">
                  <div
                    v-for="(row, index) in filteredRegional"
                    :key="index"
                    class="rounded-lg border border-slate-200 p-3"
                  >
                    <div class="flex flex-wrap items-center gap-2">
                      <span class="rounded bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-600">
                        {{ row.side }}
                      </span>
                      <span class="text-sm font-semibold text-slate-800">{{ row.lemma }}</span>
                      <span
                        v-if="row.country"
                        class="rounded bg-slate-100 px-2 py-0.5 text-[11px] text-slate-600"
                      >{{ row.country }}</span>
                      <span
                        v-if="row.confidence !== ''"
                        class="rounded bg-emerald-50 px-2 py-0.5 text-[11px] text-emerald-700"
                      >{{ row.confidence }}</span>
                    </div>
                    <p v-if="row.meaning" class="mt-1 text-xs text-slate-600">{{ row.meaning }}</p>
                    <p v-if="row.comment" class="mt-1 text-xs text-slate-500">{{ row.comment }}</p>
                    <p v-if="row.region_review" class="mt-1 inline-flex items-center gap-1 text-xs text-amber-700">
                      <TriangleAlert class="h-3.5 w-3.5" />
                      {{ row.region_review }}
                    </p>
                  </div>
                  <p v-if="filteredRegional.length === 0" class="text-xs text-slate-500">
                    Регионализмов не найдено.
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
