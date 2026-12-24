<script setup lang="ts">
import { computed, onMounted, reactive, ref } from 'vue'
import { toast } from 'vue-sonner'
import { BookOpen, LoaderCircle, Plus, RefreshCw, Search, Trash2 } from 'lucide-vue-next'
import { apiV1 } from '@/api/client'
import type {
  DictionaryCounts,
  LexicalPairDto,
  RegionalWordDto,
  SemanticShiftDto,
  SemanticShiftPayload,
} from '@/api/types'
import { apiErrorMessage } from '@/lib/errors'

type TabKey = 'regional' | 'pairs' | 'shifts'

const counts = ref<DictionaryCounts | null>(null)
const activeTab = ref<TabKey>('regional')

const wordSearch = ref('')
const words = ref<RegionalWordDto[]>([])
const wordsLoading = ref(false)
const newWord = reactive({ lemma: '', region: 'AT', standard_de: '' })
const addingWord = ref(false)

const pairSearch = ref('')
const pairs = ref<LexicalPairDto[]>([])
const pairsLoading = ref(false)
const newPair = reactive({ concept: '', de_word: '', at_word: '', ch_word: '' })
const addingPair = ref(false)

const shifts = ref<SemanticShiftDto[]>([])
const shiftsLoading = ref(false)
const newShift = reactive({ word: '', country: 'DE', meaning: '', collocations: '' })
const addingShift = ref(false)

const tabs = computed(() => [
  { key: 'regional' as TabKey, label: 'Регионализмы', count: counts.value?.RegionalWord ?? 0 },
  { key: 'pairs' as TabKey, label: 'Лексические пары', count: counts.value?.LexicalPair ?? 0 },
  { key: 'shifts' as TabKey, label: 'Semantic shifts', count: counts.value?.SemanticShift ?? 0 },
])

async function loadCounts() {
  try {
    const { data } = await apiV1.get<DictionaryCounts>('/dictionaries/counts')
    counts.value = data
  } catch (error) {
    toast.error(`Не удалось получить счётчики: ${apiErrorMessage(error)}`)
  }
}

async function loadWords() {
  wordsLoading.value = true
  try {
    const { data } = await apiV1.get<RegionalWordDto[]>('/dictionaries/regional-words', {
      params: { search: wordSearch.value.trim() },
    })
    words.value = data
  } catch (error) {
    toast.error(`Ошибка загрузки регионализмов: ${apiErrorMessage(error)}`)
  } finally {
    wordsLoading.value = false
  }
}

async function loadPairs() {
  pairsLoading.value = true
  try {
    const { data } = await apiV1.get<LexicalPairDto[]>('/dictionaries/lexical-pairs', {
      params: { search: pairSearch.value.trim() },
    })
    pairs.value = data
  } catch (error) {
    toast.error(`Ошибка загрузки пар: ${apiErrorMessage(error)}`)
  } finally {
    pairsLoading.value = false
  }
}

async function loadShifts() {
  shiftsLoading.value = true
  try {
    const { data } = await apiV1.get<SemanticShiftDto[]>('/semantic-shifts')
    shifts.value = data
  } catch (error) {
    toast.error(`Ошибка загрузки semantic shifts: ${apiErrorMessage(error)}`)
  } finally {
    shiftsLoading.value = false
  }
}

async function loadAll() {
  await Promise.all([loadCounts(), loadWords(), loadPairs(), loadShifts()])
}

onMounted(loadAll)

async function addWord() {
  const lemma = newWord.lemma.trim()
  if (!lemma) {
    toast.warning('Укажите слово (lemma)')
    return
  }
  addingWord.value = true
  try {
    await apiV1.post('/dictionaries/regional-words', {
      lemma,
      region: newWord.region,
      standard_de: newWord.standard_de.trim() || null,
    })
    toast.success(`Регионализм «${lemma}» (${newWord.region}) сохранён`)
    newWord.lemma = ''
    newWord.standard_de = ''
    await Promise.all([loadWords(), loadCounts()])
  } catch (error) {
    toast.error(`Не удалось сохранить слово: ${apiErrorMessage(error)}`)
  } finally {
    addingWord.value = false
  }
}

async function addPair() {
  const concept = newPair.concept.trim()
  if (!concept || !(newPair.de_word.trim() || newPair.at_word.trim() || newPair.ch_word.trim())) {
    toast.warning('Укажите понятие и хотя бы одно слово')
    return
  }
  addingPair.value = true
  try {
    await apiV1.post('/dictionaries/lexical-pairs', {
      concept,
      de_word: newPair.de_word.trim() || null,
      at_word: newPair.at_word.trim() || null,
      ch_word: newPair.ch_word.trim() || null,
    })
    toast.success(`Лексическая пара «${concept}» сохранена`)
    newPair.concept = ''
    newPair.de_word = ''
    newPair.at_word = ''
    newPair.ch_word = ''
    await Promise.all([loadPairs(), loadCounts()])
  } catch (error) {
    toast.error(`Не удалось сохранить пару: ${apiErrorMessage(error)}`)
  } finally {
    addingPair.value = false
  }
}

async function addShift() {
  const word = newShift.word.trim()
  const meaning = newShift.meaning.trim()
  if (!word || !meaning) {
    toast.warning('Заполните word и meaning')
    return
  }
  addingShift.value = true
  try {
    const payload: SemanticShiftPayload = {
      word,
      country: newShift.country,
      meaning,
      collocations: newShift.collocations
        .split(',')
        .map((item) => item.trim())
        .filter(Boolean),
    }
    await apiV1.post('/semantic-shifts', payload)
    toast.success(`Semantic shift «${word}» сохранён`)
    newShift.word = ''
    newShift.meaning = ''
    newShift.collocations = ''
    await Promise.all([loadShifts(), loadCounts()])
  } catch (error) {
    toast.error(`Не удалось сохранить shift: ${apiErrorMessage(error)}`)
  } finally {
    addingShift.value = false
  }
}

async function deleteShift(id: number) {
  try {
    await apiV1.delete(`/semantic-shifts/${id}`)
    toast.success('Запись удалена')
    await Promise.all([loadShifts(), loadCounts()])
  } catch (error) {
    toast.error(`Не удалось удалить: ${apiErrorMessage(error)}`)
  }
}
</script>

<template>
  <div class="space-y-5">
    <div class="flex flex-wrap items-center justify-between gap-3">
      <div>
        <h1 class="text-lg font-semibold">Словари</h1>
        <p class="text-sm text-slate-500">Регионализмы, лексические пары и semantic shifts (P7).</p>
      </div>
      <button
        type="button"
        class="inline-flex h-9 items-center gap-2 rounded-md border border-slate-200 bg-white px-3 text-sm text-slate-600 hover:bg-slate-50"
        @click="loadAll"
      >
        <RefreshCw class="h-4 w-4" />
        Обновить
      </button>
    </div>

    <div class="grid grid-cols-1 gap-3 sm:grid-cols-3">
      <div class="rounded-xl border border-slate-200 bg-white p-4">
        <div class="flex items-center justify-between text-xs text-slate-500">
          RegionalWord <BookOpen class="h-4 w-4 text-slate-400" />
        </div>
        <div class="mt-2 text-2xl font-semibold text-slate-800">
          {{ counts?.RegionalWord ?? 0 }}
        </div>
      </div>
      <div class="rounded-xl border border-slate-200 bg-white p-4">
        <div class="flex items-center justify-between text-xs text-slate-500">
          LexicalPair <BookOpen class="h-4 w-4 text-slate-400" />
        </div>
        <div class="mt-2 text-2xl font-semibold text-slate-800">
          {{ counts?.LexicalPair ?? 0 }}
        </div>
      </div>
      <div class="rounded-xl border border-slate-200 bg-white p-4">
        <div class="flex items-center justify-between text-xs text-slate-500">
          SemanticShift <BookOpen class="h-4 w-4 text-slate-400" />
        </div>
        <div class="mt-2 text-2xl font-semibold text-slate-800">
          {{ counts?.SemanticShift ?? 0 }}
        </div>
      </div>
    </div>

    <div class="flex gap-1 border-b border-slate-200 text-sm">
      <button
        v-for="tab in tabs"
        :key="tab.key"
        type="button"
        class="rounded-t-md px-4 py-2"
        :class="activeTab === tab.key ? 'border border-b-white border-slate-200 bg-white font-medium text-slate-900' : 'text-slate-500 hover:text-slate-800'"
        @click="activeTab = tab.key"
      >
        {{ tab.label }} ({{ tab.count }})
      </button>
    </div>

    <section v-if="activeTab === 'regional'" class="space-y-4">
      <div class="rounded-xl border border-slate-200 bg-white p-4">
        <div class="flex flex-wrap items-end gap-2">
          <label class="min-w-64 flex-1 text-xs text-slate-500">
            Поиск по слову или значению
            <input
              v-model="wordSearch"
              type="text"
              placeholder="Marille, Aprikose…"
              class="mt-1 h-9 w-full rounded-md border border-slate-200 px-3 text-sm text-slate-700"
              @keyup.enter="loadWords"
            />
          </label>
          <button
            type="button"
            class="inline-flex h-9 items-center gap-2 rounded-md bg-slate-900 px-3 text-sm font-medium text-white hover:bg-slate-800"
            :disabled="wordsLoading"
            @click="loadWords"
          >
            <LoaderCircle v-if="wordsLoading" class="h-4 w-4 animate-spin" />
            <Search v-else class="h-4 w-4" />
            Найти
          </button>
        </div>
        <div class="mt-4 overflow-hidden rounded-lg border border-slate-100">
          <table class="min-w-full divide-y divide-slate-200 text-sm">
            <thead class="bg-slate-50 text-left text-xs uppercase tracking-wide text-slate-500">
              <tr>
                <th class="px-3 py-2 font-medium">Lemma</th>
                <th class="px-3 py-2 font-medium">Регион</th>
                <th class="px-3 py-2 font-medium">Standard DE</th>
              </tr>
            </thead>
            <tbody class="divide-y divide-slate-100">
              <tr v-for="row in words" :key="row.id" class="hover:bg-slate-50">
                <td class="px-3 py-2 text-slate-800">{{ row.lemma }}</td>
                <td class="px-3 py-2">
                  <span class="rounded bg-slate-100 px-2 py-0.5 text-xs text-slate-600">
                    {{ row.region }}
                  </span>
                </td>
                <td class="px-3 py-2 text-slate-600">{{ row.standard_de || '—' }}</td>
              </tr>
            </tbody>
          </table>
          <p
            v-if="!wordsLoading && words.length === 0"
            class="px-3 py-6 text-center text-sm text-slate-500"
          >
            Ничего не найдено.
          </p>
        </div>
      </div>

      <div class="rounded-xl border border-slate-200 bg-white p-4">
        <h2 class="mb-3 flex items-center gap-2 text-sm font-semibold text-slate-700">
          <Plus class="h-4 w-4" />
          Добавить регионализм
        </h2>
        <div class="grid gap-2 md:grid-cols-4">
          <input
            v-model="newWord.lemma"
            type="text"
            placeholder="Слово (lemma)"
            class="h-9 rounded-md border border-slate-200 px-3 text-sm text-slate-700"
          />
          <select
            v-model="newWord.region"
            class="h-9 rounded-md border border-slate-200 bg-white px-2 text-sm text-slate-700"
          >
            <option value="AT">AT</option>
            <option value="CH">CH</option>
          </select>
          <input
            v-model="newWord.standard_de"
            type="text"
            placeholder="Standard DE"
            class="h-9 rounded-md border border-slate-200 px-3 text-sm text-slate-700 md:col-span-2"
          />
        </div>
        <button
          type="button"
          class="mt-3 inline-flex h-9 items-center gap-2 rounded-md bg-slate-900 px-3 text-sm font-medium text-white hover:bg-slate-800 disabled:opacity-50"
          :disabled="addingWord"
          @click="addWord"
        >
          <LoaderCircle v-if="addingWord" class="h-4 w-4 animate-spin" />
          <Plus v-else class="h-4 w-4" />
          Добавить слово
        </button>
      </div>
    </section>

    <section v-else-if="activeTab === 'pairs'" class="space-y-4">
      <div class="rounded-xl border border-slate-200 bg-white p-4">
        <div class="flex flex-wrap items-end gap-2">
          <label class="min-w-64 flex-1 text-xs text-slate-500">
            Поиск по понятию или слову
            <input
              v-model="pairSearch"
              type="text"
              placeholder="Вооруженные силы, Bundesheer…"
              class="mt-1 h-9 w-full rounded-md border border-slate-200 px-3 text-sm text-slate-700"
              @keyup.enter="loadPairs"
            />
          </label>
          <button
            type="button"
            class="inline-flex h-9 items-center gap-2 rounded-md bg-slate-900 px-3 text-sm font-medium text-white hover:bg-slate-800"
            :disabled="pairsLoading"
            @click="loadPairs"
          >
            <LoaderCircle v-if="pairsLoading" class="h-4 w-4 animate-spin" />
            <Search v-else class="h-4 w-4" />
            Найти
          </button>
        </div>
        <div class="mt-4 overflow-x-auto rounded-lg border border-slate-100">
          <table class="min-w-full divide-y divide-slate-200 text-sm">
            <thead class="bg-slate-50 text-left text-xs uppercase tracking-wide text-slate-500">
              <tr>
                <th class="px-3 py-2 font-medium">Понятие</th>
                <th class="px-3 py-2 font-medium">DE</th>
                <th class="px-3 py-2 font-medium">AT</th>
                <th class="px-3 py-2 font-medium">CH</th>
              </tr>
            </thead>
            <tbody class="divide-y divide-slate-100">
              <tr v-for="row in pairs" :key="row.id" class="hover:bg-slate-50">
                <td class="px-3 py-2 text-slate-800">{{ row.concept }}</td>
                <td class="px-3 py-2 text-slate-600">{{ row.de_word || '—' }}</td>
                <td class="px-3 py-2 text-slate-600">{{ row.at_word || '—' }}</td>
                <td class="px-3 py-2 text-slate-600">{{ row.ch_word || '—' }}</td>
              </tr>
            </tbody>
          </table>
          <p
            v-if="!pairsLoading && pairs.length === 0"
            class="px-3 py-6 text-center text-sm text-slate-500"
          >
            Ничего не найдено.
          </p>
        </div>
      </div>

      <div class="rounded-xl border border-slate-200 bg-white p-4">
        <h2 class="mb-3 flex items-center gap-2 text-sm font-semibold text-slate-700">
          <Plus class="h-4 w-4" />
          Добавить лексическую пару
        </h2>
        <div class="grid gap-2 md:grid-cols-4">
          <input
            v-model="newPair.concept"
            type="text"
            placeholder="Понятие"
            class="h-9 rounded-md border border-slate-200 px-3 text-sm text-slate-700"
          />
          <input
            v-model="newPair.de_word"
            type="text"
            placeholder="DE"
            class="h-9 rounded-md border border-slate-200 px-3 text-sm text-slate-700"
          />
          <input
            v-model="newPair.at_word"
            type="text"
            placeholder="AT"
            class="h-9 rounded-md border border-slate-200 px-3 text-sm text-slate-700"
          />
          <input
            v-model="newPair.ch_word"
            type="text"
            placeholder="CH"
            class="h-9 rounded-md border border-slate-200 px-3 text-sm text-slate-700"
          />
        </div>
        <button
          type="button"
          class="mt-3 inline-flex h-9 items-center gap-2 rounded-md bg-slate-900 px-3 text-sm font-medium text-white hover:bg-slate-800 disabled:opacity-50"
          :disabled="addingPair"
          @click="addPair"
        >
          <LoaderCircle v-if="addingPair" class="h-4 w-4 animate-spin" />
          <Plus v-else class="h-4 w-4" />
          Добавить пару
        </button>
      </div>
    </section>

    <section v-else class="space-y-4">
      <div class="rounded-xl border border-slate-200 bg-white p-4">
        <h2 class="mb-3 text-sm font-semibold text-slate-700">Semantic shifts (P7)</h2>
        <div v-if="shifts.length" class="space-y-2">
          <div
            v-for="row in shifts"
            :key="row.id"
            class="rounded-lg border border-slate-200 p-3"
          >
            <div class="flex flex-wrap items-center gap-2">
              <span class="text-sm font-semibold text-slate-800">{{ row.word }}</span>
              <span class="rounded bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-600">
                {{ row.country }}
              </span>
              <button
                type="button"
                class="ml-auto rounded p-1.5 text-slate-400 hover:bg-rose-50 hover:text-rose-600"
                title="Удалить"
                @click="deleteShift(row.id)"
              >
                <Trash2 class="h-4 w-4" />
              </button>
            </div>
            <p class="mt-1 text-xs text-slate-600">{{ row.meaning }}</p>
            <p v-if="row.collocations.length" class="mt-1 text-xs text-slate-400">
              коллокации: {{ row.collocations.join(', ') }}
            </p>
          </div>
        </div>
        <p v-else-if="!shiftsLoading" class="text-sm text-slate-500">
          Справочник омонимов пуст.
        </p>
      </div>

      <div class="rounded-xl border border-slate-200 bg-white p-4">
        <h2 class="mb-3 flex items-center gap-2 text-sm font-semibold text-slate-700">
          <Plus class="h-4 w-4" />
          Добавить semantic shift
        </h2>
        <div class="grid gap-2 md:grid-cols-4">
          <input
            v-model="newShift.word"
            type="text"
            placeholder="Word (Gymnasium)"
            class="h-9 rounded-md border border-slate-200 px-3 text-sm text-slate-700"
          />
          <select
            v-model="newShift.country"
            class="h-9 rounded-md border border-slate-200 bg-white px-2 text-sm text-slate-700"
          >
            <option value="DE">DE</option>
            <option value="AT">AT</option>
            <option value="CH">CH</option>
          </select>
          <input
            v-model="newShift.meaning"
            type="text"
            placeholder="Значение"
            class="h-9 rounded-md border border-slate-200 px-3 text-sm text-slate-700"
          />
          <input
            v-model="newShift.collocations"
            type="text"
            placeholder="Коллокации через запятую"
            class="h-9 rounded-md border border-slate-200 px-3 text-sm text-slate-700"
          />
        </div>
        <button
          type="button"
          class="mt-3 inline-flex h-9 items-center gap-2 rounded-md bg-slate-900 px-3 text-sm font-medium text-white hover:bg-slate-800 disabled:opacity-50"
          :disabled="addingShift"
          @click="addShift"
        >
          <LoaderCircle v-if="addingShift" class="h-4 w-4 animate-spin" />
          <Plus v-else class="h-4 w-4" />
          Добавить shift
        </button>
      </div>
    </section>
  </div>
</template>
