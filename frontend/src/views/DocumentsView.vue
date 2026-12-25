<script setup lang="ts">
import { computed, onActivated, onMounted, reactive, ref } from 'vue'
import { useDropZone } from '@vueuse/core'
import { toast } from 'vue-sonner'
import {
  Check,
  FileText,
  FileUp,
  LoaderCircle,
  Pencil,
  RefreshCw,
  Search,
  Trash2,
  Upload,
  X,
} from 'lucide-vue-next'
import type { DocumentDto } from '@/api/types'
import PageHeader from '@/components/PageHeader.vue'
import { useDocumentsStore } from '@/stores/documents'
import { useJobsStore } from '@/stores/jobs'
import { useUiStore } from '@/stores/ui'
import { apiErrorMessage, apiErrorStatus } from '@/lib/errors'
import { highlightSegments } from '@/lib/highlight'

const docsStore = useDocumentsStore()
const jobs = useJobsStore()
const ui = useUiStore()
const countries = ['DE', 'AT', 'CH']

onMounted(() => {
  void docsStore.ensureLoaded()
})

let firstActivation = true
onActivated(async () => {
  if (firstActivation) {
    firstActivation = false
    return
  }
  // В фоне мог завершиться upload/индексация — обновляем реестр документов.
  await docsStore.fetchAll()
})

const filteredDocs = computed(() => {
  const query = ui.search.trim().toLowerCase()
  if (!query) return docsStore.items
  return docsStore.items.filter((doc) =>
    [doc.display_name, doc.filename, doc.country, doc.external_code, doc.doc_type]
      .filter(Boolean)
      .some((value) => String(value).toLowerCase().includes(query)),
  )
})

// --- загрузка: drag&drop + выбор файлов (фоновая задача в jobs-store)
const dropzoneRef = ref<HTMLElement | null>(null)
const fileInputRef = ref<HTMLInputElement | null>(null)
const uploadCountry = ref('')
const uploadDocType = ref('')
const uploadExternalCode = ref('')

function pickFiles() {
  fileInputRef.value?.click()
}

function onFileInputChange(event: Event) {
  const input = event.target as HTMLInputElement
  void handleFiles(input.files)
  input.value = ''
}

async function handleFiles(files: File[] | FileList | null) {
  const list = Array.from(files ?? [])
  const allowed = list.filter((file) => /\.(pdf|docx|txt)$/i.test(file.name))
  if (list.length > 0 && allowed.length < list.length) {
    toast.warning('Поддерживаются только PDF, DOCX и TXT — часть файлов пропущена')
  }
  if (allowed.length === 0) return
  if (jobs.upload.active) {
    toast.warning('Загрузка уже идёт — дождитесь завершения')
    return
  }
  await jobs.uploadFiles(allowed, {
    country: uploadCountry.value || undefined,
    doc_type: uploadDocType.value.trim() || undefined,
    external_code: uploadExternalCode.value.trim() || undefined,
  })
}

const { isOverDropZone } = useDropZone(dropzoneRef, {
  onDrop: (files) => {
    void handleFiles(files)
  },
})

// --- редактирование метаданных
const editDoc = ref<DocumentDto | null>(null)
const editForm = reactive({ country: '', external_code: '', doc_type: '' })
const editError = ref('')
const savingEdit = ref(false)

function openEdit(doc: DocumentDto) {
  editDoc.value = doc
  editError.value = ''
  editForm.country = doc.country ?? ''
  editForm.external_code = doc.external_code ?? ''
  editForm.doc_type = doc.doc_type ?? ''
}

async function saveEdit() {
  if (!editDoc.value) return
  savingEdit.value = true
  try {
    await docsStore.updateDocument(editDoc.value.id, {
      country: editForm.country || null,
      external_code: editForm.external_code.trim() || null,
      doc_type: editForm.doc_type.trim() || null,
    })
    toast.success('Метаданные сохранены')
    editDoc.value = null
  } catch (error) {
    if (apiErrorStatus(error) === 409) {
      editError.value = 'Код external_code уже занят другим документом.'
    } else {
      editError.value = apiErrorMessage(error)
    }
  } finally {
    savingEdit.value = false
  }
}

// --- удаление с подтверждением
const deleteDoc = ref<DocumentDto | null>(null)
const deleting = ref(false)

async function confirmDelete() {
  if (!deleteDoc.value) return
  const target = deleteDoc.value
  deleting.value = true
  try {
    await docsStore.deleteDocument(target.id)
    toast.success(`Документ удалён: ${target.display_name}`)
    deleteDoc.value = null
  } catch (error) {
    toast.error(`Ошибка удаления: ${apiErrorMessage(error)}`)
  } finally {
    deleting.value = false
  }
}

function docStatus(doc: DocumentDto) {
  if (doc.sentences_count > 0) {
    return { label: 'индексирован', dot: 'bg-accent' }
  }
  return { label: 'без индекса', dot: 'bg-slate-300' }
}

// --- KWIC панель
const kwicInput = ref('')
const kwicDoc = computed(
  () => docsStore.items.find((doc) => doc.id === docsStore.kwicDocId) ?? null,
)
const kwicRows = computed(() =>
  docsStore.kwicItems.map((item) => ({
    ...item,
    segments: highlightSegments(item.target_sentence, [item.word_form, docsStore.kwicLemma]),
  })),
)

function openKwic(doc: DocumentDto) {
  kwicInput.value = ''
  docsStore.openKwic(doc.id)
}

async function runKwic() {
  const docId = docsStore.kwicDocId
  const lemma = kwicInput.value.trim()
  if (!docId) return
  if (!lemma) {
    toast.warning('Введите лемму для поиска контекстов')
    return
  }
  await docsStore.loadKwic(docId, lemma)
}
</script>

<template>
  <div>
  <div class="space-y-5">
    <PageHeader title="Документы" subtitle="Реестр корпуса: метаданные, индексация, KWIC.">
      <template #actions>
        <button
          type="button"
          class="inline-flex h-8 items-center gap-2 rounded-md border border-hairline bg-white px-3 text-xs text-slate-600 hover:bg-slate-50"
          :disabled="docsStore.loading"
          @click="docsStore.fetchAll()"
        >
          <RefreshCw class="h-3.5 w-3.5" :class="{ 'animate-spin': docsStore.loading }" />
          Обновить
        </button>
      </template>
    </PageHeader>

    <section v-if="ui.uploadOpen" class="rounded-xl border border-slate-200 bg-white p-4">
      <div class="mb-3 flex items-center justify-between">
        <h2 class="text-sm font-semibold text-slate-700">Загрузка документов</h2>
        <button
          type="button"
          class="rounded p-1 text-slate-500 hover:bg-slate-100 hover:text-slate-600"
          aria-label="Скрыть загрузку"
          @click="ui.closeUpload()"
        >
          <X class="h-4 w-4" />
        </button>
      </div>
      <div class="mb-3 grid gap-2 sm:grid-cols-3">
        <label class="text-xs text-slate-500">
          Страна
          <select
            v-model="uploadCountry"
            class="mt-1 h-9 w-full rounded-md border border-slate-200 bg-white px-2 text-sm text-slate-700"
          >
            <option value="">не указана</option>
            <option v-for="c in countries" :key="c" :value="c">{{ c }}</option>
          </select>
        </label>
        <label class="text-xs text-slate-500">
          Тип документа
          <input
            v-model="uploadDocType"
            type="text"
            placeholder="полиция, речь…"
            class="mt-1 h-9 w-full rounded-md border border-slate-200 bg-white px-3 text-sm text-slate-700"
          />
        </label>
        <label class="text-xs text-slate-500">
          Код (external_code)
          <input
            v-model="uploadExternalCode"
            type="text"
            placeholder="DE-01"
            class="mt-1 h-9 w-full rounded-md border border-slate-200 bg-white px-3 text-sm text-slate-700"
          />
        </label>
      </div>
      <div
        ref="dropzoneRef"
        class="flex flex-col items-center justify-center gap-2 rounded-lg border-2 border-dashed px-4 py-8 text-center transition-colors"
        :class="isOverDropZone ? 'border-slate-800 bg-slate-100' : 'border-slate-200 bg-slate-50'"
      >
        <FileUp class="h-8 w-8 text-slate-500" />
        <p class="text-sm text-slate-600">Перетащите PDF, DOCX или TXT сюда</p>
        <button
          type="button"
          class="inline-flex h-9 items-center gap-2 rounded-md bg-slate-900 px-3 text-sm font-medium text-white hover:bg-slate-800 disabled:opacity-50"
          :disabled="jobs.upload.active"
          @click="pickFiles"
        >
          <LoaderCircle v-if="jobs.upload.active" class="h-4 w-4 animate-spin" />
          <Upload v-else class="h-4 w-4" />
          Выбрать файлы
        </button>
        <input
          ref="fileInputRef"
          type="file"
          multiple
          accept=".pdf,.docx,.txt"
          class="hidden"
          @change="onFileInputChange"
        />
        <div
          v-if="jobs.upload.active || jobs.upload.finished"
          class="mt-2 w-full max-w-md space-y-1.5"
        >
          <div
            v-if="jobs.upload.active"
            class="flex items-center gap-2 text-xs text-slate-600"
          >
            <LoaderCircle class="h-3.5 w-3.5 shrink-0 animate-spin text-accent" />
            <span class="truncate">{{ jobs.upload.stage || 'Загрузка…' }}</span>
            <span class="ml-auto shrink-0 tabular-nums text-slate-500">
              {{ jobs.upload.percent }}%
            </span>
          </div>
          <div
            v-if="jobs.upload.active"
            class="h-1.5 w-full overflow-hidden rounded-full bg-slate-100"
          >
            <div
              class="h-full rounded-full bg-accent transition-all"
              :style="{ width: `${jobs.upload.percent}%` }"
            />
          </div>
          <p
            v-if="jobs.upload.active && jobs.upload.total > 1"
            class="text-[11px] tabular-nums text-slate-500"
          >
            Файл {{ Math.min(jobs.upload.completed + 1, jobs.upload.total) }} из {{ jobs.upload.total }}
          </p>
          <p v-if="jobs.upload.finished && jobs.upload.summary" class="text-xs text-slate-500">
            {{ jobs.upload.summary }}
          </p>
          <ul
            v-if="jobs.upload.errors.length"
            class="space-y-0.5 text-left text-xs text-rose-700"
          >
            <li v-for="(err, idx) in jobs.upload.errors" :key="idx" class="wrap-anywhere">
              {{ err }}
            </li>
          </ul>
        </div>
      </div>
    </section>

    <section class="overflow-hidden rounded-xl border border-hairline bg-white">
      <table class="min-w-full divide-y divide-slate-200 text-sm">
        <thead class="bg-slate-50 text-left text-xs uppercase tracking-wide text-slate-500">
          <tr>
            <th class="px-3 py-1.5 font-medium">Документ</th>
            <th class="px-3 py-1.5 font-medium">Страна</th>
            <th class="px-3 py-1.5 font-medium">Код</th>
            <th class="px-3 py-1.5 font-medium">Тип</th>
            <th class="px-3 py-1.5 font-medium">Предложения</th>
            <th class="px-3 py-1.5 font-medium">Статус</th>
            <th class="px-3 py-1.5 text-right font-medium">Действия</th>
          </tr>
        </thead>
        <tbody class="divide-y divide-slate-100">
          <tr v-for="doc in filteredDocs" :key="doc.id" class="hover:bg-slate-50">
            <td class="px-3 py-1.5">
              <div class="font-medium text-slate-800">{{ doc.display_name }}</div>
              <div v-if="doc.title && doc.title !== doc.filename" class="text-xs text-slate-500">
                {{ doc.filename }}
              </div>
            </td>
            <td class="px-3 py-1.5 text-slate-600">{{ doc.country || '—' }}</td>
            <td class="px-3 py-1.5 text-slate-600">{{ doc.external_code || '—' }}</td>
            <td class="px-3 py-1.5 text-slate-600">{{ doc.doc_type || '—' }}</td>
            <td class="px-3 py-1.5 tabular-nums text-slate-600">{{ doc.sentences_count }}</td>
            <td class="px-3 py-1.5">
              <span class="inline-flex items-center gap-1.5 text-xs text-slate-600">
                <span class="h-1.5 w-1.5 rounded-full" :class="docStatus(doc).dot"></span>
                {{ docStatus(doc).label }}
              </span>
            </td>
            <td class="px-3 py-1.5">
              <div class="flex justify-end gap-0.5">
                <button
                  type="button"
                  class="rounded p-1 text-slate-500 hover:bg-slate-100 hover:text-slate-800"
                  title="KWIC-контексты"
                  @click="openKwic(doc)"
                >
                  <Search class="h-4 w-4" />
                </button>
                <button
                  type="button"
                  class="rounded p-1 text-slate-500 hover:bg-slate-100 hover:text-slate-800"
                  title="Метаданные"
                  @click="openEdit(doc)"
                >
                  <Pencil class="h-4 w-4" />
                </button>
                <button
                  type="button"
                  class="rounded p-1 text-slate-500 hover:bg-rose-50 hover:text-rose-600"
                  title="Удалить"
                  @click="deleteDoc = doc"
                >
                  <Trash2 class="h-4 w-4" />
                </button>
              </div>
            </td>
          </tr>
        </tbody>
      </table>
      <div
        v-if="!docsStore.loading && filteredDocs.length === 0"
        class="flex flex-col items-center gap-2 px-3 py-8 text-center text-sm text-slate-500"
      >
        <FileText class="h-7 w-7 text-slate-500" />
        <p>
          {{ docsStore.items.length === 0 ? 'Документов пока нет — загрузите первый файл.' : 'Ничего не найдено по фильтру.' }}
        </p>
      </div>
      <div v-if="docsStore.error" class="border-t border-hairline px-3 py-2 text-xs text-rose-700">
        {{ docsStore.error }}
      </div>
    </section>
  </div>

  <div v-if="editDoc" class="fixed inset-0 z-40 flex items-center justify-center bg-slate-900/40 p-4">
    <div class="w-full max-w-md rounded-xl border border-slate-300 bg-white p-5">
      <div class="mb-4 flex items-center justify-between">
        <h2 class="text-sm font-semibold text-slate-800">Метаданные — {{ editDoc.display_name }}</h2>
        <button
          type="button"
          class="rounded p-1 text-slate-500 hover:bg-slate-100"
          aria-label="Закрыть"
          @click="editDoc = null"
        >
          <X class="h-4 w-4" />
        </button>
      </div>
      <div class="space-y-3">
        <label class="block text-xs text-slate-500">
          Страна
          <select
            v-model="editForm.country"
            class="mt-1 h-9 w-full rounded-md border border-slate-200 bg-white px-2 text-sm text-slate-700"
          >
            <option value="">не указана</option>
            <option v-for="c in countries" :key="c" :value="c">{{ c }}</option>
          </select>
        </label>
        <label class="block text-xs text-slate-500">
          Код (external_code)
          <input
            v-model="editForm.external_code"
            type="text"
            class="mt-1 h-9 w-full rounded-md border border-slate-200 px-3 text-sm text-slate-700"
          />
        </label>
        <label class="block text-xs text-slate-500">
          Тип документа
          <input
            v-model="editForm.doc_type"
            type="text"
            class="mt-1 h-9 w-full rounded-md border border-slate-200 px-3 text-sm text-slate-700"
          />
        </label>
      </div>
      <p
        v-if="editError"
        class="mt-3 rounded-md border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700"
      >
        {{ editError }}
      </p>
      <div class="mt-5 flex justify-end gap-2">
        <button
          type="button"
          class="h-9 rounded-md border border-slate-200 px-3 text-sm text-slate-600 hover:bg-slate-50"
          @click="editDoc = null"
        >
          Отмена
        </button>
        <button
          type="button"
          class="inline-flex h-9 items-center gap-2 rounded-md bg-slate-900 px-3 text-sm font-medium text-white hover:bg-slate-800"
          :disabled="savingEdit"
          @click="saveEdit"
        >
          <LoaderCircle v-if="savingEdit" class="h-4 w-4 animate-spin" />
          <Check v-else class="h-4 w-4" />
          Сохранить
        </button>
      </div>
    </div>
  </div>

  <div v-if="deleteDoc" class="fixed inset-0 z-40 flex items-center justify-center bg-slate-900/40 p-4">
    <div class="w-full max-w-sm rounded-xl border border-slate-300 bg-white p-5">
      <h2 class="text-sm font-semibold text-slate-800">Удалить документ?</h2>
      <p class="mt-2 text-sm text-slate-500">
        Будут удалены «{{ deleteDoc.display_name }}», его предложения, лексический индекс и
        попадания параметров. Действие необратимо.
      </p>
      <div class="mt-5 flex justify-end gap-2">
        <button
          type="button"
          class="h-9 rounded-md border border-slate-200 px-3 text-sm text-slate-600 hover:bg-slate-50"
          @click="deleteDoc = null"
        >
          Отмена
        </button>
        <button
          type="button"
          class="inline-flex h-9 items-center gap-2 rounded-md bg-rose-600 px-3 text-sm font-medium text-white hover:bg-rose-500"
          :disabled="deleting"
          @click="confirmDelete"
        >
          <LoaderCircle v-if="deleting" class="h-4 w-4 animate-spin" />
          <Trash2 v-else class="h-4 w-4" />
          Удалить
        </button>
      </div>
    </div>
  </div>

  <div v-if="kwicDoc" class="fixed inset-0 z-30 flex justify-end bg-slate-900/30">
    <div class="flex h-full w-full max-w-md flex-col border-l border-hairline bg-white">
      <div class="flex items-center justify-between border-b border-hairline px-4 py-3">
        <div class="min-w-0">
          <h2 class="truncate text-sm font-semibold text-slate-800">KWIC — {{ kwicDoc.display_name }}</h2>
          <p class="text-xs text-slate-500">Контексты вхождений леммы</p>
        </div>
        <button
          type="button"
          class="rounded p-1 text-slate-500 hover:bg-slate-100 hover:text-slate-600"
          aria-label="Закрыть KWIC"
          @click="docsStore.closeKwic()"
        >
          <X class="h-4 w-4" />
        </button>
      </div>
      <div class="flex gap-2 border-b border-slate-100 px-4 py-3">
        <input
          v-model="kwicInput"
          type="text"
          placeholder="Лемма, например Bundeswehr"
          class="h-9 flex-1 rounded-md border border-slate-200 px-3 text-sm text-slate-700"
          @keyup.enter="runKwic"
        />
        <button
          type="button"
          class="inline-flex h-9 items-center gap-2 rounded-md bg-slate-900 px-3 text-sm font-medium text-white hover:bg-slate-800"
          :disabled="docsStore.kwicLoading"
          @click="runKwic"
        >
          <LoaderCircle v-if="docsStore.kwicLoading" class="h-4 w-4 animate-spin" />
          <Search v-else class="h-4 w-4" />
          Найти
        </button>
      </div>
      <div class="flex-1 space-y-2 overflow-y-auto px-4 py-3">
        <p v-if="docsStore.kwicError" class="rounded-md border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700">
          {{ docsStore.kwicError }}
        </p>
        <p
          v-if="!docsStore.kwicLoading && docsStore.kwicLemma && !docsStore.kwicError"
          class="text-xs text-slate-500"
        >
          Найдено вхождений: <span class="tabular-nums">{{ kwicRows.length }}</span>
        </p>
        <p
          v-if="!docsStore.kwicLoading && docsStore.kwicLemma && kwicRows.length === 0 && !docsStore.kwicError"
          class="text-sm text-slate-500"
        >
          Вхождений леммы «{{ docsStore.kwicLemma }}» не найдено.
        </p>
        <div v-for="(row, index) in kwicRows" :key="index" class="rounded-md border border-slate-200 p-3">
          <p class="wrap-anywhere text-sm leading-relaxed text-slate-700">
            <span
              v-for="(segment, segIndex) in row.segments"
              :key="segIndex"
              :class="segment.highlight ? 'rounded bg-amber-200 px-0.5 text-slate-900' : ''"
            >{{ segment.text }}</span>
          </p>
          <p class="mt-1 text-xs tabular-nums text-slate-500">
            позиция {{ row.position }}<span v-if="row.word_form"> · {{ row.word_form }}</span>
          </p>
        </div>
      </div>
    </div>
  </div>
  </div>
</template>
