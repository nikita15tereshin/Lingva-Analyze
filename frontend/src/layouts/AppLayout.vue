<script setup lang="ts">
import { computed } from 'vue'
import { RouterLink, RouterView, useRouter } from 'vue-router'
import { Toaster } from 'vue-sonner'
import 'vue-sonner/style.css'
import {
  BookOpen,
  Columns2,
  FileText,
  LayoutDashboard,
  LoaderCircle,
  Search,
  Settings,
  Table2,
  Upload,
} from 'lucide-vue-next'
import { useJobsStore } from '@/stores/jobs'
import { useUiStore } from '@/stores/ui'

const ui = useUiStore()
const jobs = useJobsStore()
const router = useRouter()

const search = computed({
  get: () => ui.search,
  set: (value: string) => ui.setSearch(value),
})

function goUpload() {
  ui.openUpload()
  if (router.currentRoute.value.name !== 'documents') {
    void router.push('/')
  }
}
</script>

<template>
  <div class="flex min-h-screen bg-slate-50 text-slate-900">
    <aside class="flex w-60 shrink-0 flex-col border-r border-hairline bg-white">
      <div class="flex h-14 items-center gap-2 px-4">
        <span class="inline-flex h-6 w-6 items-center justify-center rounded-md bg-accent text-xs font-semibold text-white">
          L
        </span>
        <span class="text-sm font-semibold tracking-wide text-slate-800">
          Lingva-Analyze
        </span>
      </div>
      <nav class="flex flex-1 flex-col gap-1 px-3 py-3 text-sm">
        <RouterLink
          to="/dashboard"
          class="flex items-center gap-2 rounded-md px-3 py-2 text-slate-600 hover:bg-slate-100 hover:text-slate-900"
          active-class="bg-slate-100 font-medium text-slate-900"
        >
          <LayoutDashboard class="h-4 w-4" />
          Дашборд
        </RouterLink>
        <RouterLink
          to="/"
          class="flex items-center gap-2 rounded-md px-3 py-2 text-slate-600 hover:bg-slate-100 hover:text-slate-900"
          active-class="bg-slate-100 font-medium text-slate-900"
        >
          <FileText class="h-4 w-4" />
          Документы
          <span
            v-if="jobs.tabActivity.documents"
            class="ml-auto inline-flex items-center"
            title="Идёт загрузка / индексация документа"
          >
            <LoaderCircle class="h-3.5 w-3.5 animate-spin text-accent" />
          </span>
        </RouterLink>
        <RouterLink
          to="/compare"
          class="flex items-center gap-2 rounded-md px-3 py-2 text-slate-600 hover:bg-slate-100 hover:text-slate-900"
          active-class="bg-slate-100 font-medium text-slate-900"
        >
          <Columns2 class="h-4 w-4" />
          Сравнение
          <span
            v-if="jobs.tabActivity.compare"
            class="ml-auto inline-flex items-center"
            title="Идёт сравнение документов"
          >
            <LoaderCircle class="h-3.5 w-3.5 animate-spin text-accent" />
          </span>
        </RouterLink>
        <RouterLink
          to="/matrix"
          class="flex items-center gap-2 rounded-md px-3 py-2 text-slate-600 hover:bg-slate-100 hover:text-slate-900"
          active-class="bg-slate-100 font-medium text-slate-900"
        >
          <Table2 class="h-4 w-4" />
          Матрица P1–P9
          <span
            v-if="jobs.tabActivity.matrix"
            class="ml-auto inline-flex items-center"
            title="Идёт прогон матрицы"
          >
            <LoaderCircle class="h-3.5 w-3.5 animate-spin text-accent" />
          </span>
        </RouterLink>
        <RouterLink
          to="/dictionaries"
          class="flex items-center gap-2 rounded-md px-3 py-2 text-slate-600 hover:bg-slate-100 hover:text-slate-900"
          active-class="bg-slate-100 font-medium text-slate-900"
        >
          <BookOpen class="h-4 w-4" />
          Словари
        </RouterLink>
        <RouterLink
          to="/settings"
          class="flex items-center gap-2 rounded-md px-3 py-2 text-slate-600 hover:bg-slate-100 hover:text-slate-900"
          active-class="bg-slate-100 font-medium text-slate-900"
        >
          <Settings class="h-4 w-4" />
          Настройки
        </RouterLink>
      </nav>
    </aside>

    <div class="flex min-w-0 flex-1 flex-col">
      <header class="flex h-14 items-center gap-3 border-b border-hairline bg-white px-4">
        <div class="relative w-full max-w-md">
          <Search class="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-500" />
          <input
            v-model="search"
            type="search"
            placeholder="Поиск по документам…"
            class="h-9 w-full rounded-md border border-slate-200 bg-slate-50 pl-9 pr-3 text-sm text-slate-700 outline-none focus:border-slate-400 focus:bg-white"
          />
        </div>
        <button
          type="button"
          class="ml-auto inline-flex h-9 items-center gap-2 rounded-md bg-accent px-3 text-sm font-medium text-white hover:bg-accent-hover"
          @click="goUpload"
        >
          <Upload class="h-4 w-4" />
          Upload
        </button>
      </header>
      <main class="min-w-0 flex-1 p-6">
        <!-- KeepAlive: вкладки не размонтируются, фильтры/таблицы/выбор документа живут между переходами -->
        <RouterView v-slot="{ Component }">
          <KeepAlive>
            <component :is="Component" />
          </KeepAlive>
        </RouterView>
      </main>
    </div>

    <Toaster position="top-right" />
  </div>
</template>
