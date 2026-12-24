<script setup lang="ts">
import { onMounted, reactive, ref } from 'vue'
import { toast } from 'vue-sonner'
import { LoaderCircle, Save } from 'lucide-vue-next'
import { apiV1 } from '@/api/client'
import type { LLMSettingsPayload, LLMSettingsView } from '@/api/types'
import { apiErrorMessage } from '@/lib/errors'

const view = ref<LLMSettingsView | null>(null)
const form = reactive({ provider: '', base_url: '', model: '', api_key: '' })
const loading = ref(false)
const saving = ref(false)

function applyView(data: LLMSettingsView) {
  view.value = data
  form.provider = data.provider
  form.base_url = data.base_url
  form.model = data.model
  form.api_key = ''
}

async function loadSettings() {
  loading.value = true
  try {
    const { data } = await apiV1.get<LLMSettingsView>('/llm/settings')
    applyView(data)
  } catch (error) {
    toast.error(`Не удалось загрузить настройки: ${apiErrorMessage(error)}`)
  } finally {
    loading.value = false
  }
}

onMounted(loadSettings)

async function saveSettings() {
  saving.value = true
  try {
    const payload: LLMSettingsPayload = {
      provider: form.provider || null,
      base_url: form.base_url.trim() || null,
      model: form.model.trim() || null,
      api_key: form.api_key.trim() || null,
    }
    const { data } = await apiV1.post<LLMSettingsView>('/llm/settings', payload)
    applyView(data)
    toast.success(`Сохранено: ${data.provider} | ${data.model}`)
  } catch (error) {
    toast.error(`Не удалось сохранить настройки: ${apiErrorMessage(error)}`)
  } finally {
    saving.value = false
  }
}
</script>

<template>
  <div class="space-y-5">
    <div>
      <h1 class="text-lg font-semibold">Настройки LLM</h1>
      <p class="text-sm text-slate-500">
        Провайдер, модель и API-ключ для LLM-контура (ключ хранится на сервере).
      </p>
    </div>

    <section class="max-w-2xl rounded-xl border border-slate-200 bg-white p-5">
      <div class="space-y-4">
        <label class="block text-xs text-slate-500">
          Провайдер
          <select
            v-model="form.provider"
            class="mt-1 h-9 w-full rounded-md border border-slate-200 bg-white px-2 text-sm text-slate-700"
          >
            <option v-for="provider in view?.providers ?? []" :key="provider" :value="provider">
              {{ provider }}
            </option>
          </select>
        </label>
        <label class="block text-xs text-slate-500">
          Base URL
          <input
            v-model="form.base_url"
            type="text"
            class="mt-1 h-9 w-full rounded-md border border-slate-200 px-3 text-sm text-slate-700"
          />
        </label>
        <label class="block text-xs text-slate-500">
          Модель
          <input
            v-model="form.model"
            type="text"
            class="mt-1 h-9 w-full rounded-md border border-slate-200 px-3 text-sm text-slate-700"
          />
        </label>
        <div class="text-xs text-slate-500">
          <p v-if="view?.has_key">
            API-ключ сохранён: <code class="rounded bg-slate-100 px-1">{{ view.key_mask }}</code>.
            Оставьте поле пустым, чтобы не менять его.
          </p>
          <p v-else>API-ключ ещё не задан.</p>
        </div>
        <label class="block text-xs text-slate-500">
          API-ключ
          <input
            v-model="form.api_key"
            type="password"
            :placeholder="view?.key_mask || 'Вставьте ключ провайдера'"
            class="mt-1 h-9 w-full rounded-md border border-slate-200 px-3 text-sm text-slate-700"
          />
        </label>
      </div>
      <div class="mt-5 flex justify-end">
        <button
          type="button"
          class="inline-flex h-9 items-center gap-2 rounded-md bg-slate-900 px-4 text-sm font-medium text-white hover:bg-slate-800 disabled:opacity-50"
          :disabled="saving || loading"
          @click="saveSettings"
        >
          <LoaderCircle v-if="saving" class="h-4 w-4 animate-spin" />
          <Save v-else class="h-4 w-4" />
          Сохранить настройки
        </button>
      </div>
    </section>
  </div>
</template>
