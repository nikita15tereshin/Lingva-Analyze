import { defineStore } from 'pinia'
import { apiV1 } from '@/api/client'
import type {
  DocumentDto,
  DocumentMetadataPatch,
  KwicItem,
  KwicResponse,
  StatusResponse,
  UploadResponse,
} from '@/api/types'
import { apiErrorMessage } from '@/lib/errors'

export interface UploadMeta {
  country?: string
  doc_type?: string
  external_code?: string
}

interface DocumentsState {
  items: DocumentDto[]
  loaded: boolean
  loading: boolean
  error: string | null
  kwicDocId: number | null
  kwicLemma: string
  kwicItems: KwicItem[]
  kwicLoading: boolean
  kwicError: string | null
}

export const useDocumentsStore = defineStore('documents', {
  state: (): DocumentsState => ({
    items: [],
    loaded: false,
    loading: false,
    error: null,
    kwicDocId: null,
    kwicLemma: '',
    kwicItems: [],
    kwicLoading: false,
    kwicError: null,
  }),
  actions: {
    async fetchAll() {
      this.loading = true
      this.error = null
      try {
        const { data } = await apiV1.get<DocumentDto[]>('/documents')
        this.items = data
        this.loaded = true
      } catch (error) {
        this.error = apiErrorMessage(error)
      } finally {
        this.loading = false
      }
    },
    async ensureLoaded(force = false) {
      if (this.loaded && !force) return
      await this.fetchAll()
    },
    async updateDocument(id: number, patch: DocumentMetadataPatch) {
      const { data } = await apiV1.patch<DocumentDto>(`/documents/${id}`, patch)
      const index = this.items.findIndex((item) => item.id === id)
      if (index >= 0) this.items[index] = data
      else this.items.push(data)
      return data
    },
    async deleteDocument(id: number) {
      await apiV1.delete(`/documents/${id}`)
      this.items = this.items.filter((item) => item.id !== id)
      if (this.kwicDocId === id) this.closeKwic()
    },
    async uploadDocument(file: File, meta: UploadMeta) {
      const form = new FormData()
      form.append('file', file)
      if (meta.country) form.append('country', meta.country)
      if (meta.doc_type) form.append('doc_type', meta.doc_type)
      if (meta.external_code) form.append('external_code', meta.external_code)
      const { data } = await apiV1.post<UploadResponse>('/documents', form)
      return data
    },
    async fetchStatus(taskId: string) {
      const { data } = await apiV1.get<StatusResponse>(`/status/${taskId}`)
      return data
    },
    async waitForStatus(taskId: string, intervalMs = 1500, maxAttempts = 120) {
      let last: StatusResponse = { task_id: taskId, status: 'в очереди' }
      for (let attempt = 0; attempt < maxAttempts; attempt += 1) {
        last = await this.fetchStatus(taskId)
        const status = last.status ?? ''
        if (
          status.startsWith('готово') ||
          status.startsWith('ошибка') ||
          status.includes('не найдена')
        ) {
          return last
        }
        await new Promise((resolve) => setTimeout(resolve, intervalMs))
      }
      return last
    },
    openKwic(docId: number) {
      this.kwicDocId = docId
      this.kwicLemma = ''
      this.kwicItems = []
      this.kwicError = null
    },
    closeKwic() {
      this.kwicDocId = null
      this.kwicLemma = ''
      this.kwicItems = []
      this.kwicError = null
      this.kwicLoading = false
    },
    async loadKwic(docId: number, lemma: string) {
      this.kwicLoading = true
      this.kwicError = null
      this.kwicLemma = lemma
      try {
        const { data } = await apiV1.get<KwicResponse>(`/documents/${docId}/kwic`, {
          params: { lemma },
        })
        this.kwicItems = data.items
      } catch (error) {
        this.kwicError = apiErrorMessage(error)
        this.kwicItems = []
      } finally {
        this.kwicLoading = false
      }
    },
  },
})
