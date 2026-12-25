import { defineStore } from 'pinia'
import { toast } from 'vue-sonner'
import { apiV1 } from '@/api/client'
import type {
  CompareJobStartResponse,
  CompareJobStatus,
  CompareResponse,
  LlmFilterResult,
  ParameterDto,
  RunPayload,
  RunResultDto,
  StatusResponse,
  UploadResponse,
} from '@/api/types'
import { useDocumentsStore } from '@/stores/documents'
import { apiErrorMessage } from '@/lib/errors'

/**
 * Общий reactive-store фоновых задач: загрузка/индексация документов,
 * поллинг сравнения и массовый прогон матрицы (+ LLM-проверка).
 * Задачи живут вне компонентов: при переключении вкладок запросы и поллинг
 * продолжаются, а при возврате виджет/статус-бар показывает актуальное состояние.
 */

export type JobTab = 'documents' | 'compare' | 'matrix'

export interface UploadJobState {
  active: boolean
  finished: boolean
  fileName: string
  percent: number
  stage: string
  completed: number
  total: number
  errors: string[]
  summary: string
}

export interface CompareJobState {
  active: boolean
  jobId: string
  status: CompareJobStatus | null
  result: CompareResponse | null
  error: string
  errorStage: string
  activeUseLlm: boolean
  elapsedSec: number
  stageStartedElapsed: number
  cancelRequested: boolean
  cancelling: boolean
}

export interface MatrixRunOptions {
  params: ParameterDto[]
  documentId: number | null
  useLlm: boolean
  freq?: { minFreq: number; maxFreq: number; minLetters: number }
}

export interface MatrixJobState {
  active: boolean
  done: number
  total: number
  percent: number
  message: string
  detail: string
  errors: string[]
  useLlm: boolean
  summary: string
  finishedAt: number | null
}

export interface UploadMetaFields {
  country?: string
  doc_type?: string
  external_code?: string
}

const UPLOAD_POLL_INTERVAL_MS = 1500
const UPLOAD_POLL_MAX_ATTEMPTS = 160
const COMPARE_POLL_INTERVAL_MS = 800
export const MATRIX_LLM_CODES = ['P1', 'P3', 'P9']

let comparePollTimer: number | null = null
let compareClockTimer: number | null = null

function clearCompareTimers() {
  if (comparePollTimer !== null) {
    window.clearTimeout(comparePollTimer)
    comparePollTimer = null
  }
  if (compareClockTimer !== null) {
    window.clearInterval(compareClockTimer)
    compareClockTimer = null
  }
}

function initialCompareStatus(resp: CompareJobStartResponse): CompareJobStatus {
  const now = Date.now() / 1000
  return {
    job_id: resp.job_id,
    status: (resp.status as CompareJobStatus['status']) ?? 'queued',
    stage: 'init',
    stage_label: 'В очереди',
    done: 0,
    total: 0,
    percent: 0,
    retry_attempt: 0,
    retry_max: 0,
    retry_wait_sec: 0,
    retry_reason: '',
    started_at: now,
    updated_at: now,
    elapsed_sec: 0,
    timeout_sec: resp.timeout_sec,
    cancel_requested: false,
    error: null,
    result: null,
  }
}

function emptyUploadState(): UploadJobState {
  return {
    active: false,
    finished: false,
    fileName: '',
    percent: 0,
    stage: '',
    completed: 0,
    total: 0,
    errors: [],
    summary: '',
  }
}

function emptyCompareState(): CompareJobState {
  return {
    active: false,
    jobId: '',
    status: null,
    result: null,
    error: '',
    errorStage: '',
    activeUseLlm: false,
    elapsedSec: 0,
    stageStartedElapsed: 0,
    cancelRequested: false,
    cancelling: false,
  }
}

function emptyMatrixState(): MatrixJobState {
  return {
    active: false,
    done: 0,
    total: 0,
    percent: 0,
    message: '',
    detail: '',
    errors: [],
    useLlm: false,
    summary: '',
    finishedAt: null,
  }
}

export const useJobsStore = defineStore('jobs', {
  state: () => ({
    upload: emptyUploadState() as UploadJobState,
    compare: emptyCompareState() as CompareJobState,
    matrix: emptyMatrixState() as MatrixJobState,
  }),
  getters: {
    /** Какие вкладки сейчас имеют активную фоновую задачу (для индикатора в меню). */
    tabActivity: (state): Record<JobTab, boolean> => ({
      documents: state.upload.active,
      compare: state.compare.active,
      matrix: state.matrix.active,
    }),
  },
  actions: {
    // ---------------------------------------------------------------- загрузка

    async uploadFiles(files: File[], meta: UploadMetaFields) {
      if (this.upload.active) return
      const list = files.filter((file) => /\.(pdf|docx|txt)$/i.test(file.name))
      if (list.length === 0) return
      this.upload = {
        ...emptyUploadState(),
        active: true,
        total: list.length,
        stage: 'Подготовка…',
      }
      try {
        for (const file of list) {
          this.upload.fileName = file.name
          this.upload.percent = 0
          this.upload.stage = `Загрузка «${file.name}»`
          try {
            const form = new FormData()
            form.append('file', file)
            if (meta.country) form.append('country', meta.country)
            if (meta.doc_type) form.append('doc_type', meta.doc_type)
            if (meta.external_code) form.append('external_code', meta.external_code)
            const { data } = await apiV1.post<UploadResponse>('/documents', form, {
              onUploadProgress: (event) => {
                if (event.total) {
                  this.upload.percent = Math.min(
                    90,
                    Math.round((event.loaded / event.total) * 90),
                  )
                }
              },
            })
            this.upload.stage = `Индексация «${file.name}»`
            this.upload.percent = 95
            const finalStatus = await this.pollUploadStatus(data.task_id)
            if (finalStatus.status.startsWith('ошибка')) {
              throw new Error(finalStatus.status)
            }
            this.upload.completed += 1
            this.upload.percent = 100
            toast.success(`Документ загружен: ${file.name}`)
          } catch (error) {
            const message = `«${file.name}»: ${apiErrorMessage(error)}`
            this.upload.errors.push(message)
            toast.error(`Ошибка загрузки ${message}`)
          }
        }
      } finally {
        this.upload.active = false
        this.upload.finished = true
        this.upload.stage = ''
        this.upload.summary = this.upload.errors.length
          ? `Загружено ${this.upload.completed} из ${this.upload.total}, ошибок: ${this.upload.errors.length}`
          : `Загружено документов: ${this.upload.completed}`
        await useDocumentsStore().fetchAll()
      }
    },

    async pollUploadStatus(taskId: string): Promise<StatusResponse> {
      let last: StatusResponse = { task_id: taskId, status: 'в очереди' }
      for (let attempt = 0; attempt < UPLOAD_POLL_MAX_ATTEMPTS; attempt += 1) {
        try {
          const { data } = await apiV1.get<StatusResponse>(`/status/${taskId}`)
          last = data
          const text = data.status ?? ''
          if (
            this.upload.active &&
            text &&
            !text.startsWith('готово') &&
            !text.startsWith('ошибка')
          ) {
            this.upload.stage = `Индексация «${this.upload.fileName}»: ${text}`
          }
        } catch {
          // разовый сбой сети не прерывает ожидание индексации
        }
        const status = last.status ?? ''
        if (
          status.startsWith('готово') ||
          status.startsWith('ошибка') ||
          status.includes('не найдена')
        ) {
          return last
        }
        await new Promise((resolve) => window.setTimeout(resolve, UPLOAD_POLL_INTERVAL_MS))
      }
      return last
    },

    // ---------------------------------------------------------------- сравнение

    async startCompare(payload: {
      doc_a_id: number
      doc_b_id: number
      use_llm: boolean
      limit: number
    }) {
      if (this.compare.active) return
      clearCompareTimers()
      this.compare = {
        ...emptyCompareState(),
        active: true,
        activeUseLlm: payload.use_llm,
      }
      try {
        const { data } = await apiV1.post<CompareJobStartResponse>('/compare/jobs', payload)
        this.compare.jobId = data.job_id
        this.compare.status = initialCompareStatus(data)
        this.startCompareClock()
        this.scheduleComparePoll(data.job_id)
      } catch (error) {
        this.compare.active = false
        clearCompareTimers()
        this.compare.error = apiErrorMessage(error)
        toast.error(`Ошибка сравнения: ${this.compare.error}`)
      }
    },

    startCompareClock() {
      if (compareClockTimer !== null) window.clearInterval(compareClockTimer)
      compareClockTimer = window.setInterval(() => {
        this.compare.elapsedSec += 1
      }, 1000)
    },

    scheduleComparePoll(id: string) {
      comparePollTimer = window.setTimeout(() => {
        void this.pollCompare(id)
      }, COMPARE_POLL_INTERVAL_MS)
    },

    async pollCompare(id: string) {
      comparePollTimer = null
      try {
        const { data } = await apiV1.get<CompareJobStatus>(`/compare/jobs/${id}`)
        const previousStage = this.compare.status?.stage
        this.compare.elapsedSec = Math.max(
          this.compare.elapsedSec,
          Math.ceil(data.elapsed_sec),
        )
        this.compare.status = data
        this.compare.cancelRequested = data.cancel_requested
        if (data.status === 'running' && data.stage !== previousStage) {
          this.compare.stageStartedElapsed = Math.ceil(data.elapsed_sec)
        }
        if (data.status === 'done') {
          this.finishCompareSuccess(data)
          return
        }
        if (data.status === 'error') {
          this.finishCompareError(data)
          return
        }
        if (data.status === 'cancelled') {
          this.finishCompareCancelled()
          return
        }
      } catch (error) {
        this.compare.active = false
        clearCompareTimers()
        this.compare.errorStage = this.compare.status?.stage_label ?? ''
        this.compare.error = apiErrorMessage(error)
        toast.error(`Ошибка сравнения: ${this.compare.error}`)
        return
      }
      this.scheduleComparePoll(id)
    },

    finishCompareSuccess(status: CompareJobStatus) {
      this.compare.active = false
      clearCompareTimers()
      const response = status.result
      if (!response) {
        this.compare.error = 'Задача завершена без результата'
        this.compare.errorStage = status.stage_label
        return
      }
      this.compare.result = response
      toast.success('Сравнение выполнено')
    },

    finishCompareError(status: CompareJobStatus) {
      this.compare.active = false
      clearCompareTimers()
      this.compare.status = status
      this.compare.errorStage = status.stage_label || ''
      this.compare.error = status.error || 'Ошибка сравнения'
      toast.error(`Ошибка сравнения: ${this.compare.error}`)
    },

    finishCompareCancelled() {
      this.compare.active = false
      clearCompareTimers()
      toast.warning('Сравнение отменено')
    },

    async cancelCompare() {
      const id = this.compare.jobId
      if (!id || this.compare.cancelRequested || this.compare.cancelling) return
      this.compare.cancelling = true
      try {
        await apiV1.post(`/compare/jobs/${id}/cancel`)
        this.compare.cancelRequested = true
      } catch (error) {
        toast.error(`Не удалось отменить: ${apiErrorMessage(error)}`)
      } finally {
        this.compare.cancelling = false
      }
    },

    // ---------------------------------------------------------------- матрица

    async startMatrixRun(options: MatrixRunOptions) {
      if (this.matrix.active) return
      const params = options.params
      const llmCodes = options.useLlm
        ? params.filter((param) => MATRIX_LLM_CODES.includes(param.code)).map((param) => param.code)
        : []
      const totalSteps = Math.max(1, params.length + llmCodes.length)
      this.matrix = {
        ...emptyMatrixState(),
        active: true,
        total: totalSteps,
        message: 'Подготовка…',
        useLlm: options.useLlm,
      }
      const basePayload: RunPayload = {}
      if (options.documentId !== null) basePayload.document_ids = [options.documentId]
      try {
        for (let index = 0; index < params.length; index += 1) {
          const param = params[index]
          this.matrix.message = `${index + 1}/${totalSteps}: ${param.code} ${param.name}…`
          this.matrix.detail = param.query_type
          const payload: RunPayload = { ...basePayload }
          if (param.query_type === 'FREQUENCY_RANGE' && options.freq) {
            payload.min_freq = options.freq.minFreq
            payload.max_freq = options.freq.maxFreq
            payload.min_letters = options.freq.minLetters
          }
          try {
            await apiV1.post<RunResultDto>(`/run/${encodeURIComponent(param.code)}`, payload)
          } catch (error) {
            this.matrix.errors.push(`${param.code}: ${apiErrorMessage(error)}`)
          }
          this.matrix.done += 1
          this.matrix.percent = Math.round((this.matrix.done / totalSteps) * 100)
        }
        for (let index = 0; index < llmCodes.length; index += 1) {
          const code = llmCodes[index]
          this.matrix.message =
            `${params.length + index + 1}/${totalSteps}: LLM-проверка ${code}…`
          this.matrix.detail = 'LLM-фильтр модальности / феминитивов'
          try {
            const { data } = await apiV1.post<LlmFilterResult>(
              `/llm-filter/${encodeURIComponent(code)}`,
              { document_id: options.documentId },
            )
            this.matrix.detail = `${code}: осталось ${data.remaining} из ${data.total}`
          } catch (error) {
            this.matrix.errors.push(`${code} LLM: ${apiErrorMessage(error)}`)
          }
          this.matrix.done += 1
          this.matrix.percent = Math.round((this.matrix.done / totalSteps) * 100)
        }
      } finally {
        this.matrix.active = false
        this.matrix.done = totalSteps
        this.matrix.percent = 100
        this.matrix.finishedAt = Date.now()
        const llmNote = options.useLlm ? ' + LLM (P1, P3, P9)' : ''
        if (this.matrix.errors.length) {
          this.matrix.summary = `Матрица${llmNote}: ошибок ${this.matrix.errors.length}`
          toast.error(`Часть параметров не прогнана: ${this.matrix.errors.join('; ')}`)
        } else {
          this.matrix.summary = `Матрица${llmNote}: параметров ${params.length}`
          toast.success(this.matrix.summary)
        }
      }
    },
  },
})

