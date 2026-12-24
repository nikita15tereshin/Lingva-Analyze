import axios from 'axios'

/** Человекочитаемое сообщение об ошибке из axios/обычного Error. */
export function apiErrorMessage(error: unknown): string {
  if (axios.isAxiosError(error)) {
    const detail = (error.response?.data as { detail?: unknown } | undefined)?.detail
    if (typeof detail === 'string') return detail
    if (detail !== undefined && detail !== null) return JSON.stringify(detail)
    return error.message
  }
  return error instanceof Error ? error.message : String(error)
}

/** HTTP-статус ответа для axios-ошибки (или null). */
export function apiErrorStatus(error: unknown): number | null {
  if (axios.isAxiosError(error)) return error.response?.status ?? null
  return null
}
