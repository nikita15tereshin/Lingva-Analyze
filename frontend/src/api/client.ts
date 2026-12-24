import axios from 'axios'

// В dev-режиме baseURL пустой: запросы идут через proxy Vite ('/api' -> :8000).
// В production можно задать VITE_API_BASE (например, http://localhost:8000).
const baseURL = import.meta.env.VITE_API_BASE ?? ''

export const api = axios.create({ baseURL, timeout: 120_000 })
export const apiV1 = axios.create({
  baseURL: `${baseURL}/api/v1`,
  timeout: 120_000,
})
