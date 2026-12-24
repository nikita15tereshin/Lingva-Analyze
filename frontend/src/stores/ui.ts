import { defineStore } from 'pinia'

interface UiState {
  search: string
  uploadOpen: boolean
}

export const useUiStore = defineStore('ui', {
  state: (): UiState => ({ search: '', uploadOpen: true }),
  actions: {
    setSearch(value: string) {
      this.search = value
    },
    openUpload() {
      this.uploadOpen = true
    },
    closeUpload() {
      this.uploadOpen = false
    },
    toggleUpload() {
      this.uploadOpen = !this.uploadOpen
    },
  },
})
