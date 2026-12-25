import { defineStore } from 'pinia'
import { apiV1 } from '@/api/client'
import type {
  CorpusStatisticsDto,
  DictionaryCounts,
  LexicalPairDto,
  ParameterDto,
  RegionalWordDto,
  SemanticShiftDto,
} from '@/api/types'
import { apiErrorMessage } from '@/lib/errors'

interface ReferenceState {
  counts: DictionaryCounts | null
  countsLoaded: boolean
  countsLoading: boolean
  parameters: ParameterDto[]
  parametersLoaded: boolean
  parametersLoading: boolean
  corpusStats: CorpusStatisticsDto | null
  corpusStatsLoaded: boolean
  corpusStatsLoading: boolean
  wordsCache: Record<string, RegionalWordDto[]>
  wordsLoading: boolean
  pairsCache: Record<string, LexicalPairDto[]>
  pairsLoading: boolean
  shiftsCache: SemanticShiftDto[] | null
  shiftsLoading: boolean
}

/**
 * Кэш справочников и счётчиков между переключениями экранов.
 * `force = true` — принудительное обновление (кнопки «Обновить», мутации).
 */
export const useReferenceStore = defineStore('reference', {
  state: (): ReferenceState => ({
    counts: null,
    countsLoaded: false,
    countsLoading: false,
    parameters: [],
    parametersLoaded: false,
    parametersLoading: false,
    corpusStats: null,
    corpusStatsLoaded: false,
    corpusStatsLoading: false,
    wordsCache: {},
    wordsLoading: false,
    pairsCache: {},
    pairsLoading: false,
    shiftsCache: null,
    shiftsLoading: false,
  }),
  actions: {
    async loadCounts(force = false) {
      if (this.countsLoaded && !force) return this.counts
      this.countsLoading = true
      try {
        const { data } = await apiV1.get<DictionaryCounts>('/dictionaries/counts')
        this.counts = data
        this.countsLoaded = true
        return data
      } catch (error) {
        throw new Error(apiErrorMessage(error))
      } finally {
        this.countsLoading = false
      }
    },
    async loadParameters(force = false) {
      if (this.parametersLoaded && !force) return this.parameters
      this.parametersLoading = true
      try {
        const { data } = await apiV1.get<ParameterDto[]>('/parameters')
        this.parameters = data
        this.parametersLoaded = true
        return data
      } catch (error) {
        throw new Error(apiErrorMessage(error))
      } finally {
        this.parametersLoading = false
      }
    },
    async loadCorpusStats(force = false) {
      if (this.corpusStatsLoaded && !force) return this.corpusStats
      this.corpusStatsLoading = true
      try {
        const { data } = await apiV1.get<CorpusStatisticsDto>('/statistics')
        this.corpusStats = data
        this.corpusStatsLoaded = true
        return data
      } catch (error) {
        throw new Error(apiErrorMessage(error))
      } finally {
        this.corpusStatsLoading = false
      }
    },
    async loadWords(search = '', force = false) {
      const key = search.trim().toLowerCase()
      if (!force && key in this.wordsCache) return this.wordsCache[key]
      this.wordsLoading = true
      try {
        const { data } = await apiV1.get<RegionalWordDto[]>('/dictionaries/regional-words', {
          params: { search: search.trim() },
        })
        this.wordsCache[key] = data
        return data
      } catch (error) {
        throw new Error(apiErrorMessage(error))
      } finally {
        this.wordsLoading = false
      }
    },
    async loadPairs(search = '', force = false) {
      const key = search.trim().toLowerCase()
      if (!force && key in this.pairsCache) return this.pairsCache[key]
      this.pairsLoading = true
      try {
        const { data } = await apiV1.get<LexicalPairDto[]>('/dictionaries/lexical-pairs', {
          params: { search: search.trim() },
        })
        this.pairsCache[key] = data
        return data
      } catch (error) {
        throw new Error(apiErrorMessage(error))
      } finally {
        this.pairsLoading = false
      }
    },
    async loadShifts(force = false) {
      if (!force && this.shiftsCache !== null) return this.shiftsCache
      this.shiftsLoading = true
      try {
        const { data } = await apiV1.get<SemanticShiftDto[]>('/semantic-shifts')
        this.shiftsCache = data
        return data
      } catch (error) {
        throw new Error(apiErrorMessage(error))
      } finally {
        this.shiftsLoading = false
      }
    },
    invalidateDictionaries() {
      this.wordsCache = {}
      this.pairsCache = {}
      this.shiftsCache = null
      this.countsLoaded = false
    },
  },
})
