// DTO и типы /api/v1 (Этап 1). Полные типы — через `npm run gen:api`.

export interface DocumentDto {
  id: number
  filename: string
  title: string | null
  display_name: string
  country: string | null
  doc_type: string | null
  external_code: string | null
  year: number | null
  language: string | null
  created_at: string | null
  sentences_count: number
}

export interface DocumentMetadataPatch {
  country?: string | null
  external_code?: string | null
  doc_type?: string | null
}

export interface UploadResponse {
  task_id: string
  message: string
}

export interface StatusResponse {
  task_id: string
  status: string
}

export interface KwicItem {
  lemma: string
  document_id: number
  target_sentence: string
  full_context: string
  position: number
  word_form: string | null
}

export interface KwicResponse {
  document_id: number
  lemma: string
  total: number
  items: KwicItem[]
}

export interface CompareDocumentDto {
  id: number
  filename: string
  title: string | null
  display_name: string
  country: string | null
  external_code: string | null
}

export interface SharedVocabularyItem {
  lemma: string
  pos?: string
  freq_a: number
  freq_b: number
  word_forms_a?: string[]
  word_forms_b?: string[]
}

export interface RegionalDictionaryItem {
  lemma: string
  word_forms?: string[]
  region?: string
  meaning?: string
  contexts?: string[]
}

export interface OrthographicCandidate {
  kind?: string
  word_a: string
  word_b: string
  confidence?: string | number
}

export interface SemanticCandidates {
  orthographic?: OrthographicCandidate[]
  llm_pool?: Record<string, unknown>[]
  [key: string]: unknown
}

export interface UniqueSampleItem {
  lemma: string
  word_forms?: string[]
  freq?: number
  contexts?: string[]
}

export interface LlmCompareItem {
  kind?: string
  side?: string
  lemma?: string
  lemma_a?: string
  lemma_b?: string
  country?: string
  concept?: string
  meaning?: string
  confidence?: number | string
  comment?: string
  relation_type?: string
  context?: string
  context_a?: string
  context_b?: string
  region_confirmed?: boolean
  region_review?: string
  [key: string]: unknown
}

export interface CompareResultDto {
  doc_a: CompareDocumentDto
  doc_b: CompareDocumentDto
  unique_a_total: number
  unique_b_total: number
  shared_total: number
  shared_vocabulary?: SharedVocabularyItem[]
  unique_a_regional?: RegionalDictionaryItem[]
  unique_b_regional?: RegionalDictionaryItem[]
  semantic_candidates?: SemanticCandidates
  unique_a_sample?: UniqueSampleItem[]
  unique_b_sample?: UniqueSampleItem[]
}

export interface ComparePayload {
  doc_a_id: number
  doc_b_id: number
  use_llm?: boolean
  limit?: number
}

export interface FrequencyDivergenceItem {
  side: 'A' | 'B'
  lemma: string
  pos?: string
  freq_own: number
  freq_other: number
  ratio?: number | string
}

export interface FilteredPairItem {
  type?: string
  lemma_a?: string
  lemma_b?: string
  lemma?: string
  relation_type?: string
  country?: string
  meaning?: string
  comment?: string
}

export interface CompareResponse {
  run_id: string
  params_hash: string
  compare: CompareResultDto
  llm_items: LlmCompareItem[] | null
  frequency_divergence?: FrequencyDivergenceItem[]
  filtered_pairs?: FilteredPairItem[]
}

// --- Асинхронные задачи сравнения (POST /compare/jobs + polling) ---

export interface CompareJobStartResponse {
  job_id: string
  status: string
  timeout_sec: number
}

export type CompareJobStatusValue =
  | 'queued'
  | 'running'
  | 'done'
  | 'error'
  | 'cancelled'

export type CompareJobStage =
  | 'init'
  | 'compare'
  | 'discovery'
  | 'grounding'
  | 'verification'
  | 'done'
  | 'error'
  | 'cancelled'

export interface CompareJobStatus {
  job_id: string
  status: CompareJobStatusValue
  stage: CompareJobStage
  stage_label: string
  done: number
  total: number
  percent: number
  retry_attempt: number
  retry_max: number
  retry_wait_sec: number
  retry_reason: string
  started_at: number
  updated_at: number
  elapsed_sec: number
  timeout_sec: number
  cancel_requested: boolean
  error: string | null
  result: CompareResponse | null
}

export interface SaveComparePayload {
  run_id: string
  items?: LlmCompareItem[] | null
  region_confirmed?: boolean
}

export interface SaveCompareResponse {
  comparison_results: number
  lexical_pairs: number
  semantic_shifts: number
  regional_dictionary: number
}

// --- Этап 2/3: матрица, экспорт, словари, настройки LLM ---

export interface ParameterDto {
  id: number
  code: string
  name: string
  query_type: string
  markers: unknown
  max_frequency: number | null
  enabled: number
  comment: string | null
}

export interface ParameterPayload {
  code: string
  name: string
  query_type: string
  markers?: string[] | Record<string, number> | null
  max_frequency?: number | null
  comment?: string | null
}

export interface RunResultDto {
  parameter: string
  documents: number
  hits: number
}

export interface CountryStat {
  country: string
  hits: number
}

export interface MarkerStat {
  marker: string
  hits: number
}

export interface ResolutionStats {
  rule: number
  vector: number
  llm: number
  llm_pending: number
  other: number
  total: number
  code_share: number | null
}

export interface HitContextDto {
  document: string
  document_id?: number | null
  code: string | null
  country: string | null
  sentence: string
  page?: number | null
  marker: string | null
  word_form: string | null
  /** Ключ группировки «По словам» (слово/лемма, вычисляется бэкендом). */
  word?: string | null
  /** Частота для FREQUENCY_RANGE (из маркера «лемма x N»). */
  frequency?: number | null
  resolution: string | null
}

export interface RunPayload {
  countries?: string[]
  document_ids?: number[]
  min_freq?: number | null
  max_freq?: number | null
  min_letters?: number | null
}

export interface LlmFilterState {
  supported: boolean
  mode: string | null
  total: number
  kept: number
  rejected: number
  remaining: number
  active: boolean
}

export interface LlmFilterResult extends LlmFilterState {
  parameter: string
  batches?: number
  failed_batches?: number
  skipped?: number
  words?: number
  restored?: number
}

export interface ParameterStatisticsDto {
  by_country: CountryStat[]
  by_marker: MarkerStat[]
  resolution: ResolutionStats
  hits: HitContextDto[]
  llm_filter?: LlmFilterState
}

export interface CorpusStatisticsRow {
  parameter: string
  country: string
  hits: number
}

export interface CorpusStatisticsDto {
  by_parameter_country: CorpusStatisticsRow[]
}

export interface PendingHitDto {
  hit_id: number
  sentence: string
  document_country: string | null
  word_form: string | null
  marker: string | null
}

export interface PendingResponse {
  total: number
  items: PendingHitDto[]
}

export interface DisambiguateStats {
  total: number
  resolved: number
  unknown: number
  failed: number
}

export interface SemanticShiftDto {
  id: number
  word: string
  country: string
  meaning: string
  collocations: string[]
  examples: string[]
  concept: string | null
  note: string | null
}

export interface SemanticShiftPayload {
  word: string
  country: string
  meaning: string
  collocations?: string[]
  examples?: string[]
  concept?: string | null
  note?: string | null
}

export interface DictionaryCounts {
  RegionalWord: number
  LexicalPair: number
  SemanticShift: number
}

export interface RegionalWordDto {
  id: number
  lemma: string
  region: string
  standard_de: string
}

export interface LexicalPairDto {
  id: number
  concept: string
  de_word: string
  at_word: string
  ch_word: string
  note: string
}

export interface LLMSettingsView {
  provider: string
  base_url: string
  model: string
  providers: string[]
  has_key: boolean
  key_mask: string
}

export interface LLMSettingsPayload {
  provider?: string | null
  api_key?: string | null
  model?: string | null
  base_url?: string | null
}
