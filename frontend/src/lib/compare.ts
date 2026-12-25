import type { CompareResponse, CompareResultDto, LlmCompareItem } from '@/api/types'

// Паритет с src/analysis/compare_llm.py и src/ui/app.py (вкладки сравнения).

export const REGION_REVIEW_FLAG = 'требует проверки региона'
const REGIONAL_SIDES = new Set(['AT', 'CH'])

function text(value: unknown): string {
  return typeof value === 'string' ? value : ''
}

function cleanTerm(value: unknown): string {
  return text(value).replace(/\u200b/g, '').trim()
}

function upper(value: unknown): string {
  return text(value).trim().toUpperCase()
}

export function regionReviewReason(
  item: LlmCompareItem | null | undefined,
  countryA?: string | null,
  countryB?: string | null,
): string | null {
  if (!item || text(item.kind).trim() !== 'regional_word') return null
  const country = upper(item.country)
  const side = upper(item.side)
  if (side === 'A' || side === 'B') {
    const lemma = cleanTerm(item.lemma || item.lemma_a || item.lemma_b)
    const reasons: string[] = []
    if (!lemma) reasons.push('lemma пуст')
    if (REGIONAL_SIDES.has(country)) {
      const docCountry = upper(side === 'A' ? countryA : countryB)
      if (lemma && docCountry && country !== docCountry) {
        reasons.push(`регион ${country} ≠ страна документа ${side} (${docCountry})`)
      }
    }
    return reasons.length ? `${REGION_REVIEW_FLAG}: ${reasons.join('; ')}` : null
  }
  const lemmaA = cleanTerm(item.lemma_a)
  const lemmaB = cleanTerm(item.lemma_b)
  const reasons: string[] = []
  if (!lemmaA) reasons.push('lemma_a пуст')
  if (REGIONAL_SIDES.has(country)) {
    const docCountryA = upper(countryA)
    const docCountryB = upper(countryB)
    if (lemmaA && docCountryA && country !== docCountryA) {
      reasons.push(`регион ${country} ≠ страна документа A (${docCountryA})`)
    }
    if (lemmaB && docCountryB && country !== docCountryB) {
      reasons.push(`регион ${country} ≠ страна документа B (${docCountryB})`)
    }
  }
  return reasons.length ? `${REGION_REVIEW_FLAG}: ${reasons.join('; ')}` : null
}

export function splitLlmForUi(items: LlmCompareItem[] | null | undefined): {
  pairs: LlmCompareItem[]
  regional: LlmCompareItem[]
} {
  const pairs: LlmCompareItem[] = []
  const regional: LlmCompareItem[] = []
  for (const item of items ?? []) {
    if (!item) continue
    const kind = text(item.kind).trim()
    const la = text(item.lemma_a).trim()
    const lb = text(item.lemma_b).trim()
    if (kind === 'regional_word') regional.push(item)
    else if (kind === 'lexical_pair' && la && lb) pairs.push(item)
    else if (kind !== 'other' && kind !== '' && la && lb) pairs.push(item)
  }
  return { pairs, regional }
}

export interface PairRow {
  lemma_a: string
  lemma_b: string
  relation_type: string
  concept: string
  meaning: string
  confidence: string | number
  comment: string
  context_a: string
  context_b: string
}

export function pairRowsFromLlm(pairs: LlmCompareItem[]): PairRow[] {
  const rows: PairRow[] = []
  for (const item of pairs) {
    const la = text(item.lemma_a).trim()
    const lb = text(item.lemma_b).trim()
    if (!la || !lb) continue
    rows.push({
      lemma_a: la,
      lemma_b: lb,
      relation_type: text(item.relation_type),
      concept: text(item.concept),
      meaning: text(item.meaning),
      confidence: item.confidence ?? '',
      comment: text(item.comment),
      context_a: text(item.context_a),
      context_b: text(item.context_b),
    })
  }
  return rows
}

export function pairRowsFromDictionary(res: CompareResultDto): PairRow[] {
  const rows: PairRow[] = []
  for (const raw of res.semantic_candidates?.llm_pool ?? []) {
    const item = raw as Record<string, unknown>
    const kind = text(item.kind).trim()
    const wordA = kind === 'rare_probe' ? text(item.word) : text(item.word_a)
    const wordB = kind === 'rare_probe' ? text(item.nearest_in_a) : text(item.word_b)
    if (!wordA || !wordB) continue
    rows.push({
      lemma_a: wordA,
      lemma_b: wordB,
      relation_type: 'dictionary_equivalent',
      concept: text(item.concept),
      meaning: text(item.meaning),
      confidence: (item.confidence as string | number | undefined) ?? '',
      comment: text(item.comment) || 'словарь БД',
      context_a: text(item.context_a) || text(item.context),
      context_b: text(item.context_b),
    })
  }
  return rows
}

export interface OrthoRow {
  word_a: string
  word_b: string
  confidence: string | number
}

export function orthoRows(res: CompareResultDto): OrthoRow[] {
  const rows: OrthoRow[] = []
  for (const item of res.semantic_candidates?.orthographic ?? []) {
    const wordA = text(item.word_a)
    const wordB = text(item.word_b)
    if (!wordA || !wordB) continue
    rows.push({
      word_a: wordA,
      word_b: wordB,
      confidence: item.confidence ?? 'ORTHOGRAPHIC',
    })
  }
  return rows
}

export interface RegionalRow {
  side: 'A' | 'B'
  country: string
  lemma: string
  meaning: string
  confidence: string | number
  comment: string
  region_review: string | null
}

export function regionalRows(
  res: CompareResultDto,
  llmRegional: LlmCompareItem[],
): RegionalRow[] {
  const rows: RegionalRow[] = []
  const seen = new Set<string>()
  const add = (
    side: 'A' | 'B',
    country: string,
    lemma: string,
    meaning: string,
    confidence: string | number,
    comment: string,
    regionReview: string | null,
  ) => {
    const cleanLemma = lemma.trim()
    if (!cleanLemma) return
    const key = `${side}:${cleanLemma.toLowerCase()}`
    if (seen.has(key)) return
    seen.add(key)
    rows.push({
      side,
      country: country.trim().toUpperCase(),
      lemma: cleanLemma,
      meaning,
      confidence,
      comment,
      region_review: regionReview,
    })
  }
  for (const item of llmRegional) {
    if (!item) continue
    let side = upper(item.side)
    if (side !== 'A' && side !== 'B') {
      side = text(item.lemma_a).trim() ? 'A' : 'B'
    }
    const lemma = text(item.lemma) || text(item.lemma_a) || text(item.lemma_b)
    add(
      side as 'A' | 'B',
      text(item.country),
      lemma,
      text(item.meaning),
      item.confidence ?? '',
      text(item.comment),
      regionReviewReason(item, res.doc_a?.country, res.doc_b?.country),
    )
  }
  const layers: Array<['A' | 'B', 'unique_a_regional' | 'unique_b_regional']> = [
    ['A', 'unique_a_regional'],
    ['B', 'unique_b_regional'],
  ]
  for (const [side, key] of layers) {
    for (const item of res[key] ?? []) {
      add(side, item.region ?? '', item.lemma ?? '', item.meaning ?? '', 'dictionary', 'словарь БД', null)
    }
  }
  return rows
}

export interface DivergenceRow {
  side: 'A' | 'B'
  lemma: string
  pos: string
  freq_own: number
  freq_other: number
  ratio: string | number
}

// Паритет с листом Excel «Частотное расхождение».
export function divergenceRows(resp: CompareResponse | null | undefined): DivergenceRow[] {
  const rows: DivergenceRow[] = []
  for (const it of resp?.frequency_divergence ?? []) {
    const lemma = text(it && it.lemma).trim()
    if (!lemma) continue
    rows.push({
      side: it.side === 'B' ? 'B' : 'A',
      lemma,
      pos: text(it.pos),
      freq_own: Number(it.freq_own) || 0,
      freq_other: Number(it.freq_other) || 0,
      ratio: it.ratio ?? '',
    })
  }
  return rows
}

export interface FilteredRow {
  type: string
  lemma_a: string
  lemma_b: string
  lemma: string
  relation_type: string
  country: string
  meaning: string
  comment: string
}

// Паритет с листом Excel «Filtered_Pairs» (отклонённые домен/гео/верификатором).
export function filteredRows(resp: CompareResponse | null | undefined): FilteredRow[] {
  const rows: FilteredRow[] = []
  for (const it of resp?.filtered_pairs ?? []) {
    if (!it) continue
    rows.push({
      type: text(it.type) || 'pair',
      lemma_a: text(it.lemma_a).trim(),
      lemma_b: text(it.lemma_b).trim(),
      lemma: text(it.lemma).trim(),
      relation_type: text(it.relation_type),
      country: text(it.country),
      meaning: text(it.meaning),
      comment: text(it.comment),
    })
  }
  return rows
}
