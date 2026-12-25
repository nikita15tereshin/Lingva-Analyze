import DiffMatchPatch from 'diff-match-patch'

export interface HighlightSegment {
  text: string
  highlight: boolean
}

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}

/**
 * Режет текст на сегменты [{text, highlight}] по списку терминов
 * (case-insensitive, приоритет длинным совпадениям). Без HTML/v-html.
 */
export function highlightSegments(
  source: string,
  terms: Array<string | null | undefined>,
): HighlightSegment[] {
  const text = source ?? ''
  const needles = Array.from(
    new Set(
      (terms ?? [])
        .map((term) => (term ?? '').trim())
        .filter((term) => term.length > 0),
    ),
  ).sort((a, b) => b.length - a.length)
  if (!text || needles.length === 0) {
    return [{ text, highlight: false }]
  }
  const pattern = needles.map(escapeRegExp).join('|')
  const parts = text.split(new RegExp(`(${pattern})`, 'gi'))
  const segments: HighlightSegment[] = []
  parts.forEach((part, index) => {
    if (!part) return
    segments.push({ text: part, highlight: index % 2 === 1 })
  })
  return segments.length ? segments : [{ text, highlight: false }]
}

export interface DiffHighlightResult {
  a: HighlightSegment[]
  b: HighlightSegment[]
}

/** Символьное сравнение двух строк (diff-match-patch) для подсветки изменений. */
export function diffHighlight(a: string, b: string): DiffHighlightResult {
  const dmp = new DiffMatchPatch()
  const diffs = dmp.diff_main(a ?? '', b ?? '')
  dmp.diff_cleanupSemantic(diffs)
  const segA: HighlightSegment[] = []
  const segB: HighlightSegment[] = []
  for (const diff of diffs) {
    const op = diff[0]
    const chunk = diff[1]
    if (!chunk) continue
    if (op === DiffMatchPatch.DIFF_EQUAL) {
      segA.push({ text: chunk, highlight: false })
      segB.push({ text: chunk, highlight: false })
    } else if (op === DiffMatchPatch.DIFF_DELETE) {
      segA.push({ text: chunk, highlight: true })
    } else if (op === DiffMatchPatch.DIFF_INSERT) {
      segB.push({ text: chunk, highlight: true })
    }
  }
  return { a: segA, b: segB }
}
