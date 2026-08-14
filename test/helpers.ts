import type { NearDupDocument } from '../src/index.js';

/**
 * A document made of the token window [start, start + length).
 *
 * Sliding a fixed width window over a stream of distinct words gives exact,
 * hand computable Jaccard similarities, which is what these tests need: the
 * chaining bug is a claim about specific numbers straddling a threshold,
 * and a fixture built from real prose could not make that claim precisely.
 *
 * With shingleSize k, a document has (length - k + 1) shingles, and two
 * windows offset by d tokens share (length - d - k + 1) of them, so
 *
 *   jaccard = shared / (2 * shingles - shared)
 *
 * At length 200, step 20, k 5: neighbours score 176/216 = 0.8148 and
 * documents two steps apart score 156/236 = 0.6610. A threshold of 0.8
 * therefore links every neighbouring pair and no other pair at all.
 */
export function windowDoc(id: string, start: number, length = 200): NearDupDocument {
  const words: string[] = [];
  for (let i = start; i < start + length; i++) words.push(`w${i}`);
  return { id, text: words.join(' ') };
}

/** A chain of `count` documents where only neighbouring pairs are near duplicates. */
export function chain(count: number, step = 20, length = 200): NearDupDocument[] {
  const documents: NearDupDocument[] = [];
  for (let i = 0; i < count; i++) {
    documents.push(windowDoc(`d${String(i).padStart(3, '0')}`, i * step, length));
  }
  return documents;
}

/** Expected exact Jaccard between two windows offset by `offset` tokens. */
export function expectedScore(offset: number, length = 200, shingleSize = 5): number {
  const shingles = length - shingleSize + 1;
  const shared = Math.max(0, length - offset - shingleSize + 1);
  return shared / (2 * shingles - shared);
}

/** A deterministic shuffle, so an order dependence test is reproducible. */
export function shuffle<T>(items: readonly T[], seed: number): T[] {
  const out = items.slice();
  let state = (seed | 0) || 1;
  for (let i = out.length - 1; i > 0; i--) {
    state = (Math.imul(state, 1103515245) + 12345) | 0;
    const j = Math.abs(state) % (i + 1);
    const a = out[i]!;
    const b = out[j]!;
    out[i] = b;
    out[j] = a;
  }
  return out;
}

/**
 * The second obvious near duplicate algorithm: scan in order, keep a
 * document unless it matches something already kept.
 *
 * Implemented here so the tests can show it producing different answers for
 * different orderings of the same corpus, which is the failure this module
 * is built to avoid rather than a behaviour it offers.
 */
export function greedyKeepFirst(
  documents: readonly NearDupDocument[],
  score: (a: NearDupDocument, b: NearDupDocument) => number,
  threshold: number,
): string[] {
  const kept: NearDupDocument[] = [];
  for (const candidate of documents) {
    let matched = false;
    for (const existing of kept) {
      if (score(existing, candidate) >= threshold) {
        matched = true;
        break;
      }
    }
    if (!matched) kept.push(candidate);
  }
  return kept.map((document) => document.id);
}
