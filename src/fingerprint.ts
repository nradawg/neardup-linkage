/**
 * Shingling, minhash signatures, and banded bucketing.
 *
 * Two decisions here are load bearing for the rest of the module.
 *
 * FIRST: the minhash signature is used only to decide which documents are
 * worth comparing. It never decides whether two documents are duplicates.
 * The estimate a 256 sample signature gives has a standard error around
 * 0.03, which straddles a 0.8 threshold badly, and it also moves when the
 * seed moves. A duplicate rate that changes when you change a hash seed is
 * not a measurement. So candidate generation is approximate and every
 * reported score is an exact Jaccard over the stored shingle sets.
 *
 * SECOND: banding is chosen to favour recall over precision. The textbook
 * choice picks the band count whose detection curve inflects closest to the
 * threshold, which puts the inflection above the threshold about half the
 * time. When it lands above, pairs sitting just over your threshold almost
 * never become candidates, the report shows a low duplicate rate, and the
 * rate is an artifact of the band arithmetic rather than a fact about the
 * corpus. False candidates cost time and get rejected by the exact score.
 * Missed candidates cost correctness and are invisible. They are not
 * symmetric, so this picks the most selective banding whose inflection is
 * still at or below the threshold.
 */

import { NearDupError } from './errors.js';

const FNV_OFFSET = 0x811c9dc5;
const FNV_PRIME = 0x01000193;

/** 2^21. Shingle keys pack a 32 bit hash into the high bits and 21 more into the low bits. */
const KEY_LOW_BITS = 0x200000;

export function fnv1a32(text: string, seed: number = FNV_OFFSET): number {
  let h = seed | 0;
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, FNV_PRIME);
  }
  return h >>> 0;
}

/** A 32 bit finalizer with good avalanche, used to build minhash permutations. */
export function mix32(value: number): number {
  let x = value | 0;
  x ^= x >>> 16;
  x = Math.imul(x, 0x7feb352d);
  x ^= x >>> 15;
  x = Math.imul(x, 0x846ca68b);
  x ^= x >>> 16;
  return x >>> 0;
}

const TOKEN_BOUNDARY = /[^\p{L}\p{N}]+/u;

/**
 * Lowercases and splits on anything that is not a letter or a digit.
 *
 * Punctuation and whitespace are dropped rather than normalised because a
 * near duplicate detector that treats "the   cat" and "the cat" as
 * different documents reports a duplicate rate governed by reflow, not by
 * content.
 */
export function tokenize(text: string): string[] {
  const parts = text.toLowerCase().split(TOKEN_BOUNDARY);
  const out: string[] = [];
  for (const part of parts) if (part.length > 0) out.push(part);
  return out;
}

/**
 * The sorted, deduplicated shingle set of a document.
 *
 * A key is a 53 bit composite of two independent 32 bit hashes of the same
 * shingle text. One 32 bit hash would collide roughly once per 100k
 * distinct shingles, and a collision inside the exact scorer silently
 * inflates the similarity of two unrelated documents, which is precisely
 * the failure this module exists to avoid. 53 bits keeps the key inside a
 * float64 so the whole set fits in a Float64Array and stays sortable, and
 * pushes the expected collision count for a million shingles below 1e-4.
 */
export function shingleKeys(tokens: readonly string[], size: number): Float64Array {
  if (tokens.length < size) return new Float64Array(0);
  const seen = new Set<number>();
  for (let start = 0; start + size <= tokens.length; start++) {
    const shingle = tokens.slice(start, start + size).join(' ');
    const high = fnv1a32(shingle);
    const low = fnv1a32(shingle, 0x27d4eb2f) & (KEY_LOW_BITS - 1);
    seen.add(high * KEY_LOW_BITS + low);
  }
  const keys = Float64Array.from(seen);
  keys.sort();
  return keys;
}

/**
 * Exact Jaccard similarity of two sorted shingle key sets.
 *
 * This is the only function in the module allowed to decide that two
 * documents are near duplicates.
 */
export function jaccard(a: Float64Array, b: Float64Array): number {
  if (a.length === 0 || b.length === 0) {
    throw new NearDupError(
      'Jaccard similarity was requested for a document with an empty shingle set, which is 0 divided by 0 and has no answer. ' +
        'Returning 0 would hide real duplicates among short documents and returning 1 would merge every short document into a single cluster, ' +
        'so this module refuses both. Lower the shingleSize option or remove documents shorter than one shingle before clustering.',
      'undefinedSimilarity',
    );
  }
  let i = 0;
  let j = 0;
  let shared = 0;
  while (i < a.length && j < b.length) {
    const x = a[i]!;
    const y = b[j]!;
    if (x === y) {
      shared++;
      i++;
      j++;
    } else if (x < y) {
      i++;
    } else {
      j++;
    }
  }
  // Both sides are computed from integer counts, so this division is bit
  // identical whichever way round the pair is passed. Order independence of
  // the whole pipeline rests on that.
  return shared / (a.length + b.length - shared);
}

/** Deterministic permutation salts. The seed is content free, so the same seed gives the same buckets forever. */
export function saltTable(seed: number, size: number): Uint32Array {
  const salts = new Uint32Array(size);
  let state = seed | 0;
  for (let i = 0; i < size; i++) {
    state = (state + 0x9e3779b9) | 0;
    salts[i] = mix32(state);
  }
  return salts;
}

/**
 * One minhash value per salt.
 *
 * The permutations are cheap mixes of a single base hash rather than
 * independent hashes of the shingle text. That is the standard trade and it
 * only affects the candidate set: two shingles colliding in the base hash
 * collide in every permutation, which nudges the estimate. The exact scorer
 * uses the full 53 bit key and is unaffected.
 */
export function minhashSignature(keys: Float64Array, salts: Uint32Array): Uint32Array {
  const signature = new Uint32Array(salts.length).fill(0xffffffff);
  for (let k = 0; k < keys.length; k++) {
    const base = Math.floor(keys[k]! / KEY_LOW_BITS);
    for (let i = 0; i < salts.length; i++) {
      const hashed = mix32(base ^ salts[i]!);
      if (hashed < signature[i]!) signature[i] = hashed;
    }
  }
  return signature;
}

/** One bucket hash per band. Two documents sharing any band hash become candidates. */
export function bandHashes(signature: Uint32Array, bands: number, rowsPerBand: number): Uint32Array {
  const out = new Uint32Array(bands);
  for (let band = 0; band < bands; band++) {
    let h = (FNV_OFFSET ^ band) | 0;
    for (let row = 0; row < rowsPerBand; row++) {
      const value = signature[band * rowsPerBand + row]!;
      h = Math.imul(h ^ (value & 0xff), FNV_PRIME);
      h = Math.imul(h ^ ((value >>> 8) & 0xff), FNV_PRIME);
      h = Math.imul(h ^ ((value >>> 16) & 0xff), FNV_PRIME);
      h = Math.imul(h ^ ((value >>> 24) & 0xff), FNV_PRIME);
    }
    out[band] = h >>> 0;
  }
  return out;
}

/**
 * The similarity at which a banding starts finding pairs, the inflection of
 * the familiar S curve. Pairs well above it are almost always found, pairs
 * well below it almost never are.
 */
export function bandingThreshold(bands: number, rowsPerBand: number): number {
  return Math.pow(1 / bands, 1 / rowsPerBand);
}

/**
 * Picks the most selective banding whose inflection is still at or below
 * the threshold, so the candidate set errs towards too many pairs rather
 * than too few. If no factorisation of the signature reaches that low, the
 * least selective available banding is used, and the caller can see the
 * resulting inflection in the report stats.
 */
export function chooseBanding(signatureSize: number, threshold: number): { bands: number; rowsPerBand: number } {
  let safest: { bands: number; rowsPerBand: number } | null = null;
  let fallback = { bands: signatureSize, rowsPerBand: 1 };
  let fallbackThreshold = Number.POSITIVE_INFINITY;

  for (let bands = 1; bands <= signatureSize; bands++) {
    if (signatureSize % bands !== 0) continue;
    const rowsPerBand = signatureSize / bands;
    const inflection = bandingThreshold(bands, rowsPerBand);
    if (inflection <= threshold) {
      if (safest === null || inflection > bandingThreshold(safest.bands, safest.rowsPerBand)) {
        safest = { bands, rowsPerBand };
      }
    } else if (inflection < fallbackThreshold) {
      fallbackThreshold = inflection;
      fallback = { bands, rowsPerBand };
    }
  }
  return safest ?? fallback;
}
