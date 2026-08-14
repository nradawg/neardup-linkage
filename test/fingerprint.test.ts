import { describe, expect, it } from 'vitest';
import {
  NearDupError,
  bandingThreshold,
  chooseBanding,
  jaccard,
  shingleKeys,
  tokenize,
} from '../src/index.js';
import { expectedScore, windowDoc } from './helpers.js';

const keysOf = (text: string, size = 5): Float64Array => shingleKeys(tokenize(text), size);

describe('tokenize', () => {
  it('lowercases so casing does not create false distinctions', () => {
    expect(tokenize('The Cat')).toEqual(['the', 'cat']);
  });

  it('splits on punctuation and collapses runs of separators', () => {
    expect(tokenize('the,  cat -- sat.')).toEqual(['the', 'cat', 'sat']);
  });

  it('returns nothing for text with no letters or digits', () => {
    expect(tokenize('   ---   ')).toEqual([]);
    expect(tokenize('')).toEqual([]);
  });

  it('keeps digits and non latin letters as tokens', () => {
    expect(tokenize('release 2024 版本')).toEqual(['release', '2024', '版本']);
  });
});

describe('shingleKeys', () => {
  it('produces nothing when the document is shorter than one shingle', () => {
    expect(keysOf('one two three four').length).toBe(0);
  });

  it('produces exactly one shingle when the token count equals the shingle size', () => {
    expect(keysOf('one two three four five').length).toBe(1);
  });

  it('deduplicates repeated shingles', () => {
    const repeated = 'a b c d e a b c d e a b c d e';
    // Windows: abcde bcdea cdeab deabc eabcd abcde ... only 5 are distinct.
    expect(keysOf(repeated).length).toBe(5);
  });

  it('returns keys in ascending order so intersection is a single merge pass', () => {
    const keys = keysOf(windowDoc('x', 0).text);
    for (let i = 1; i < keys.length; i++) expect(keys[i]!).toBeGreaterThan(keys[i - 1]!);
  });

  it('distinguishes the same words in a different order', () => {
    const forward = keysOf('alpha beta gamma delta epsilon');
    const backward = keysOf('epsilon delta gamma beta alpha');
    expect(forward[0]).not.toBe(backward[0]);
  });

  it('is stable across calls', () => {
    expect([...keysOf('the quick brown fox jumps over')]).toEqual([...keysOf('the quick brown fox jumps over')]);
  });
});

describe('jaccard', () => {
  it('is 1 for identical shingle sets', () => {
    expect(jaccard(keysOf(windowDoc('a', 0).text), keysOf(windowDoc('b', 0).text))).toBe(1);
  });

  it('is 0 for documents with no shingle in common', () => {
    expect(jaccard(keysOf(windowDoc('a', 0).text), keysOf(windowDoc('b', 5000).text))).toBe(0);
  });

  it('matches the hand computed value for two sliding windows', () => {
    const score = jaccard(keysOf(windowDoc('a', 0).text), keysOf(windowDoc('b', 20).text));
    expect(score).toBe(expectedScore(20));
    expect(score).toBeCloseTo(0.8148, 4);
  });

  it('is bit identical whichever way round the pair is passed', () => {
    const a = keysOf(windowDoc('a', 0).text);
    const b = keysOf(windowDoc('b', 37).text);
    expect(jaccard(a, b)).toBe(jaccard(b, a));
  });

  it('refuses an empty shingle set instead of returning 0 or 1', () => {
    const empty = new Float64Array(0);
    const full = keysOf(windowDoc('a', 0).text);
    expect(() => jaccard(empty, full)).toThrow(NearDupError);
    try {
      jaccard(full, empty);
      expect.unreachable();
    } catch (error) {
      expect((error as NearDupError).code).toBe('undefinedSimilarity');
      expect((error as NearDupError).message).toContain('0 divided by 0');
      expect((error as NearDupError).message).toContain('shingleSize');
    }
  });
});

describe('banding', () => {
  it('factorises the signature exactly', () => {
    for (const size of [64, 128, 256, 512]) {
      const { bands, rowsPerBand } = chooseBanding(size, 0.8);
      expect(bands * rowsPerBand).toBe(size);
    }
  });

  it('never picks an inflection above the threshold when a lower one exists', () => {
    for (const threshold of [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]) {
      const { bands, rowsPerBand } = chooseBanding(256, threshold);
      expect(bandingThreshold(bands, rowsPerBand)).toBeLessThanOrEqual(threshold);
    }
  });

  it('picks the most selective banding that is still recall safe', () => {
    // For 256 samples at 0.8 the options below the threshold are 32 bands of
    // 8 rows at 0.648 and everything coarser, so 32 by 8 wins.
    expect(chooseBanding(256, 0.8)).toEqual({ bands: 32, rowsPerBand: 8 });
  });

  it('reports the closed form inflection', () => {
    expect(bandingThreshold(32, 8)).toBeCloseTo(Math.pow(1 / 32, 1 / 8), 12);
  });
});
