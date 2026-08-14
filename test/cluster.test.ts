import { describe, expect, it } from 'vitest';
import {
  NearDupError,
  clusterNearDuplicates,
  keptIds,
  redundantIds,
  type NearDupOptions,
} from '../src/index.js';
import { chain, expectedScore, windowDoc } from './helpers.js';

function codeOf(run: () => unknown): string {
  try {
    run();
  } catch (error) {
    if (error instanceof NearDupError) return error.code;
    throw error;
  }
  throw new Error('expected clusterNearDuplicates to refuse this input, but it returned a report');
}

function messageOf(run: () => unknown): string {
  try {
    run();
  } catch (error) {
    return (error as Error).message;
  }
  throw new Error('expected clusterNearDuplicates to refuse this input, but it returned a report');
}

describe('trivial corpora', () => {
  it('accepts an empty corpus and reports nothing rather than dividing by zero', () => {
    const report = clusterNearDuplicates([]);
    expect(report.clusters).toEqual([]);
    expect(report.stats.documents).toBe(0);
    expect(report.stats.redundantRate).toBe(0);
    expect(report.stats.chainingInflation).toBe(0);
  });

  it('puts a lone document in a cluster of its own', () => {
    const report = clusterNearDuplicates([windowDoc('only', 0)]);
    expect(report.clusters).toEqual([{ representative: 'only', members: ['only'], minimumInternalScore: 1 }]);
    expect(report.stats.redundant).toBe(0);
  });

  it('clusters documents that share nothing into separate singletons', () => {
    const report = clusterNearDuplicates([windowDoc('a', 0), windowDoc('b', 9000)]);
    expect(report.stats.clusters).toBe(2);
    expect(report.stats.redundant).toBe(0);
    expect(redundantIds(report)).toEqual([]);
  });
});

describe('representatives', () => {
  it('picks the most central member rather than the first one seen', () => {
    // Windows at 0, 4, and 8: the middle document is closer to both of the
    // others than either end is to the far end, so it is the medoid.
    const documents = [windowDoc('a', 0, 400), windowDoc('b', 4, 400), windowDoc('c', 8, 400)];
    const report = clusterNearDuplicates(documents);
    expect(report.clusters.length).toBe(1);
    expect(report.clusters[0]!.representative).toBe('b');
  });

  it('breaks a perfect tie by smallest id, not by position', () => {
    const text = windowDoc('x', 0).text;
    const forward = clusterNearDuplicates([
      { id: 'zeta', text },
      { id: 'alpha', text },
      { id: 'mu', text },
    ]);
    const backward = clusterNearDuplicates([
      { id: 'mu', text },
      { id: 'alpha', text },
      { id: 'zeta', text },
    ]);
    expect(forward.clusters[0]!.representative).toBe('alpha');
    expect(backward.clusters[0]!.representative).toBe('alpha');
    expect(forward.clusters[0]!.members).toEqual(['alpha', 'mu', 'zeta']);
  });

  it('reports the weakest internal pair of every cluster', () => {
    const report = clusterNearDuplicates([windowDoc('a', 0), windowDoc('b', 20)]);
    expect(report.clusters[0]!.minimumInternalScore).toBe(expectedScore(20));
    expect(report.clusters[0]!.minimumInternalScore).toBeGreaterThanOrEqual(0.8);
  });

  it('gives a singleton a minimum internal score of 1', () => {
    const report = clusterNearDuplicates([windowDoc('lonely', 0)]);
    expect(report.clusters[0]!.minimumInternalScore).toBe(1);
  });
});

describe('ambiguous membership', () => {
  const documents = [windowDoc('a', 0), windowDoc('b', 20), windowDoc('c', 40)];

  it('assigns deterministically and names the cluster the document could also have joined', () => {
    const report = clusterNearDuplicates(documents);
    expect(report.ambiguous).toEqual([{ id: 'b', assignedTo: 'a', couldAlsoJoin: ['c'] }]);
    expect(report.stats.ambiguous).toBe(1);
  });

  it('isolate refuses to delete anything on an ambiguous document behalf', () => {
    const report = clusterNearDuplicates(documents, { ambiguityPolicy: 'isolate' });
    expect(report.stats.clusters).toBe(3);
    expect(report.stats.redundant).toBe(0);
    expect(report.ambiguous).toEqual([{ id: 'b', assignedTo: null, couldAlsoJoin: ['c'] }]);
    expect(keptIds(report)).toEqual(['a', 'b', 'c']);
  });

  it('error stops with the code, the threshold, and all three ways forward', () => {
    const options: NearDupOptions = { ambiguityPolicy: 'error' };
    expect(codeOf(() => clusterNearDuplicates(documents, options))).toBe('ambiguousMembership');
    const message = messageOf(() => clusterNearDuplicates(documents, options));
    expect(message).toContain('"b"');
    expect(message).toContain('threshold of 0.8');
    expect(message).toContain('"assign"');
    expect(message).toContain('"isolate"');
  });

  it('reports no ambiguity when the relation is a clean equivalence', () => {
    const blob = Array.from({ length: 6 }, (_, i) => windowDoc(`b${i}`, i * 2, 400));
    expect(clusterNearDuplicates(blob).ambiguous).toEqual([]);
  });

  it('the ambiguity policy does not change which pairs are reported as similar', () => {
    const assigned = clusterNearDuplicates(documents);
    const isolated = clusterNearDuplicates(documents, { ambiguityPolicy: 'isolate' });
    expect(isolated.stats.pairsAtOrAboveThreshold).toBe(assigned.stats.pairsAtOrAboveThreshold);
    expect(isolated.nonTransitive).toEqual(assigned.nonTransitive);
  });
});

describe('input the module refuses', () => {
  it('rejects anything that is not an array', () => {
    expect(codeOf(() => clusterNearDuplicates(null as never))).toBe('invalidInput');
    expect(codeOf(() => clusterNearDuplicates('abc' as never))).toBe('invalidInput');
  });

  it('rejects a null element and says which index', () => {
    const message = messageOf(() => clusterNearDuplicates([windowDoc('a', 0), null as never]));
    expect(message).toContain('index 1');
    expect(message).toContain('null');
  });

  it('rejects a missing or empty id', () => {
    expect(codeOf(() => clusterNearDuplicates([{ id: '', text: 'x' }]))).toBe('invalidInput');
    expect(codeOf(() => clusterNearDuplicates([{ text: 'x' } as never]))).toBe('invalidInput');
  });

  it('rejects non string text instead of coercing it', () => {
    const message = messageOf(() => clusterNearDuplicates([{ id: 'a', text: 42 as never }]));
    expect(message).toContain('"a"');
    expect(message).toContain('type number');
    expect(message).toContain('Serialise');
  });

  it('rejects a repeated id and names both positions', () => {
    const documents = [windowDoc('same', 0), windowDoc('other', 500), { id: 'same', text: 'x y z p q' }];
    expect(codeOf(() => clusterNearDuplicates(documents))).toBe('duplicateId');
    const message = messageOf(() => clusterNearDuplicates(documents));
    expect(message).toContain('index 0');
    expect(message).toContain('index 2');
    expect(message).toContain('"same"');
  });

  it('refuses documents too short to produce a single shingle', () => {
    const documents = [windowDoc('long', 0), { id: 'tiny', text: 'one two' }, { id: 'also-tiny', text: '' }];
    expect(codeOf(() => clusterNearDuplicates(documents))).toBe('undefinedSimilarity');
    const message = messageOf(() => clusterNearDuplicates(documents));
    expect(message).toContain('2 documents');
    expect(message).toContain('shingleSize of 5 words');
    expect(message).toContain('"tiny"');
    expect(message).toContain('"also-tiny"');
  });

  it('accepts the same short documents once the shingle size fits them', () => {
    const report = clusterNearDuplicates(
      [
        { id: 'tiny', text: 'one two' },
        { id: 'other', text: 'three four' },
      ],
      { shingleSize: 2 },
    );
    expect(report.stats.clusters).toBe(2);
  });
});

describe('options the module refuses', () => {
  it('rejects an unknown option instead of silently ignoring it', () => {
    const message = messageOf(() => clusterNearDuplicates([], { treshold: 0.9 } as never));
    expect(message).toContain('"treshold"');
    expect(message).toContain('misspelled');
    expect(message).toContain('threshold, shingleSize');
  });

  it('rejects a threshold outside the range a Jaccard similarity can take', () => {
    for (const threshold of [0, -1, 1.5, Number.NaN, Number.POSITIVE_INFINITY]) {
      expect(codeOf(() => clusterNearDuplicates([], { threshold }))).toBe('badOption');
    }
  });

  it('accepts a threshold of exactly 1, which clusters only exact shingle matches', () => {
    const text = windowDoc('x', 0).text;
    const report = clusterNearDuplicates(
      [
        { id: 'a', text },
        { id: 'b', text },
        { id: 'c', text: windowDoc('c', 1).text },
      ],
      { threshold: 1 },
    );
    expect(report.clusters.find((cluster) => cluster.members.length === 2)!.members).toEqual(['a', 'b']);
    expect(report.stats.redundant).toBe(1);
  });

  it('rejects a non integer or out of range shingleSize, signatureSize, or maxComponentSize', () => {
    expect(codeOf(() => clusterNearDuplicates([], { shingleSize: 0 }))).toBe('badOption');
    expect(codeOf(() => clusterNearDuplicates([], { shingleSize: 2.5 }))).toBe('badOption');
    expect(codeOf(() => clusterNearDuplicates([], { signatureSize: 3 }))).toBe('badOption');
    expect(codeOf(() => clusterNearDuplicates([], { maxComponentSize: 1 }))).toBe('badOption');
    expect(codeOf(() => clusterNearDuplicates([], { maxNonTransitiveTriads: -1 }))).toBe('badOption');
  });

  it('rejects a non integer seed because the candidate set would stop being reproducible', () => {
    expect(codeOf(() => clusterNearDuplicates([], { seed: 1.5 }))).toBe('badOption');
  });

  it('rejects an unknown policy value', () => {
    expect(codeOf(() => clusterNearDuplicates([], { ambiguityPolicy: 'maybe' as never }))).toBe('badOption');
    expect(codeOf(() => clusterNearDuplicates([], { oversizedComponentPolicy: 'ignore' as never }))).toBe('badOption');
  });

  it('rejects bands without rowsPerBand, and the other way round', () => {
    expect(messageOf(() => clusterNearDuplicates([], { bands: 16 }))).toContain('only bands was supplied');
    expect(messageOf(() => clusterNearDuplicates([], { rowsPerBand: 8 }))).toContain('only rowsPerBand was supplied');
  });

  it('rejects a banding that does not factorise the signature', () => {
    const message = messageOf(() =>
      clusterNearDuplicates([], { signatureSize: 128, bands: 10, rowsPerBand: 12 }),
    );
    expect(message).toContain('is 120');
    expect(message).toContain('signatureSize is 128');
  });

  it('rejects a banding that would silently under report duplicates', () => {
    // Four bands of thirty two rows only starts finding pairs around 0.9576,
    // so at a threshold of 0.8 most real duplicates would never be compared.
    const message = messageOf(() =>
      clusterNearDuplicates([], { signatureSize: 128, bands: 4, rowsPerBand: 32 }),
    );
    expect(message).toContain('0.9576');
    expect(message).toContain('artifact of the band arithmetic');
    expect(message).toContain('16 bands of 8 rows');
  });

  it('accepts a banding that is selective enough without being blind', () => {
    const report = clusterNearDuplicates([windowDoc('a', 0), windowDoc('b', 20)], {
      signatureSize: 128,
      bands: 16,
      rowsPerBand: 8,
    });
    expect(report.stats.bands).toBe(16);
    expect(report.stats.rowsPerBand).toBe(8);
    expect(report.stats.clusters).toBe(1);
  });
});

describe('reported configuration and stats', () => {
  const report = clusterNearDuplicates(chain(8));

  it('echoes the resolved configuration so a report can be reproduced', () => {
    expect(report.stats.threshold).toBe(0.8);
    expect(report.stats.shingleSize).toBe(5);
    expect(report.stats.signatureSize).toBe(256);
    expect(report.stats.bands * report.stats.rowsPerBand).toBe(256);
    expect(report.stats.bandingThreshold).toBeLessThanOrEqual(0.8);
  });

  it('counts components rather than pretending every document was compared to every other', () => {
    expect(report.stats.componentsAudited).toBe(1);
    expect(report.stats.largestComponent).toBe(8);
    expect(report.stats.pairsAudited).toBe(28);
  });

  it('keeps the cluster list sorted by representative', () => {
    const representatives = report.clusters.map((cluster) => cluster.representative);
    expect(representatives).toEqual([...representatives].sort());
  });

  it('keeps every member list sorted', () => {
    for (const cluster of report.clusters) {
      expect(cluster.members).toEqual([...cluster.members].sort());
    }
  });

  it('redundantIds are exactly the non representative members', () => {
    const expected = report.clusters
      .flatMap((cluster) => cluster.members.filter((member) => member !== cluster.representative))
      .sort();
    expect(redundantIds(report)).toEqual(expected);
    expect(redundantIds(report).length).toBe(report.stats.redundant);
  });
});

describe('the seed changes candidates, never a score', () => {
  const documents = Array.from({ length: 8 }, (_, i) => windowDoc(`s${i}`, i * 2, 400));

  it('a clean blob clusters identically under four different seeds', () => {
    const baseline = JSON.stringify(clusterNearDuplicates(documents).clusters);
    for (const seed of [1, 7, 99, 123456]) {
      expect(JSON.stringify(clusterNearDuplicates(documents, { seed }).clusters)).toBe(baseline);
    }
  });

  it('the reported similarity is exact, so it does not move with the seed', () => {
    const first = clusterNearDuplicates(documents, { seed: 1 });
    const second = clusterNearDuplicates(documents, { seed: 20250101 });
    expect(first.clusters[0]!.minimumInternalScore).toBe(second.clusters[0]!.minimumInternalScore);
  });
});
