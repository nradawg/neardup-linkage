/**
 * The hardest correctness problem, tested directly.
 *
 * Every fixture here is a chain: neighbouring documents are near duplicates
 * and nothing else is. Single linkage welds the whole chain into one
 * cluster and deletes all but one of its members, and every pairwise score
 * it used to do that was correct. These tests build the naive answer from
 * the same exact scores, show the damage it causes, and then check that
 * this module does not cause it.
 */
import { describe, expect, it } from 'vitest';
import {
  NearDupError,
  clusterNearDuplicates,
  jaccard,
  keptIds,
  redundantIds,
  shingleKeys,
  tokenize,
  type NearDupDocument,
  type NearDupReport,
} from '../src/index.js';
import { chain, expectedScore, greedyKeepFirst, shuffle, windowDoc } from './helpers.js';

const score = (a: NearDupDocument, b: NearDupDocument): number =>
  jaccard(shingleKeys(tokenize(a.text), 5), shingleKeys(tokenize(b.text), 5));

/** The naive answer: a disjoint set forest over every pair that scored above the threshold. */
function singleLinkage(documents: readonly NearDupDocument[], threshold: number): string[][] {
  const parent = documents.map((_, i) => i);
  const find = (i: number): number => (parent[i] === i ? i : (parent[i] = find(parent[i]!)));
  for (let i = 0; i < documents.length; i++) {
    for (let j = i + 1; j < documents.length; j++) {
      if (score(documents[i]!, documents[j]!) >= threshold) parent[find(i)] = find(j);
    }
  }
  const groups = new Map<number, string[]>();
  for (let i = 0; i < documents.length; i++) {
    const root = find(i);
    const group = groups.get(root);
    if (group === undefined) groups.set(root, [documents[i]!.id]);
    else group.push(documents[i]!.id);
  }
  return [...groups.values()];
}

/** Recomputes every internal pair from scratch rather than trusting the report. */
function assertCohesive(report: NearDupReport, documents: readonly NearDupDocument[], threshold: number): void {
  const byId = new Map(documents.map((document) => [document.id, document]));
  for (const cluster of report.clusters) {
    expect(cluster.members).toContain(cluster.representative);
    for (const a of cluster.members) {
      for (const b of cluster.members) {
        if (a >= b) continue;
        expect(score(byId.get(a)!, byId.get(b)!)).toBeGreaterThanOrEqual(threshold);
      }
    }
  }
}

describe('the chain that single linkage welds together', () => {
  const documents = chain(20);
  const report = clusterNearDuplicates(documents);

  it('single linkage collapses all twenty documents into one cluster', () => {
    const naive = singleLinkage(documents, 0.8);
    expect(naive.length).toBe(1);
    expect(naive[0]!.length).toBe(20);
  });

  it('the welded cluster contains a pair that shares nothing at all', () => {
    // This is the damage in one line: single linkage would keep one of these
    // two documents and delete the other, and they have no shingle in common.
    expect(score(documents[0]!, documents[19]!)).toBe(0);
    expect(expectedScore(19 * 20)).toBe(0);
  });

  it('this module returns ten cohesive clusters instead of one', () => {
    expect(report.stats.clusters).toBe(10);
    expect(report.clusters.every((cluster) => cluster.members.length === 2)).toBe(true);
  });

  it('every pair inside every cluster is at or above the threshold', () => {
    assertCohesive(report, documents, 0.8);
  });

  it('no document is deleted in favour of one it does not resemble', () => {
    const byId = new Map(documents.map((document) => [document.id, document]));
    for (const cluster of report.clusters) {
      for (const member of cluster.members) {
        if (member === cluster.representative) continue;
        expect(score(byId.get(member)!, byId.get(cluster.representative)!)).toBeGreaterThanOrEqual(0.8);
      }
    }
  });

  it('reports what single linkage would have done rather than hiding it', () => {
    expect(report.stats.singleLinkageClusters).toBe(1);
    expect(report.stats.singleLinkageLargestCluster).toBe(20);
    expect(report.stats.singleLinkageRedundant).toBe(19);
  });

  it('counts the documents chaining would have destroyed', () => {
    expect(report.stats.redundant).toBe(10);
    expect(report.stats.chainingInflation).toBe(9);
  });

  it('the two duplicate rates disagree, which is the point', () => {
    expect(report.stats.redundantRate).toBe(0.5);
    expect(report.stats.singleLinkageRedundant / report.stats.documents).toBe(0.95);
  });

  it('never puts the two ends of the chain in one cluster', () => {
    for (const cluster of report.clusters) {
      expect(cluster.members.includes('d000') && cluster.members.includes('d019')).toBe(false);
    }
  });

  it('names concrete counterexamples to transitivity', () => {
    expect(report.nonTransitive.length).toBeGreaterThan(0);
    for (const triad of report.nonTransitive) {
      expect(triad.hubToFirst).toBeGreaterThanOrEqual(0.8);
      expect(triad.hubToSecond).toBeGreaterThanOrEqual(0.8);
      expect(triad.firstToSecond).toBeLessThan(0.8);
    }
  });

  it('the first counterexample is the neighbouring triple at the head of the chain', () => {
    const triad = report.nonTransitive[0]!;
    expect([triad.hub, triad.first, triad.second].sort()).toEqual(['d000', 'd001', 'd002']);
    expect(triad.firstToSecond).toBeCloseTo(0.661, 3);
  });

  it('kept and redundant ids partition the corpus with no overlap', () => {
    const kept = keptIds(report);
    const redundant = redundantIds(report);
    expect(kept.length + redundant.length).toBe(documents.length);
    expect(new Set([...kept, ...redundant]).size).toBe(documents.length);
  });

  it('audits every pair inside the component, not only the pairs banding proposed', () => {
    expect(report.stats.pairsAudited).toBe((20 * 19) / 2);
    expect(report.stats.pairsAtOrAboveThreshold).toBe(19);
  });
});

describe('longer chains do not weld either', () => {
  const documents = chain(60);
  const report = clusterNearDuplicates(documents);

  it('single linkage still produces one enormous cluster', () => {
    expect(singleLinkage(documents, 0.8)[0]!.length).toBe(60);
  });

  it('this module keeps every cluster small and cohesive', () => {
    expect(report.clusters.every((cluster) => cluster.members.length <= 2)).toBe(true);
    assertCohesive(report, documents, 0.8);
  });

  it('saves the documents single linkage would have deleted', () => {
    expect(report.stats.singleLinkageRedundant).toBe(59);
    expect(report.stats.redundant).toBe(30);
    expect(report.stats.chainingInflation).toBe(29);
  });

  it('caps the counterexample list and says so', () => {
    const capped = clusterNearDuplicates(documents, { maxNonTransitiveTriads: 5 });
    expect(capped.nonTransitive.length).toBe(5);
    expect(capped.nonTransitiveTruncated).toBe(true);
  });

  it('a cap of zero still reports that counterexamples exist', () => {
    const none = clusterNearDuplicates(documents, { maxNonTransitiveTriads: 0 });
    expect(none.nonTransitive).toEqual([]);
    expect(none.nonTransitiveTruncated).toBe(true);
  });
});

describe('a component too large to audit is refused, not guessed at', () => {
  const documents = chain(30);

  it('throws componentTooLarge rather than clustering on estimates', () => {
    try {
      clusterNearDuplicates(documents, { maxComponentSize: 10 });
      expect.unreachable();
    } catch (error) {
      expect((error as NearDupError).code).toBe('componentTooLarge');
    }
  });

  it('the message states the size, the cost, and three ways out', () => {
    try {
      clusterNearDuplicates(documents, { maxComponentSize: 10 });
      expect.unreachable();
    } catch (error) {
      const message = (error as NearDupError).message;
      expect(message).toContain('30 documents');
      expect(message).toContain('maxComponentSize of 10');
      expect(message).toContain('435 comparisons');
      expect(message).toContain('raise threshold');
      expect(message).toContain('"quarantine"');
    }
  });

  it('quarantine reports the component and deletes nothing from it', () => {
    const report = clusterNearDuplicates(documents, {
      maxComponentSize: 10,
      oversizedComponentPolicy: 'quarantine',
    });
    expect(report.quarantined.length).toBe(1);
    expect(report.quarantined[0]!.size).toBe(30);
    expect(report.quarantined[0]!.comparisonsAvoided).toBe(435);
    expect(report.clusters).toEqual([]);
    expect(report.stats.redundant).toBe(0);
    expect(report.stats.quarantinedDocuments).toBe(30);
    expect(keptIds(report).length).toBe(30);
    expect(redundantIds(report)).toEqual([]);
  });

  it('raising the threshold breaks the chain instead of the audit', () => {
    const report = clusterNearDuplicates(documents, { threshold: 0.9, maxComponentSize: 10 });
    expect(report.stats.redundant).toBe(0);
    expect(report.stats.clusters).toBe(30);
  });
});

describe('order dependence, the other obvious algorithm', () => {
  const a = windowDoc('a', 0);
  const b = windowDoc('b', 20);
  const c = windowDoc('c', 40);

  it('the fixture is a genuine non transitive triple', () => {
    expect(score(a, b)).toBeGreaterThanOrEqual(0.8);
    expect(score(b, c)).toBeGreaterThanOrEqual(0.8);
    expect(score(a, c)).toBeLessThan(0.8);
  });

  it('scan and drop keeps two documents in one order and one in another', () => {
    expect(greedyKeepFirst([a, b, c], score, 0.8)).toEqual(['a', 'c']);
    expect(greedyKeepFirst([b, a, c], score, 0.8)).toEqual(['b']);
  });

  it('this module keeps the same documents whatever the order', () => {
    const baseline = JSON.stringify(clusterNearDuplicates([a, b, c]));
    for (const order of [
      [a, c, b],
      [b, a, c],
      [b, c, a],
      [c, a, b],
      [c, b, a],
    ]) {
      expect(JSON.stringify(clusterNearDuplicates(order))).toBe(baseline);
    }
  });

  it('twelve shuffles of a twenty document chain give byte identical reports', () => {
    const documents = chain(20);
    const baseline = JSON.stringify(clusterNearDuplicates(documents));
    for (let seed = 1; seed <= 12; seed++) {
      expect(JSON.stringify(clusterNearDuplicates(shuffle(documents, seed)))).toBe(baseline);
    }
  });

  it('the representative of each cluster is stable under shuffling', () => {
    const documents = chain(12);
    const baseline = clusterNearDuplicates(documents).clusters.map((cluster) => cluster.representative);
    for (let seed = 20; seed <= 25; seed++) {
      const shuffled = clusterNearDuplicates(shuffle(documents, seed)).clusters.map((c) => c.representative);
      expect(shuffled).toEqual(baseline);
    }
  });
});

describe('a real duplicate blob is not split by the fix', () => {
  // Ten windows two tokens apart: every pair scores far above 0.8, so this
  // is a genuine equivalence class and splitting it would be the opposite
  // failure, an algorithm so cautious it stops deduplicating anything.
  const documents = Array.from({ length: 10 }, (_, i) => windowDoc(`b${i}`, i * 2, 400));
  const report = clusterNearDuplicates(documents);

  it('stays one cluster', () => {
    expect(report.stats.clusters).toBe(1);
    expect(report.clusters[0]!.members.length).toBe(10);
  });

  it('agrees with single linkage when the relation really is transitive', () => {
    expect(report.stats.redundant).toBe(9);
    expect(report.stats.singleLinkageRedundant).toBe(9);
    expect(report.stats.chainingInflation).toBe(0);
  });

  it('finds no counterexamples to transitivity', () => {
    expect(report.nonTransitive).toEqual([]);
    expect(report.nonTransitiveTruncated).toBe(false);
  });

  it('reports the weakest internal pair', () => {
    expect(report.clusters[0]!.minimumInternalScore).toBeCloseTo(expectedScore(18, 400), 6);
  });
});
