/**
 * Turning one component's exact score matrix into cohesive clusters.
 *
 * All of these functions work in local indexes, which the caller assigns by
 * sorted document id before calling in. That is not a cosmetic choice. Any
 * tie broken by "whichever came first" is a tie broken by input order, and
 * the second obvious near duplicate algorithm, scan the corpus and drop
 * anything that matches something already kept, fails exactly there: run it
 * over the same records shuffled and it keeps a different set of documents
 * and reports a different corpus size. Sorting by id first, then breaking
 * every remaining tie towards the smaller index, makes the output a
 * function of the documents and nothing else.
 */

/**
 * Complete linkage agglomeration with a hard stop at the threshold.
 *
 * The linkage between two clusters is the minimum score across the pairs
 * that span them, so a merge only happens when every document on one side
 * is above the threshold against every document on the other. The resulting
 * invariant is the one that matters when a caller deletes non
 * representatives: every pair inside a cluster scores at or above the
 * threshold, so nothing is ever deleted in favour of a document it does not
 * itself resemble. Single linkage merges on the maximum instead, which is
 * what lets A resembles B resembles C weld A and C together.
 *
 * Maximum cliques would be the ideal partition and are NP hard. Complete
 * linkage is the greedy approximation that preserves the invariant, and the
 * price is that the partition is not always the largest possible one.
 */
export function completeLinkage(size: number, scores: Float64Array, threshold: number): number[][] {
  const linkage = Float64Array.from(scores);
  const active: number[] = [];
  const members: number[][] = [];
  for (let i = 0; i < size; i++) {
    active.push(i);
    members.push([i]);
  }

  for (;;) {
    let bestScore = Number.NEGATIVE_INFINITY;
    let bestLeft = -1;
    let bestRight = -1;
    for (let a = 0; a < active.length; a++) {
      const i = active[a]!;
      for (let b = a + 1; b < active.length; b++) {
        const j = active[b]!;
        const value = linkage[i * size + j]!;
        // Strictly greater, scanning ascending: among merges of equal
        // quality the pair with the smallest indexes wins, and indexes came
        // from sorted ids, so the winner is decided by content rather than
        // by arrival order.
        if (value > bestScore) {
          bestScore = value;
          bestLeft = i;
          bestRight = j;
        }
      }
    }
    if (bestLeft < 0 || bestScore < threshold) break;

    for (const other of active) {
      if (other === bestLeft || other === bestRight) continue;
      const merged = Math.min(linkage[bestLeft * size + other]!, linkage[bestRight * size + other]!);
      linkage[bestLeft * size + other] = merged;
      linkage[other * size + bestLeft] = merged;
    }
    const left = members[bestLeft]!;
    const right = members[bestRight]!;
    members[bestLeft] = left.concat(right).sort((x, y) => x - y);
    members[bestRight] = [];
    active.splice(active.indexOf(bestRight), 1);
  }

  return active.map((index) => members[index]!);
}

/**
 * Documents that fit entirely inside a cluster other than their own.
 *
 * This is the residue of non transitivity that survives complete linkage. A
 * document above the threshold against every member of two different
 * cohesive clusters could have been placed in either one, and the greedy
 * merge order picked one. The pick is deterministic, so it does not vary
 * between runs, but it is still not implied by the data, and a caller about
 * to delete this document deserves to know that.
 *
 * Note the "entirely" part. Being above the threshold against one member of
 * another cluster is not ambiguity, it is just non transitivity: the
 * document could not join that cluster without breaking its cohesion.
 */
export function findAmbiguous(
  size: number,
  scores: Float64Array,
  groups: readonly (readonly number[])[],
  threshold: number,
): Map<number, number[]> {
  const groupOf = new Int32Array(size).fill(-1);
  for (let gi = 0; gi < groups.length; gi++) {
    for (const member of groups[gi]!) groupOf[member] = gi;
  }

  const found = new Map<number, number[]>();
  for (let doc = 0; doc < size; doc++) {
    const alternatives: number[] = [];
    for (let gi = 0; gi < groups.length; gi++) {
      if (gi === groupOf[doc]) continue;
      let fits = true;
      for (const member of groups[gi]!) {
        if (scores[doc * size + member]! < threshold) {
          fits = false;
          break;
        }
      }
      if (fits) alternatives.push(gi);
    }
    if (alternatives.length > 0) found.set(doc, alternatives);
  }
  return found;
}

export interface LocalTriad {
  hub: number;
  first: number;
  second: number;
  hubToFirst: number;
  hubToSecond: number;
  firstToSecond: number;
}

/**
 * Triples where the hub is above the threshold against both of the others
 * and those two are not above it against each other.
 *
 * These are the concrete counterexamples to transitivity in the corpus.
 * Without them a caller comparing two runs sees only that one reported
 * fewer duplicates than the other, with no way to tell whether the corpus
 * has chains in it or the threshold was simply higher. Enumeration is
 * capped because a large duplicate blob with one weak pair generates
 * quadratically many of them and the first handful say the same thing as
 * the last thousand.
 */
export function findTriads(
  size: number,
  scores: Float64Array,
  threshold: number,
  limit: number,
): { triads: LocalTriad[]; truncated: boolean } {
  const triads: LocalTriad[] = [];
  for (let hub = 0; hub < size; hub++) {
    const neighbours: number[] = [];
    for (let other = 0; other < size; other++) {
      if (other !== hub && scores[hub * size + other]! >= threshold) neighbours.push(other);
    }
    for (let a = 0; a < neighbours.length; a++) {
      for (let b = a + 1; b < neighbours.length; b++) {
        const first = neighbours[a]!;
        const second = neighbours[b]!;
        if (scores[first * size + second]! >= threshold) continue;
        if (triads.length >= limit) return { triads, truncated: true };
        triads.push({
          hub,
          first,
          second,
          hubToFirst: scores[hub * size + first]!,
          hubToSecond: scores[hub * size + second]!,
          firstToSecond: scores[first * size + second]!,
        });
      }
    }
  }
  return { triads, truncated: false };
}

/**
 * The medoid of a cluster: the member with the highest total similarity to
 * the rest of it.
 *
 * Keeping the first member instead would make the survivor a function of
 * input order, which is the failure mode this module is built to avoid, and
 * keeping the longest would quietly prefer whichever revision accumulated
 * the most boilerplate. Ties fall to the smallest index, which is the
 * smallest id.
 */
export function pickRepresentative(group: readonly number[], size: number, scores: Float64Array): number {
  let best = group[0]!;
  let bestTotal = Number.NEGATIVE_INFINITY;
  for (const member of group) {
    let total = 0;
    for (const other of group) {
      if (other !== member) total += scores[member * size + other]!;
    }
    if (total > bestTotal) {
      bestTotal = total;
      best = member;
    }
  }
  return best;
}

/** The lowest score inside a cluster. 1 for a singleton, which has no internal pair. */
export function minimumInternalScore(group: readonly number[], size: number, scores: Float64Array): number {
  let lowest = 1;
  for (let i = 0; i < group.length; i++) {
    for (let j = i + 1; j < group.length; j++) {
      const value = scores[group[i]! * size + group[j]!]!;
      if (value < lowest) lowest = value;
    }
  }
  return lowest;
}

/**
 * What a disjoint set forest over every above threshold pair would have
 * produced, computed from the same exact scores.
 *
 * This exists to be reported, not to be used. A duplicate rate is only
 * interpretable next to the number the naive algorithm would have printed,
 * and on a corpus with chains in it the two are thousands apart.
 */
export function singleLinkageGroups(size: number, scores: Float64Array, threshold: number): number[][] {
  const parent = new Int32Array(size);
  for (let i = 0; i < size; i++) parent[i] = i;
  const find = (node: number): number => {
    let current = node;
    while (parent[current]! !== current) {
      const grandparent = parent[parent[current]!]!;
      parent[current] = grandparent;
      current = grandparent;
    }
    return current;
  };

  for (let i = 0; i < size; i++) {
    for (let j = i + 1; j < size; j++) {
      if (scores[i * size + j]! >= threshold) {
        const rootI = find(i);
        const rootJ = find(j);
        if (rootI !== rootJ) parent[Math.max(rootI, rootJ)] = Math.min(rootI, rootJ);
      }
    }
  }

  const byRoot = new Map<number, number[]>();
  for (let i = 0; i < size; i++) {
    const root = find(i);
    const group = byRoot.get(root);
    if (group === undefined) byRoot.set(root, [i]);
    else group.push(i);
  }
  return [...byRoot.values()];
}
