/**
 * neardup-linkage: cluster near duplicate documents without pretending the
 * similarity relation is transitive.
 *
 * The obvious implementation runs banded minhash, collects every candidate
 * pair scoring above 0.8, and unions them in a disjoint set forest. Every
 * pairwise score it computes is correct. The clustering it produces can
 * still be catastrophically wrong, because similarity above a threshold is
 * not transitive and a disjoint set forest is transitive by construction:
 *
 *   A resembles B at 0.84.  B resembles C at 0.84.  A and C share 0.66.
 *
 * Single linkage puts all three in one cluster anyway, and the effect
 * compounds. A run of gradual rewrites, a template that drifts release by
 * release, a scraped page rewritten weekly, welds thousands of distinct
 * documents into one component. The caller keeps one representative and
 * deletes the rest, the deleted text is genuinely different from what
 * survived, and the reported duplicate rate looks entirely reasonable.
 *
 * The other obvious implementation, scan the corpus in order and drop any
 * document that matches something already kept, removes the chaining and
 * replaces it with order dependence. In the triple above, the order A B C
 * keeps A and C, the order B A C keeps only B. Two runs over the same
 * records in a different order keep different documents and disagree about
 * the size of the corpus, and neither run says so.
 *
 * This module attacks both. Clusters are built by complete linkage, so
 * every pair inside a cluster scores at or above the threshold and no
 * document is ever deleted in favour of one it does not itself resemble.
 * Every tie is broken by sorted id rather than by arrival order, so the
 * output is a function of the document set. Components too large to audit
 * exactly are refused rather than guessed at, because an enormous component
 * is the signature of chaining rather than of a real duplicate blob. The
 * report names the non transitive triads it found, states how many
 * documents single linkage would have deleted on the same scores, and lists
 * every document whose cluster membership the data did not determine.
 *
 * ```ts
 * const report = clusterNearDuplicates(documents, { threshold: 0.8 });
 * report.stats.redundant;               // documents this module would delete
 * report.stats.singleLinkageRedundant;  // documents the naive version would delete
 * report.nonTransitive[0];              // a concrete counterexample to transitivity
 * ```
 */

import { NearDupError, nameList, showScore } from './errors.js';
import {
  bandHashes,
  bandingThreshold,
  chooseBanding,
  jaccard,
  minhashSignature,
  saltTable,
  shingleKeys,
  tokenize,
} from './fingerprint.js';
import { componentsFromBands, scoreMatrix } from './components.js';
import {
  completeLinkage,
  findAmbiguous,
  findTriads,
  minimumInternalScore,
  pickRepresentative,
  singleLinkageGroups,
} from './cluster.js';

export { NearDupError } from './errors.js';
export type { NearDupErrorCode } from './errors.js';
export { jaccard, tokenize, shingleKeys, chooseBanding, bandingThreshold } from './fingerprint.js';

export interface NearDupDocument {
  /** Unique within the input. Reported back as the cluster representative and members. */
  id: string;
  text: string;
}

/** What to do when a document fits entirely inside more than one cohesive cluster. */
export type AmbiguityPolicy =
  /** Keep the deterministic complete linkage placement and report it. The default. */
  | 'assign'
  /** Pull the document out into a cluster of its own so nothing is deleted on its behalf. */
  | 'isolate'
  /** Throw, because the corpus is not close enough to an equivalence relation at this threshold. */
  | 'error';

/** What to do when a connected component is larger than the exact audit budget. */
export type OversizedComponentPolicy =
  /** Throw. A component that big is the chaining signature, and clustering it on estimates is the bug. */
  | 'error'
  /** Report the component untouched. None of its documents are clustered or marked redundant. */
  | 'quarantine';

export interface NearDupOptions {
  /** Minimum exact Jaccard for two documents to be near duplicates. Default 0.8. */
  threshold?: number;
  /** Words per shingle. Default 5. */
  shingleSize?: number;
  /** Minhash samples per document. Default 256. */
  signatureSize?: number;
  /** Band count for candidate generation. Derived from threshold when omitted. */
  bands?: number;
  /** Rows per band. Must be given together with bands, and bands times rows must equal signatureSize. */
  rowsPerBand?: number;
  /** Hash seed. Changes the candidate set, never a reported score. Default 0x5bd1e995. */
  seed?: number;
  /** Largest component this module will audit exactly. Default 400, which is 79800 comparisons. */
  maxComponentSize?: number;
  /** Default 'assign'. */
  ambiguityPolicy?: AmbiguityPolicy;
  /** Default 'error'. */
  oversizedComponentPolicy?: OversizedComponentPolicy;
  /** Cap on reported non transitive triads. Default 64. */
  maxNonTransitiveTriads?: number;
}

export interface NearDupCluster {
  /** The medoid: the member most similar to the rest of the cluster. */
  representative: string;
  /** Sorted by id, and always includes the representative. */
  members: string[];
  /** The lowest exact score inside the cluster. Never below the threshold. 1 for a singleton. */
  minimumInternalScore: number;
}

export interface AmbiguousMembership {
  id: string;
  /** Representative of the cluster this document was placed in, or null when the policy isolated it. */
  assignedTo: string | null;
  /** Representatives of the other cohesive clusters it fits entirely inside. */
  couldAlsoJoin: string[];
}

export interface NonTransitiveTriad {
  /** The middle document: similar to both of the others. */
  hub: string;
  first: string;
  second: string;
  hubToFirst: number;
  hubToSecond: number;
  /** Below the threshold. That is what makes the triad a counterexample. */
  firstToSecond: number;
}

export interface QuarantinedComponent {
  /** Sorted by id. None of these documents were clustered or marked redundant. */
  members: string[];
  size: number;
  /** Exact comparisons that auditing this component would have required. */
  comparisonsAvoided: number;
}

export interface NearDupStats {
  documents: number;
  clusters: number;
  /** Documents a caller would delete: every non representative member of a cluster larger than one. */
  redundant: number;
  redundantRate: number;
  ambiguous: number;
  quarantinedDocuments: number;
  /** Clusters a disjoint set forest over the same above threshold pairs would have produced. */
  singleLinkageClusters: number;
  /** Documents the naive version would have deleted. */
  singleLinkageRedundant: number;
  singleLinkageLargestCluster: number;
  /** How many extra documents single linkage would have deleted. Chaining damage, in documents. */
  chainingInflation: number;
  pairsAudited: number;
  pairsAtOrAboveThreshold: number;
  componentsAudited: number;
  largestComponent: number;
  threshold: number;
  shingleSize: number;
  signatureSize: number;
  bands: number;
  rowsPerBand: number;
  /** Similarity at which the chosen banding starts finding candidates. Always at or below threshold when possible. */
  bandingThreshold: number;
}

export interface NearDupReport {
  clusters: NearDupCluster[];
  ambiguous: AmbiguousMembership[];
  nonTransitive: NonTransitiveTriad[];
  /** True when the triad cap stopped enumeration with more counterexamples still in the corpus. */
  nonTransitiveTruncated: boolean;
  quarantined: QuarantinedComponent[];
  stats: NearDupStats;
}

interface ResolvedOptions {
  threshold: number;
  shingleSize: number;
  signatureSize: number;
  bands: number;
  rowsPerBand: number;
  seed: number;
  maxComponentSize: number;
  ambiguityPolicy: AmbiguityPolicy;
  oversizedComponentPolicy: OversizedComponentPolicy;
  maxNonTransitiveTriads: number;
}

const OPTION_NAMES = [
  'threshold',
  'shingleSize',
  'signatureSize',
  'bands',
  'rowsPerBand',
  'seed',
  'maxComponentSize',
  'ambiguityPolicy',
  'oversizedComponentPolicy',
  'maxNonTransitiveTriads',
] as const;

function requirePositiveInteger(value: unknown, name: string, minimum: number): number {
  if (typeof value !== 'number' || !Number.isInteger(value) || value < minimum) {
    throw new NearDupError(
      `The ${name} option must be an integer of at least ${minimum}, but it was ${JSON.stringify(value)}. ` +
        `A value outside that range would either produce no output at all or make the cost of clustering unbounded, ` +
        `so this module refuses it rather than clamping silently. Pass an integer of ${minimum} or more, or omit ${name} to use the default.`,
      'badOption',
    );
  }
  return value;
}

function resolveOptions(options: NearDupOptions): ResolvedOptions {
  for (const key of Object.keys(options)) {
    if (!(OPTION_NAMES as readonly string[]).includes(key)) {
      throw new NearDupError(
        `The option ${JSON.stringify(key)} is not recognised by clusterNearDuplicates. ` +
          `Unknown options are rejected rather than ignored, because a misspelled option leaves the default silently in place ` +
          `and the only symptom is a different set of documents being deleted. The accepted options are ${OPTION_NAMES.join(', ')}.`,
        'badOption',
      );
    }
  }

  const threshold = options.threshold ?? 0.8;
  if (typeof threshold !== 'number' || !Number.isFinite(threshold) || threshold <= 0 || threshold > 1) {
    throw new NearDupError(
      `The threshold option must be a finite number greater than 0 and no greater than 1, but it was ${JSON.stringify(options.threshold)}. ` +
        `The threshold is a Jaccard similarity, so a value above 1 can never be reached and a value of 0 or less makes every document ` +
        `a duplicate of every other. Pass a value such as 0.8.`,
      'badOption',
    );
  }

  const shingleSize = requirePositiveInteger(options.shingleSize ?? 5, 'shingleSize', 1);
  const signatureSize = requirePositiveInteger(options.signatureSize ?? 256, 'signatureSize', 4);
  const maxComponentSize = requirePositiveInteger(options.maxComponentSize ?? 400, 'maxComponentSize', 2);
  const maxNonTransitiveTriads = requirePositiveInteger(options.maxNonTransitiveTriads ?? 64, 'maxNonTransitiveTriads', 0);

  const seed = options.seed ?? 0x5bd1e995;
  if (typeof seed !== 'number' || !Number.isInteger(seed)) {
    throw new NearDupError(
      `The seed option must be an integer, but it was ${JSON.stringify(options.seed)}. ` +
        `The seed selects the minhash permutations, so a non integer would be coerced differently on different inputs ` +
        `and the candidate set would stop being reproducible. Pass an integer, or omit seed to use the default.`,
      'badOption',
    );
  }

  const ambiguityPolicy = options.ambiguityPolicy ?? 'assign';
  if (ambiguityPolicy !== 'assign' && ambiguityPolicy !== 'isolate' && ambiguityPolicy !== 'error') {
    throw new NearDupError(
      `The ambiguityPolicy option must be "assign", "isolate", or "error", but it was ${JSON.stringify(options.ambiguityPolicy)}. ` +
        `This option decides what happens to a document that fits inside more than one cohesive cluster, which is a decision about ` +
        `whether that document may be deleted, so there is no safe default to fall back to. Pass one of the three values.`,
      'badOption',
    );
  }

  const oversizedComponentPolicy = options.oversizedComponentPolicy ?? 'error';
  if (oversizedComponentPolicy !== 'error' && oversizedComponentPolicy !== 'quarantine') {
    throw new NearDupError(
      `The oversizedComponentPolicy option must be "error" or "quarantine", but it was ${JSON.stringify(options.oversizedComponentPolicy)}. ` +
        `This option decides what happens to a component too large to audit exactly, and clustering such a component on estimates ` +
        `is the failure this module exists to prevent, so it has no third behaviour. Pass one of the two values.`,
      'badOption',
    );
  }

  const bandsGiven = options.bands !== undefined;
  const rowsGiven = options.rowsPerBand !== undefined;
  if (bandsGiven !== rowsGiven) {
    throw new NearDupError(
      `The bands and rowsPerBand options must be given together, but only ${bandsGiven ? 'bands' : 'rowsPerBand'} was supplied. ` +
        `Banded minhash splits the signature into bands with no rows left over, so one of the two numbers alone does not describe a banding. ` +
        `Supply both, or omit both and let this module derive them from the threshold and the signature size.`,
      'badOption',
    );
  }

  let bands: number;
  let rowsPerBand: number;
  if (bandsGiven && rowsGiven) {
    bands = requirePositiveInteger(options.bands, 'bands', 1);
    rowsPerBand = requirePositiveInteger(options.rowsPerBand, 'rowsPerBand', 1);
    if (bands * rowsPerBand !== signatureSize) {
      throw new NearDupError(
        `The bands option (${bands}) multiplied by the rowsPerBand option (${rowsPerBand}) is ${bands * rowsPerBand}, ` +
          `but signatureSize is ${signatureSize}. A mismatch would leave part of the signature unused, which quietly weakens ` +
          `candidate generation without changing anything you can see in the report. Choose two numbers whose product is exactly ` +
          `${signatureSize}, or omit bands and rowsPerBand entirely.`,
        'badOption',
      );
    }
    const inflection = bandingThreshold(bands, rowsPerBand);
    if (inflection > threshold) {
      const suggested = chooseBanding(signatureSize, threshold);
      throw new NearDupError(
        `The banding you asked for (${bands} bands of ${rowsPerBand} rows) only starts finding candidate pairs around a Jaccard ` +
          `similarity of ${showScore(inflection)}, which is above the threshold of ${showScore(threshold)} you asked to cluster at. ` +
          `Pairs between those two numbers would almost never become candidates, so the report would show a low duplicate rate that is ` +
          `an artifact of the band arithmetic rather than a fact about the corpus. Use ${suggested.bands} bands of ${suggested.rowsPerBand} rows ` +
          `for this threshold, or omit bands and rowsPerBand and let this module choose.`,
        'badOption',
      );
    }
  } else {
    const chosen = chooseBanding(signatureSize, threshold);
    bands = chosen.bands;
    rowsPerBand = chosen.rowsPerBand;
  }

  return {
    threshold,
    shingleSize,
    signatureSize,
    bands,
    rowsPerBand,
    seed,
    maxComponentSize,
    ambiguityPolicy,
    oversizedComponentPolicy,
    maxNonTransitiveTriads,
  };
}

function validateDocuments(documents: readonly NearDupDocument[]): void {
  if (!Array.isArray(documents)) {
    throw new NearDupError(
      `clusterNearDuplicates expects an array of documents, but it received ${typeof documents}. ` +
        `Each element must be an object with a string id and a string text. Wrap a single document in an array if that is what you meant.`,
      'invalidInput',
    );
  }
  const seen = new Map<string, number>();
  for (let i = 0; i < documents.length; i++) {
    const document = documents[i];
    if (document === null || typeof document !== 'object') {
      throw new NearDupError(
        `The document at index ${i} is ${document === null ? 'null' : typeof document}, but every element must be an object with ` +
          `a string id and a string text. Parsed JSON is not type checked, so this module checks it here rather than failing later ` +
          `with an unrelated message. Filter or repair the malformed record before clustering.`,
        'invalidInput',
      );
    }
    if (typeof document.id !== 'string' || document.id.length === 0) {
      throw new NearDupError(
        `The document at index ${i} has an id of type ${typeof document.id}, but ids must be non empty strings. ` +
          `The id is how this module reports which document survived a cluster and which ones you may delete, so an absent id ` +
          `would make the report unusable. Give every document a stable non empty id.`,
        'invalidInput',
      );
    }
    if (typeof document.text !== 'string') {
      throw new NearDupError(
        `The document with id ${JSON.stringify(document.id)} has a text field of type ${typeof document.text}, but text must be a string. ` +
          `Coercing it would turn a number or an object into a handful of tokens that resemble every other coerced record, ` +
          `and those records would then be clustered together. Serialise the field yourself before clustering.`,
        'invalidInput',
      );
    }
    const previous = seen.get(document.id);
    if (previous !== undefined) {
      throw new NearDupError(
        `The documents at index ${previous} and index ${i} share the id ${JSON.stringify(document.id)}. ` +
          `Ids are how clusters, representatives, and redundant documents are reported back to you, so a repeated id would leave ` +
          `the report ambiguous about which of the two survived and which one you are allowed to delete. ` +
          `Give every document a unique id before clustering.`,
        'duplicateId',
      );
    }
    seen.set(document.id, i);
  }
}

/**
 * Clusters near duplicate documents and reports what it could not decide.
 *
 * Throws NearDupError rather than guessing whenever the input, the options,
 * or the corpus itself leaves the answer undetermined.
 */
export function clusterNearDuplicates(
  documents: readonly NearDupDocument[],
  options: NearDupOptions = {},
): NearDupReport {
  validateDocuments(documents);
  const opts = resolveOptions(options);

  const shingles: Float64Array[] = [];
  const tooShort: string[] = [];
  for (const document of documents) {
    const keys = shingleKeys(tokenize(document.text), opts.shingleSize);
    if (keys.length === 0) tooShort.push(document.id);
    shingles.push(keys);
  }
  if (tooShort.length > 0) {
    throw new NearDupError(
      `${tooShort.length} document${tooShort.length === 1 ? '' : 's'} produced no shingles at a shingleSize of ${opts.shingleSize} words, ` +
        `so their similarity to anything is 0 divided by 0 and this module will not invent a value for it. ` +
        `Calling them identical would collapse every short document into one cluster and delete all but one of them, ` +
        `while calling them distinct would hide the real duplicates among them. ` +
        `Lower shingleSize below the token count of your shortest document, or drop documents with fewer than ${opts.shingleSize} tokens ` +
        `before clustering. The affected ids are ${nameList(tooShort)}.`,
      'undefinedSimilarity',
    );
  }

  const salts = saltTable(opts.seed, opts.signatureSize);
  const perDocumentBands: Uint32Array[] = [];
  for (const keys of shingles) {
    perDocumentBands.push(bandHashes(minhashSignature(keys, salts), opts.bands, opts.rowsPerBand));
  }

  const idOf = (index: number): string => documents[index]!.id;

  // Members are sorted by id, and every tie downstream falls to the lower
  // local index. That is what makes the output independent of the order the
  // documents arrived in.
  const components = componentsFromBands(perDocumentBands, opts.bands).map((component) =>
    component.slice().sort((a, b) => (idOf(a) < idOf(b) ? -1 : idOf(a) > idOf(b) ? 1 : 0)),
  );
  components.sort((a, b) => (idOf(a[0]!) < idOf(b[0]!) ? -1 : 1));

  const clusters: NearDupCluster[] = [];
  const ambiguous: AmbiguousMembership[] = [];
  const nonTransitive: NonTransitiveTriad[] = [];
  const quarantined: QuarantinedComponent[] = [];
  let nonTransitiveTruncated = false;

  let redundant = 0;
  let singleLinkageClusters = 0;
  let singleLinkageRedundant = 0;
  let singleLinkageLargestCluster = 0;
  let pairsAudited = 0;
  let pairsAtOrAboveThreshold = 0;
  let componentsAudited = 0;
  let largestComponent = 0;
  let quarantinedDocuments = 0;

  for (const component of components) {
    largestComponent = Math.max(largestComponent, component.length);

    if (component.length === 1) {
      const id = idOf(component[0]!);
      clusters.push({ representative: id, members: [id], minimumInternalScore: 1 });
      componentsAudited++;
      singleLinkageClusters++;
      singleLinkageLargestCluster = Math.max(singleLinkageLargestCluster, 1);
      continue;
    }

    if (component.length > opts.maxComponentSize) {
      const comparisons = (component.length * (component.length - 1)) / 2;
      if (opts.oversizedComponentPolicy === 'error') {
        throw new NearDupError(
          `A single connected component of ${component.length} documents was found, which is larger than the maxComponentSize of ` +
            `${opts.maxComponentSize}, so this module refuses to cluster it. A component that large is usually a chain rather than a blob: ` +
            `similarity above a threshold is not transitive, so a run of gradual rewrites can link thousands of distinct documents end to end ` +
            `even though almost no two of them resemble each other, and a disjoint set forest would report the whole chain as one cluster ` +
            `and delete all but one of its members. Auditing it exactly would take ${comparisons} comparisons. ` +
            `Raise maxComponentSize if you are willing to pay for that, raise threshold until the chain breaks, ` +
            `or set oversizedComponentPolicy to "quarantine" to have the component reported and left untouched. ` +
            `It contains ${nameList(component.map(idOf))}.`,
          'componentTooLarge',
        );
      }
      quarantined.push({
        members: component.map(idOf),
        size: component.length,
        comparisonsAvoided: comparisons,
      });
      quarantinedDocuments += component.length;
      continue;
    }

    componentsAudited++;
    const size = component.length;
    const scores = scoreMatrix(component, shingles, jaccard);
    pairsAudited += (size * (size - 1)) / 2;
    for (let i = 0; i < size; i++) {
      for (let j = i + 1; j < size; j++) {
        if (scores[i * size + j]! >= opts.threshold) pairsAtOrAboveThreshold++;
      }
    }

    for (const group of singleLinkageGroups(size, scores, opts.threshold)) {
      singleLinkageClusters++;
      singleLinkageRedundant += group.length - 1;
      singleLinkageLargestCluster = Math.max(singleLinkageLargestCluster, group.length);
    }

    // The search runs even when the cap is already full, because a zero
    // budget still tells findTriads to report that another counterexample
    // exists. Reporting no triads while the corpus is full of them is how a
    // chained corpus passes for a clean one.
    if (!nonTransitiveTruncated) {
      const found = findTriads(size, scores, opts.threshold, opts.maxNonTransitiveTriads - nonTransitive.length);
      for (const triad of found.triads) {
        nonTransitive.push({
          hub: idOf(component[triad.hub]!),
          first: idOf(component[triad.first]!),
          second: idOf(component[triad.second]!),
          hubToFirst: triad.hubToFirst,
          hubToSecond: triad.hubToSecond,
          firstToSecond: triad.firstToSecond,
        });
      }
      if (found.truncated) nonTransitiveTruncated = true;
    }

    const groups = completeLinkage(size, scores, opts.threshold);
    const ambiguousLocal = findAmbiguous(size, scores, groups, opts.threshold);

    if (ambiguousLocal.size > 0 && opts.ambiguityPolicy === 'error') {
      const [doc, alternatives] = [...ambiguousLocal.entries()].sort((a, b) => a[0] - b[0])[0]!;
      throw new NearDupError(
        `The document ${JSON.stringify(idOf(component[doc]!))} fits entirely inside ${alternatives.length} cohesive cluster` +
          `${alternatives.length === 1 ? '' : 's'} other than the one it was placed in, so the data does not determine where it belongs, ` +
          `and ambiguityPolicy is set to "error". This happens when the similarity relation is not close to an equivalence relation at ` +
          `a threshold of ${showScore(opts.threshold)}: the document resembles several documents that do not resemble each other. ` +
          `Set ambiguityPolicy to "assign" to accept a deterministic placement that is reported in report.ambiguous, ` +
          `set it to "isolate" to keep the document as a cluster of its own so nothing is deleted on its behalf, ` +
          `or raise threshold until the overlap disappears.`,
        'ambiguousMembership',
      );
    }

    // Isolation only ever removes members, so the clusters it leaves behind
    // are still cohesive and no extra verification pass is needed for them.
    let finalGroups: number[][];
    if (opts.ambiguityPolicy === 'isolate' && ambiguousLocal.size > 0) {
      finalGroups = [];
      for (const group of groups) {
        const kept = group.filter((member) => !ambiguousLocal.has(member));
        if (kept.length > 0) finalGroups.push(kept);
      }
      for (const member of [...ambiguousLocal.keys()].sort((a, b) => a - b)) finalGroups.push([member]);
    } else {
      finalGroups = groups.map((group) => group.slice());
    }
    finalGroups.sort((a, b) => a[0]! - b[0]!);

    const finalGroupOf = new Int32Array(size).fill(-1);
    for (let gi = 0; gi < finalGroups.length; gi++) {
      for (const member of finalGroups[gi]!) finalGroupOf[member] = gi;
    }
    const representatives = finalGroups.map((group) => pickRepresentative(group, size, scores));

    for (const [gi, group] of finalGroups.entries()) {
      const lowest = minimumInternalScore(group, size, scores);
      if (group.length > 1 && lowest < opts.threshold) {
        // Complete linkage is supposed to make this impossible, and
        // isolation only shrinks clusters. Reaching here means this module
        // is about to tell a caller it is safe to delete a document that is
        // not a near duplicate of its survivor, which is the exact damage
        // the module exists to prevent, so it fails loudly instead.
        throw new NearDupError(
          `An internal invariant failed: the cluster represented by ${JSON.stringify(idOf(component[representatives[gi]!]!))} ` +
            `contains a pair scoring ${showScore(lowest)}, which is below the threshold of ${showScore(opts.threshold)}. ` +
            `Every pair inside a cluster is required to be at or above the threshold, because a caller deleting non representatives ` +
            `relies on that. This is a bug in neardup-linkage rather than a problem with your input. Please report it with the input that caused it.`,
          'internal',
        );
      }
      clusters.push({
        representative: idOf(component[representatives[gi]!]!),
        members: group.map((member) => idOf(component[member]!)),
        minimumInternalScore: lowest,
      });
      redundant += group.length - 1;
    }

    for (const [member, alternatives] of [...ambiguousLocal.entries()].sort((a, b) => a[0] - b[0])) {
      const home = finalGroupOf[member]!;
      const alternativeIds = new Set<string>();
      for (const gi of alternatives) {
        // Under isolation an alternative group may itself have been
        // dissolved, so the alternative is named by whichever final cluster
        // now holds its lowest id member.
        const anchor = groups[gi]![0]!;
        alternativeIds.add(idOf(component[representatives[finalGroupOf[anchor]!]!]!));
      }
      ambiguous.push({
        id: idOf(component[member]!),
        assignedTo: opts.ambiguityPolicy === 'isolate' ? null : idOf(component[representatives[home]!]!),
        couldAlsoJoin: [...alternativeIds].sort(),
      });
    }
  }

  clusters.sort((a, b) => (a.representative < b.representative ? -1 : a.representative > b.representative ? 1 : 0));
  ambiguous.sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  quarantined.sort((a, b) => (a.members[0]! < b.members[0]! ? -1 : 1));

  const clustered = documents.length - quarantinedDocuments;
  return {
    clusters,
    ambiguous,
    nonTransitive,
    nonTransitiveTruncated,
    quarantined,
    stats: {
      documents: documents.length,
      clusters: clusters.length,
      redundant,
      redundantRate: clustered === 0 ? 0 : redundant / clustered,
      ambiguous: ambiguous.length,
      quarantinedDocuments,
      singleLinkageClusters,
      singleLinkageRedundant,
      singleLinkageLargestCluster,
      chainingInflation: singleLinkageRedundant - redundant,
      pairsAudited,
      pairsAtOrAboveThreshold,
      componentsAudited,
      largestComponent,
      threshold: opts.threshold,
      shingleSize: opts.shingleSize,
      signatureSize: opts.signatureSize,
      bands: opts.bands,
      rowsPerBand: opts.rowsPerBand,
      bandingThreshold: bandingThreshold(opts.bands, opts.rowsPerBand),
    },
  };
}

/**
 * The ids a caller should keep: one representative per cluster, plus every
 * member of every quarantined component.
 *
 * Quarantined documents are all kept on purpose. The module declined to
 * cluster them, and declining to cluster can never justify a deletion.
 */
export function keptIds(report: NearDupReport): string[] {
  const kept = report.clusters.map((cluster) => cluster.representative);
  for (const component of report.quarantined) kept.push(...component.members);
  return kept.sort();
}

/** The ids a caller may delete. Every one of them is at or above the threshold against its representative. */
export function redundantIds(report: NearDupReport): string[] {
  const redundant: string[] = [];
  for (const cluster of report.clusters) {
    for (const member of cluster.members) {
      if (member !== cluster.representative) redundant.push(member);
    }
  }
  return redundant.sort();
}
