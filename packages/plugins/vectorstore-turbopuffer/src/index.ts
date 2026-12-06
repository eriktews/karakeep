import type { Filter, Row, Turbopuffer } from "@turbopuffer/turbopuffer";

import type { PluginProvider } from "@karakeep/shared/plugins";
import type {
  BookmarkVectorDocument,
  BookmarkVectorSlot,
  DeleteVectorsOptions,
  VectorSearchOptions,
  VectorSearchResponse,
  VectorSimilarSearchOptions,
  VectorStoreClient,
} from "@karakeep/shared/vectorStore";
import { UncertainVectorWriteError } from "@karakeep/shared/vectorStore";
import serverConfig from "@karakeep/shared/config";
import logger from "@karakeep/shared/logger";

import {
  combineFilters,
  consistencyParams,
  createTurbopufferClient,
  deleteNamespace,
  deleteNamespaces,
  groupByUserId,
  isDefiniteWriteFailure,
  isNotFound,
  isTurbopufferConfigured,
  listNamespaces,
  toFilters,
  turbopufferEnv,
} from "../../lib/turbopuffer";
import type { QueryConsistency } from "../../lib/turbopuffer";
import {
  isVectorNamespace,
  vectorNamespace,
  vectorNamespacesPrefix,
} from "../../lib/turbopufferNamespaces";

const PLUGIN_NAME = "turbopuffer-vector";
const VECTOR_ATTRIBUTE = "vector";
const DISTANCE_METRIC = "cosine_distance";
const DEFAULT_LIMIT = 10;
// Same threshold the Meilisearch vector store applies in findSimilar.
const FIND_SIMILAR_SCORE_THRESHOLD = 0.75;
// turbopuffer refuses `top_k` above this value.
const MAX_TOP_K = 10_000;
const SLOTS: BookmarkVectorSlot[] = ["search", "similar"];
const DEFAULT_EMBEDDER: BookmarkVectorSlot = "search";

/**
 * Maps turbopuffer's `$dist` to karakeep's 0..1 vector ranking score.
 *
 * With `cosine_distance`, `$dist = 1 - cos(a, b)`, in [0, 2]. Meilisearch
 * (whose scores karakeep's thresholds were tuned on, e.g.
 * SEMANTIC_SCORE_THRESHOLD and the tagging threshold) reports
 * `(1 + cos(a, b)) / 2` for cosine similarity. Rewriting it in terms of the
 * distance gives `score = 1 - $dist / 2`, so both stores return the same
 * score for the same pair of vectors.
 */
export function distanceToScore(distance: number): number {
  return Math.min(1, Math.max(0, 1 - distance / 2));
}

export interface TurbopufferVectorConfig {
  namespacePrefix: string;
  dimensions: number;
  consistency: QueryConsistency;
}

export class TurbopufferVectorClient implements VectorStoreClient {
  constructor(
    private client: Turbopuffer,
    private config: TurbopufferVectorConfig,
  ) {}

  private namespaceFor(
    userId: string,
    slot: BookmarkVectorSlot = DEFAULT_EMBEDDER,
  ): string {
    return vectorNamespace(this.config.namespacePrefix, userId, slot);
  }

  async addVectors(documents: BookmarkVectorDocument[]): Promise<void> {
    try {
      const writes: Promise<void>[] = [];
      for (const slot of SLOTS) {
        // `undefined` leaves the stored vector alone; only documents that carry
        // this slot (a vector or `null`) need a write.
        const forSlot = documents.filter(
          (doc) => doc.vectors[slot] !== undefined,
        );
        for (const [userId, docs] of groupByUserId(forSlot)) {
          writes.push(
            this.writeVectors(this.namespaceFor(userId, slot), docs, slot),
          );
        }
      }
      await Promise.all(writes);
    } catch (error) {
      if (isDefiniteWriteFailure(error)) {
        throw error;
      }
      // The SDK retried and gave up: the writes may still have landed.
      throw new UncertainVectorWriteError(
        `Failed to write ${documents.length} vector(s): ${
          error instanceof Error ? error.message : String(error)
        }`,
        { cause: error },
      );
    }
  }

  private async writeVectors(
    namespace: string,
    documents: BookmarkVectorDocument[],
    slot: BookmarkVectorSlot,
  ): Promise<void> {
    const upserts = documents.filter((doc) => doc.vectors[slot] !== null);
    const deletes = documents
      .filter((doc) => doc.vectors[slot] === null)
      .map((doc) => doc.id);

    const writes: Promise<unknown>[] = [];
    if (upserts.length > 0) {
      writes.push(
        this.client.namespace(namespace).write({
          upsert_rows: upserts.map((doc) => ({
            id: doc.id,
            [VECTOR_ATTRIBUTE]: doc.vectors[slot]!,
          })),
          distance_metric: DISTANCE_METRIC,
          schema: {
            [VECTOR_ATTRIBUTE]: {
              type: `[${this.config.dimensions}]f32`,
              ann: true,
            },
          },
        }),
      );
    }
    if (deletes.length > 0) {
      writes.push(this.client.namespace(namespace).write({ deletes }));
    }
    await Promise.all(writes).catch((error: unknown) => {
      if (isNotFound(error)) {
        return;
      }
      throw error;
    });
  }

  async deleteVectors(
    ids: string[],
    options?: DeleteVectorsOptions,
  ): Promise<void> {
    if (ids.length === 0) {
      return;
    }
    const userId = options?.userId;
    if (!userId) {
      // Delete jobs enqueued before the payload carried the owner can't be
      // routed to a namespace.
      logger.warn(
        `[${PLUGIN_NAME}] Skipping the deletion of ${ids.length} vector(s) (${ids.join(", ")}) because the owner is unknown`,
      );
      return;
    }
    await Promise.all(
      SLOTS.map(async (slot) => {
        try {
          await this.client
            .namespace(this.namespaceFor(userId, slot))
            .write({ deletes: ids });
        } catch (error) {
          if (isNotFound(error)) {
            return;
          }
          throw error;
        }
      }),
    );
  }

  async deleteUserVectors(userId: string): Promise<void> {
    await Promise.all(
      SLOTS.map((slot) =>
        deleteNamespace(this.client, this.namespaceFor(userId, slot)),
      ),
    );
  }

  async search(options: VectorSearchOptions): Promise<VectorSearchResponse> {
    const start = Date.now();
    const clauses = toFilters(options.filter);
    if (clauses === null) {
      return { hits: [], processingTimeMs: Date.now() - start };
    }
    const rows = await this.annQuery(
      this.namespaceFor(options.userId, "search"),
      options.vector,
      clauses,
      options.limit ?? DEFAULT_LIMIT,
    );
    return {
      hits: this.toHits(rows, options.rankingScoreThreshold),
      processingTimeMs: Date.now() - start,
    };
  }

  async findSimilar(
    options: VectorSimilarSearchOptions,
  ): Promise<VectorSearchResponse> {
    const start = Date.now();
    const clauses = toFilters(options.filter);
    if (clauses === null) {
      return { hits: [], processingTimeMs: Date.now() - start };
    }
    const limit = options.limit ?? DEFAULT_LIMIT;
    const offset = options.offset ?? 0;
    const namespace = this.namespaceFor(
      options.userId,
      options.embedder ?? DEFAULT_EMBEDDER,
    );

    const vector = await this.getVector(namespace, options.id);
    if (!vector) {
      return {
        hits: [],
        hasMore: false,
        processingTimeMs: Date.now() - start,
      };
    }

    // The relevance threshold is applied after the store returns rows, so the
    // window is applied here as well: letting the store skip rows would skip
    // past hits the threshold is about to drop. One extra row tells callers
    // whether another page exists.
    const window = offset + limit;
    if (window >= MAX_TOP_K) {
      logger.warn(
        `[${PLUGIN_NAME}] findSimilar window of ${window} hits exceeds turbopuffer's ${MAX_TOP_K} limit (offset ${offset}, limit ${limit})`,
      );
    }
    const rows = await this.annQuery(
      namespace,
      vector,
      [["id", "NotEq", options.id], ...clauses],
      Math.min(window + 1, MAX_TOP_K),
    );
    const hits = this.toHits(
      rows,
      options.rankingScoreThreshold ?? FIND_SIMILAR_SCORE_THRESHOLD,
    );
    return {
      hits: hits.slice(offset, offset + limit),
      hasMore: hits.length > window,
      processingTimeMs: Date.now() - start,
    };
  }

  private async getVector(
    namespace: string,
    id: string,
  ): Promise<number[] | null> {
    try {
      const resp = await this.client.namespace(namespace).query({
        rank_by: ["id", "asc"],
        filters: ["id", "Eq", id],
        top_k: 1,
        include_attributes: [VECTOR_ATTRIBUTE],
        ...consistencyParams(this.config.consistency),
      });
      const vector = resp.rows?.[0]?.[VECTOR_ATTRIBUTE];
      return Array.isArray(vector) ? (vector as number[]) : null;
    } catch (error) {
      if (isNotFound(error)) {
        return null;
      }
      throw error;
    }
  }

  private async annQuery(
    namespace: string,
    vector: number[],
    clauses: Filter[],
    limit: number,
  ): Promise<Row[]> {
    try {
      const resp = await this.client.namespace(namespace).query({
        rank_by: [VECTOR_ATTRIBUTE, "ANN", vector],
        top_k: limit,
        filters: combineFilters(clauses),
        include_attributes: false,
        ...consistencyParams(this.config.consistency),
      });
      return resp.rows ?? [];
    } catch (error) {
      // The namespace is created by the first write.
      if (isNotFound(error)) {
        return [];
      }
      throw error;
    }
  }

  private toHits(rows: Row[], threshold: number | undefined) {
    return rows
      .map((row) => ({
        id: String(row.id),
        score: distanceToScore(Number(row.$dist ?? 2)),
      }))
      .filter((hit) => threshold === undefined || hit.score >= threshold);
  }

  async clearIndex(
    slots: BookmarkVectorSlot[] = ["search", "similar"],
  ): Promise<void> {
    const prefix = this.config.namespacePrefix;
    for (const slot of slots) {
      const namespaces = (
        await listNamespaces(this.client, vectorNamespacesPrefix(prefix, slot))
      ).filter((ns) => isVectorNamespace(prefix, ns, slot));
      logger.info(
        `[${PLUGIN_NAME}] Clearing the ${slot} index: deleting ${namespaces.length} namespace(s)`,
      );
      await deleteNamespaces(this.client, namespaces);
    }
  }

  async getHealth(): Promise<boolean> {
    // Any authenticated call works. Listing one namespace is cheap.
    await this.client
      .namespaces({
        prefix: vectorNamespacesPrefix(this.config.namespacePrefix),
        page_size: 1,
      })
      .then((page) => page.getPaginatedItems());
    return true;
  }
}

export class TurbopufferVectorProvider implements PluginProvider<VectorStoreClient> {
  private vectorClient: VectorStoreClient | undefined;

  static isConfigured(): boolean {
    return isTurbopufferConfigured();
  }

  async getClient(): Promise<VectorStoreClient | null> {
    if (!TurbopufferVectorProvider.isConfigured()) {
      return null;
    }
    this.vectorClient ??= new TurbopufferVectorClient(
      createTurbopufferClient(),
      {
        namespacePrefix: turbopufferEnv.TURBOPUFFER_NAMESPACE_PREFIX,
        dimensions: serverConfig.embedding.dimensions,
        consistency: turbopufferEnv.TURBOPUFFER_QUERY_CONSISTENCY,
      },
    );
    return this.vectorClient;
  }
}
