import { createHash } from "node:crypto";

import { and, asc, eq, gt } from "drizzle-orm";

import type {
  EmbeddingSlot,
  ZEmbeddingsRequest,
} from "@karakeep/shared-server";
import type { DB } from "@karakeep/db";
import { db } from "@karakeep/db";
import { bookmarks, config } from "@karakeep/db/schema";
import {
  addLogFields,
  EmbeddingsQueue,
  OpenAIQueue,
  QueuePriority,
  triggerEmbeddingRefresh,
  zEmbeddingsRequestSchema,
} from "@karakeep/shared-server";
import serverConfig from "@karakeep/shared/config";
import { EmbeddingClientFactory } from "@karakeep/shared/inference";
import logger from "@karakeep/shared/logger";
import {
  DequeuedJob,
  DequeuedJobError,
  getQueueClient,
  QueueRetryAfterError,
} from "@karakeep/shared/queueing";
import {
  BookmarkVectorDocument,
  getVectorStoreClient,
  isUncertainVectorWriteError,
  VectorStoreClient,
} from "@karakeep/shared/vectorStore";
import { Bookmark } from "@karakeep/trpc/models/bookmarks";

import { workerStatsCounter } from "../metrics";
import { withWorkerEventLog, withWorkerTracing } from "../workerTracing";
import {
  claimEmbeddingGenerationAndRead,
  claimVectorWrite,
  markNeedsRefresh,
  markWriteUncertain,
  needsRefresh,
  releaseVectorWrite,
} from "./utils/embeddingGeneration";
import { clearPendingEmbeddingStatus } from "./utils/embeddingStatus";

const MAX_EMBEDDING_CONTENT_EXCERPT_LENGTH = 3000;
const MAX_EMBEDDING_METADATA_LENGTH = 800;
const SIMILAR_EMBEDDINGS_BACKFILL_CONFIG_KEY = "similar_embeddings_backfill_v1";
const SIMILAR_EMBEDDINGS_BACKFILL_PAGE_SIZE = 1000;

/**
 * The vector slots a bookmark gets by default. The lean similar-articles
 * vector only exists when the related-articles feature is enabled.
 */
function getDefaultEmbeddingSlots(): EmbeddingSlot[] {
  return serverConfig.embedding.enableSimilarArticles
    ? ["search", "similar"]
    : ["search"];
}

export class EmbeddingsWorker {
  static async build() {
    logger.info("Starting embeddings worker ...");
    const worker = (await getQueueClient()).createRunner<ZEmbeddingsRequest>(
      EmbeddingsQueue,
      {
        run: withWorkerTracing(
          "embeddingsWorker.run",
          withWorkerEventLog("embeddingsWorker.run", runEmbeddings),
        ),
        onComplete: async (job) => {
          workerStatsCounter.labels("embeddings", "completed").inc();
          const jobId = job.id;
          logger.info(`[embeddings][${jobId}] Completed successfully`);
          // `success` is never written here: only the index run that actually
          // persisted a vector writes it, so a skipped index (superseded
          // generation, stale text, deleted bookmark) cannot claim the
          // bookmark is indexed.
        },
        onError: async (job) => {
          workerStatsCounter.labels("embeddings", "failed").inc();
          const jobId = job.id;
          logger.error(
            `[embeddings][${jobId}] embeddings job failed: ${job.error}\n${job.error.stack}`,
          );
          if (job.numRetriesLeft == 0) {
            workerStatsCounter.labels("embeddings", "failed_permanent").inc();
            await attemptMarkEmbeddingStatus(job.data, "failure");
            // If embedding generation permanently failed, still tag the bookmark
            // (without similarity context) so it isn't left untagged.
            if (
              job.data?.type === "embed" &&
              job.data.runTaggingOnComplete !== false
            ) {
              await enqueueTaggingFallback(job);
            }
          }
        },
      },
      {
        concurrency: serverConfig.embedding.numWorkers,
        pollIntervalMs: 1000,
        timeoutSecs: serverConfig.embedding.jobTimeoutSec,
        validator: zEmbeddingsRequestSchema,
      },
    );

    // Upgrade path: populate the dedicated similar-articles index for
    // bookmarks that were embedded before it existed. Fire-and-forget so a
    // large collection doesn't delay worker startup.
    void backfillSimilarEmbeddings().catch((error) => {
      logger.error(`Failed to backfill similar-articles embeddings: ${error}`);
    });

    return worker;
  }
}

/**
 * One-time upgrade backfill for the dedicated similar-articles vector index.
 *
 * Bookmarks embedded by older versions only have their search-profile vector,
 * so similar articles would stay empty until an admin ran
 * `regenerate-embeddings`. Instead, enqueue a low-priority refresh that
 * recomputes only the `similar` slot for every already-embedded bookmark. The
 * job is idempotent (`embed-refresh:<id>:similar`), so an interrupted backfill
 * simply resumes on the next start.
 */
export async function backfillSimilarEmbeddings(): Promise<void> {
  if (!serverConfig.embedding.enableSimilarArticles) {
    logger.debug(
      "[embeddings] Similar articles are disabled, skipping the similar-embeddings backfill",
    );
    return;
  }
  if (!serverConfig.embedding.enableAutoIndexing) {
    logger.debug(
      "[embeddings] Auto-indexing is disabled, skipping the similar-embeddings backfill",
    );
    return;
  }
  if (!(await getVectorStoreClient())) {
    logger.debug(
      "[embeddings] Vector store is not configured, skipping the similar-embeddings backfill",
    );
    return;
  }

  const marker = await db
    .select({ key: config.key })
    .from(config)
    .where(eq(config.key, SIMILAR_EMBEDDINGS_BACKFILL_CONFIG_KEY))
    .limit(1);
  if (marker.length > 0) {
    return;
  }

  logger.info(
    "[embeddings] Backfilling similar-articles embeddings for existing bookmarks ...",
  );
  let cursor: string | undefined;
  let enqueued = 0;
  for (;;) {
    const page = await db
      .select({ id: bookmarks.id })
      .from(bookmarks)
      .where(
        and(
          eq(bookmarks.embeddingStatus, "success"),
          cursor ? gt(bookmarks.id, cursor) : undefined,
        ),
      )
      .orderBy(asc(bookmarks.id))
      .limit(SIMILAR_EMBEDDINGS_BACKFILL_PAGE_SIZE);
    if (page.length === 0) {
      break;
    }
    await Promise.all(
      page.map((bookmark) =>
        triggerEmbeddingRefresh(bookmark.id, {
          priority: QueuePriority.Low,
          groupId: "embeddings-backfill",
          slots: ["similar"],
        }),
      ),
    );
    enqueued += page.length;
    cursor = page[page.length - 1]!.id;
    if (page.length < SIMILAR_EMBEDDINGS_BACKFILL_PAGE_SIZE) {
      break;
    }
  }

  await db
    .insert(config)
    .values({ key: SIMILAR_EMBEDDINGS_BACKFILL_CONFIG_KEY, value: "true" })
    .onConflictDoNothing();
  logger.info(
    `[embeddings] Backfill enqueued ${enqueued} similar-articles embedding(s)`,
  );
}

/**
 * Pure decision for how a job outcome updates the bookmark's embedding
 * status, which tracks whether a usable search-profile vector is indexed:
 *
 * - "success" is only confirmed by an index job that actually persisted the
 *   vectors. It is never downgraded: when a later embed (e.g. an embedding
 *   refresh after an edit) fails permanently, the previously indexed — possibly
 *   stale — vector remains usable for similarity results.
 * - "failure" means vector generation or persistence permanently failed while
 *   no usable vector is known to exist, so it only applies to bookmarks that
 *   are still "pending".
 *
 * Jobs that don't touch the search slot (similar-only runs) never change the
 * status in either direction, and a failure is only written where the status
 * is still `pending`, so a failed refresh cannot downgrade a bookmark that
 * already has a usable vector.
 */
export function embeddingStatusUpdate(
  request: ZEmbeddingsRequest,
  status: "success" | "failure",
): { value: "success" | "failure"; onlyWhenPending: boolean } | null {
  // Delete jobs don't track a status.
  if (request.type === "delete" || request.type === "delete_user") {
    return null;
  }

  // "success" tracks whether the bookmark has a usable search-profile vector.
  // A similar-only run must never mutate that status: it can neither confirm
  // that a search vector exists nor report that search indexing failed.
  const slots = request.slots ?? ["search", "similar"];
  if (!slots.includes("search")) {
    return null;
  }

  // Only the index run that persisted the vector writes `success`.
  if (status === "success") {
    return null;
  }
  return { value: status, onlyWhenPending: true };
}

async function attemptMarkEmbeddingStatus(
  jobData: object | undefined,
  status: "success" | "failure",
) {
  if (!jobData) {
    return;
  }
  try {
    const request = zEmbeddingsRequestSchema.parse(jobData);
    // Only bookmark-scoped jobs carry an embedding status.
    if (request.type !== "embed" && request.type !== "index") {
      return;
    }
    const update = embeddingStatusUpdate(request, status);
    if (!update) {
      return;
    }
    await db
      .update(bookmarks)
      .set({ embeddingStatus: update.value })
      .where(
        update.onlyWhenPending
          ? and(
              eq(bookmarks.id, request.bookmarkId),
              eq(bookmarks.embeddingStatus, "pending"),
            )
          : eq(bookmarks.id, request.bookmarkId),
      );
  } catch (e) {
    logger.error(
      `Something went wrong when marking the embedding status: ${e}`,
    );
  }
}

/**
 * Confirms a bookmark's embedding once its vector was persisted. Called by the
 * `index` run only, right after `addVectors` succeeds.
 *
 * Only a run that took part in the generation ordering may clear
 * `embeddingNeedsRefresh`. A job enqueued by an older version carries no
 * generation, so it writes without knowing whether a newer vector is already
 * in the store; clearing the flag would leave the superseded run that needs the
 * repair with nothing to re-enqueue.
 */
async function markEmbeddingSuccess(
  bookmarkId: string,
  clearRefreshFlag: boolean,
) {
  try {
    await db
      .update(bookmarks)
      .set({
        embeddingStatus: "success",
        ...(clearRefreshFlag ? { embeddingNeedsRefresh: false } : {}),
      })
      .where(eq(bookmarks.id, bookmarkId));
  } catch (e) {
    logger.error(
      `Something went wrong when marking the embedding as successful: ${e}`,
    );
  }
}

async function enqueueTagging(
  bookmarkId: string,
  userId: string,
  priority: number | undefined,
  embedding?: number[],
) {
  await OpenAIQueue.enqueue(
    {
      bookmarkId,
      type: "tag",
      ...(embedding ? { embedding } : {}),
    },
    {
      priority,
      groupId: userId,
    },
  );
}

// Enqueue a vector-less tag job when the embed run produced no embedding (early
// returns / permanent generation failure). Looks up the user since the embed
// payload only carries the bookmark id.
async function enqueueTaggingFallback(
  job: DequeuedJob<ZEmbeddingsRequest> | DequeuedJobError<ZEmbeddingsRequest>,
) {
  if (job.data?.type !== "embed") {
    return;
  }
  const bookmarkId = job.data.bookmarkId;
  const bookmark = await db.query.bookmarks.findFirst({
    where: eq(bookmarks.id, bookmarkId),
    columns: {
      userId: true,
    },
  });
  if (!bookmark) {
    logger.warn(
      `[embeddings][${job.id}] Bookmark ${bookmarkId} not found, skipping tag enqueue`,
    );
    return;
  }
  await enqueueTagging(bookmarkId, bookmark.userId, job.priority);
}

function fetchBookmark(tx: Pick<DB, "query">, bookmarkId: string) {
  return tx.query.bookmarks
    .findFirst({
      where: eq(bookmarks.id, bookmarkId),
      with: {
        link: true,
        text: true,
        asset: true,
        tagsOnBookmarks: {
          with: {
            tag: true,
          },
        },
      },
    })
    .sync();
}

export type EmbeddableBookmark = NonNullable<
  Awaited<ReturnType<typeof fetchBookmark>>
>;

function normalizeEmbeddingText(text: string | null | undefined) {
  const normalized = text?.replace(/\s+/g, " ").trim();
  return normalized && normalized.length > 0 ? normalized : null;
}

function truncateText(text: string, maxLength: number) {
  if (text.length <= maxLength) {
    return text;
  }
  return `${text.slice(0, Math.max(0, maxLength - 1)).trimEnd()}…`;
}

function appendEmbeddingField(
  parts: string[],
  label: string,
  value: string | null | undefined,
) {
  const normalized = normalizeEmbeddingText(value);
  if (normalized) {
    parts.push(`${label}: ${normalized}`);
  }
}

function hostnameFromUrl(url: string | null | undefined) {
  if (!url) {
    return null;
  }
  try {
    return new URL(url).hostname;
  } catch {
    return null;
  }
}

function urlForEmbedding(url: string | null | undefined) {
  if (!url) {
    return null;
  }
  try {
    const parsed = new URL(url);
    parsed.search = "";
    parsed.hash = "";
    return parsed.toString();
  } catch {
    return normalizeEmbeddingText(url);
  }
}

function metadataForEmbedding(metadata: string | null | undefined) {
  const normalized = normalizeEmbeddingText(metadata);
  if (!normalized) {
    return null;
  }

  try {
    const parsed = JSON.parse(normalized) as unknown;
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
      const fields: string[] = [];
      for (const [key, value] of Object.entries(parsed)) {
        if (
          typeof value === "string" ||
          typeof value === "number" ||
          typeof value === "boolean"
        ) {
          fields.push(`${key}: ${value}`);
        }
      }
      if (fields.length > 0) {
        return truncateText(fields.join("; "), MAX_EMBEDDING_METADATA_LENGTH);
      }
    }
  } catch {
    // Fall back to the raw metadata string.
  }

  return truncateText(normalized, MAX_EMBEDDING_METADATA_LENGTH);
}

function appendProfileField(parts: string[], label: string, value: unknown) {
  if (value instanceof Date) {
    parts.push(`${label}: ${value.toISOString().slice(0, 10)}`);
    return;
  }
  if (typeof value !== "string") {
    return;
  }
  const normalized = normalizeEmbeddingText(value);
  if (normalized) {
    parts.push(`${label}: ${normalized}`);
  }
}

function contentBudget(maxTextLength: number) {
  return Math.max(
    500,
    Math.min(
      MAX_EMBEDDING_CONTENT_EXCERPT_LENGTH,
      Math.floor(maxTextLength * 0.4),
    ),
  );
}

function truncateToContextLength(fullText: string): string {
  const maxTextLength = serverConfig.embedding.contextLength;
  return fullText.length > maxTextLength
    ? fullText.substring(0, maxTextLength)
    : fullText;
}

export interface EmbeddingTexts {
  search: string | null;
  similar: string | null;
}

/**
 * Builds the lean text that gets embedded for similar-article lookups.
 *
 * - When a summary exists, similarity is based on `Title` + `Summary`. The
 *   summary is the distilled signal, so URL/metadata/tags are intentionally
 *   left out.
 * - Before a summary exists (or for bookmark types that aren't summarized),
 *   fall back to `Title` + the readable `Content excerpt`.
 */
function buildSimilarEmbeddingTextFromContent(
  bookmark: EmbeddableBookmark,
  rawContent: string | null,
): string | null {
  const parts: string[] = [];

  // Prefer the user-provided title, then fall back to the crawled page title
  // or the asset file name.
  const title = bookmark.title?.trim()
    ? bookmark.title
    : (bookmark.link?.title ?? bookmark.asset?.fileName ?? null);
  appendEmbeddingField(parts, "Title", title);

  const summary = normalizeEmbeddingText(bookmark.summary);
  if (summary) {
    parts.push(`Summary: ${summary}`);
  } else {
    const normalizedContent = normalizeEmbeddingText(rawContent);
    if (normalizedContent) {
      parts.push(
        `Content excerpt: ${truncateText(
          normalizedContent,
          contentBudget(serverConfig.embedding.contextLength),
        )}`,
      );
    }
  }

  if (parts.length === 0) {
    return null;
  }

  return truncateToContextLength(parts.join("\n\n"));
}

/**
 * Builds the lean similar-articles embedding text for a bookmark.
 */
export async function buildSimilarEmbeddingText(
  bookmark: EmbeddableBookmark,
): Promise<string | null> {
  return buildSimilarEmbeddingTextFromContent(
    bookmark,
    await getRawContent(bookmark),
  );
}

/**
 * Builds the rich search-profile text that gets embedded for semantic search
 * and tag suggestions. Deliberately much broader than the similar-articles
 * text: those features need to match on tags, domains, notes and metadata —
 * which would only add noise to similarity ranking.
 */
function buildSearchEmbeddingTextFromContent(
  bookmark: EmbeddableBookmark,
  rawContent: string | null,
): string | null {
  const parts: string[] = [];

  appendProfileField(parts, "Title", bookmark.title);
  parts.push(`Type: ${bookmark.type}`);

  const tags = bookmark.tagsOnBookmarks.map((t) => t.tag.name).sort();
  if (tags.length > 0) {
    parts.push(`Tags: ${tags.join(", ")}`);
  }

  appendProfileField(parts, "Summary", bookmark.summary);
  appendProfileField(parts, "Note", bookmark.note);

  if (bookmark.link) {
    appendProfileField(parts, "Domain", hostnameFromUrl(bookmark.link.url));
    appendProfileField(parts, "URL", urlForEmbedding(bookmark.link.url));
    if (
      bookmark.link.title &&
      normalizeEmbeddingText(bookmark.link.title) !==
        normalizeEmbeddingText(bookmark.title)
    ) {
      appendProfileField(parts, "Page title", bookmark.link.title);
    }
    appendProfileField(parts, "Description", bookmark.link.description);
    appendProfileField(parts, "Author", bookmark.link.author);
    appendProfileField(parts, "Publisher", bookmark.link.publisher);
    appendProfileField(parts, "Published", bookmark.link.datePublished);
  } else if (bookmark.text) {
    appendProfileField(
      parts,
      "Source URL",
      urlForEmbedding(bookmark.text.sourceUrl),
    );
    appendProfileField(
      parts,
      "Source domain",
      hostnameFromUrl(bookmark.text.sourceUrl),
    );
  } else if (bookmark.asset) {
    appendProfileField(
      parts,
      "Source URL",
      urlForEmbedding(bookmark.asset.sourceUrl),
    );
    appendProfileField(
      parts,
      "Source domain",
      hostnameFromUrl(bookmark.asset.sourceUrl),
    );
    appendProfileField(parts, "File name", bookmark.asset.fileName);
    appendProfileField(parts, "Asset type", bookmark.asset.assetType);
    appendProfileField(
      parts,
      "Metadata",
      metadataForEmbedding(bookmark.asset.metadata),
    );
  }

  const normalizedContent = normalizeEmbeddingText(rawContent);
  if (normalizedContent) {
    parts.push(
      `Content excerpt: ${truncateText(
        normalizedContent,
        contentBudget(serverConfig.embedding.contextLength),
      )}`,
    );
  }

  if (parts.length === 0) {
    return null;
  }

  return truncateToContextLength(parts.join("\n\n"));
}

/**
 * Builds the rich semantic-search / tag-suggestion embedding text for a
 * bookmark.
 */
export async function buildSearchEmbeddingText(
  bookmark: EmbeddableBookmark,
): Promise<string | null> {
  return buildSearchEmbeddingTextFromContent(
    bookmark,
    await getRawContent(bookmark),
  );
}

/**
 * Builds both embedding texts for a bookmark: the lean similar-articles text
 * and the rich semantic-search profile text. The (potentially expensive)
 * content read is shared between the two.
 */
export async function buildEmbeddingTexts(
  bookmark: EmbeddableBookmark,
): Promise<EmbeddingTexts> {
  const rawContent = await getRawContent(bookmark);
  return {
    similar: buildSimilarEmbeddingTextFromContent(bookmark, rawContent),
    search: buildSearchEmbeddingTextFromContent(bookmark, rawContent),
  };
}

async function getRawContent(
  bookmark: EmbeddableBookmark,
): Promise<string | null> {
  if (bookmark.link) {
    return await Bookmark.getBookmarkPlainTextContent(
      bookmark.link,
      bookmark.userId,
    );
  } else if (bookmark.text) {
    return bookmark.text.text;
  } else if (bookmark.asset) {
    return bookmark.asset.content;
  }
  return null;
}

function fingerprint(text: string): string {
  return createHash("sha256").update(text).digest("hex");
}

/**
 * Whether the bookmark's text no longer matches the one the embedding was
 * generated from. Jobs enqueued by an older version carry no hash and are
 * written as before.
 */
export function isStaleEmbeddingText(
  currentText: string | null,
  textHash: string | undefined,
) {
  return !!textHash && (!currentText || fingerprint(currentText) !== textHash);
}

type EmbedRequest = Extract<ZEmbeddingsRequest, { type: "embed" }>;

export async function runEmbeddings(job: DequeuedJob<ZEmbeddingsRequest>) {
  const jobId = job.id;
  const data = job.data;
  addLogFields<"embeddingsWorker.run">({
    "embedding.mode": data.type,
    ...(data.type === "delete_user"
      ? { "user.id": data.userId }
      : { "bookmark.id": data.bookmarkId }),
  });

  const vectorStoreClient = await getVectorStoreClient();
  if (!vectorStoreClient) {
    logger.debug(
      `[embeddings][${jobId}] Vector store is not configured, skipping embedding ${data.type}`,
    );
    // The vector cannot be stored, so the bookmark must not stay "pending":
    // only a queued/running job means pending, and this one is done.
    if (data.type === "embed" || data.type === "index") {
      await clearPendingEmbeddingStatus(data.bookmarkId);
    }
    // The vector cannot be stored, but the bookmark should still be tagged.
    if (data.type === "embed" && data.runTaggingOnComplete !== false) {
      await enqueueTaggingFallback(job);
    }
    return;
  }

  switch (data.type) {
    case "delete_user": {
      await vectorStoreClient.deleteUserVectors(data.userId);
      logger.info(
        `[embeddings][${jobId}] Deleted all embeddings of user ${data.userId}`,
      );
      return;
    }
    case "delete": {
      const bookmarkId = data.bookmarkId;
      await vectorStoreClient.deleteVectors([bookmarkId], {
        userId: data.userId,
      });
      logger.info(`[embeddings][${jobId}] Deleted embedding for ${bookmarkId}`);
      return;
    }
    case "index": {
      await runIndex(vectorStoreClient, job, data);
      return;
    }
    case "embed": {
      await runEmbed(job, data);
      return;
    }
  }
}

type IndexRequest = Extract<ZEmbeddingsRequest, { type: "index" }>;

/**
 * How many repair jobs a bookmark's embedding may chain through before the
 * repair is abandoned. Repairs survive short outages, but a lasting one must
 * not keep paying for new jobs (and, for re-embeds, new inference).
 */
const MAX_REPAIR_ATTEMPTS = 3;

/**
 * Requests another attempt at getting a bookmark's vector into the store,
 * bounded so a lasting store outage cannot loop forever. `enqueue` receives the
 * next attempt number so it can carry it in the job payload and the
 * idempotency key.
 *
 * When the cap is reached the durable `embeddingNeedsRefresh` flag is left in
 * place, so the next natural embed run still repairs the bookmark.
 */
async function requestRepair(
  bookmarkId: string,
  attempt: number,
  enqueue: (nextAttempt: number) => Promise<void>,
) {
  if (attempt >= MAX_REPAIR_ATTEMPTS) {
    workerStatsCounter.labels("embeddings", "repair_abandoned").inc();
    logger.warn(
      `[embeddings] Giving up on repairing the embedding of bookmark ${bookmarkId} after ${attempt} attempt(s)`,
    );
    return;
  }
  await enqueue(attempt + 1);
}

async function enqueueRepairJob(
  bookmarkId: string,
  request: ZEmbeddingsRequest,
  userId: string,
  priority: number | undefined,
  idempotencyKey: string,
  delayMs: number,
) {
  try {
    await EmbeddingsQueue.enqueue(request, {
      priority,
      groupId: userId,
      idempotencyKey,
      delayMs,
    });
  } catch (e) {
    workerStatsCounter.labels("embeddings", "repair_pending").inc();
    throw new QueueRetryAfterError(
      `Failed to enqueue the embedding repair for bookmark ${bookmarkId}: ${e}`,
      60_000,
    );
  }
}

/**
 * Retries the write with the vector this run already holds. Used once a run is
 * out of attempts: it repairs the store without paying for another inference.
 */
function enqueueWriteRepair(
  data: IndexRequest,
  attempt: number,
  priority: number | undefined,
) {
  return enqueueRepairJob(
    data.bookmarkId,
    {
      type: "index",
      bookmarkId: data.bookmarkId,
      userId: data.userId,
      embedding: data.embedding,
      generation: data.generation,
      // The text can change while the repair waits out its delay, and an edit's
      // own refresh does not run when automatic indexing is off. Keep the
      // fingerprint so the repair re-embeds instead of storing the old vector.
      textHash: data.textHash,
      repairAttempt: attempt,
      ...(data.slots ? { slots: data.slots } : {}),
      ...(data.similarEmbedding !== undefined
        ? { similarEmbedding: data.similarEmbedding }
        : {}),
      ...(data.force ? { force: data.force } : {}),
      ...(data.fingerprints ? { fingerprints: data.fingerprints } : {}),
    },
    data.userId,
    priority,
    `embed-repair:${data.bookmarkId}:${data.generation}:${attempt}`,
    60_000 * 2 ** (attempt - 1),
  );
}

/**
 * Re-embeds a bookmark whose vector may have been overwritten out of order.
 * Only used where the newer vector is not at hand, since the caller that
 * detects an out-of-order write does not hold it.
 *
 * Throws `QueueRetryAfterError` when the enqueue fails, so the retry does not
 * count against the index job's attempt limit: the durable refresh flag keeps
 * the repair pending, and a plain error would burn all four attempts on a
 * transient queue outage. Both queue backends retry these without invoking
 * `onError`, so the flag and the `repair_pending` counter are the signal.
 */
async function enqueueRefresh(
  bookmarkId: string,
  userId: string,
  priority: number | undefined,
  attempt: number,
  slots?: EmbeddingSlot[],
) {
  await enqueueRepairJob(
    bookmarkId,
    {
      type: "embed",
      bookmarkId,
      runTaggingOnComplete: false,
      force: true,
      repairAttempt: attempt,
      ...(slots ? { slots } : {}),
    },
    userId,
    priority,
    `embed-refresh:${bookmarkId}:${slots ? [...slots].sort().join("+") : "all"}:${attempt}`,
    0,
  );
}

/**
 * Persists the precomputed vectors, but only when no vector generated from
 * newer text is already in the store.
 *
 * Two independent guards apply:
 * - the fingerprints of the texts the vectors were computed from, so a run
 *   never writes a vector whose text changed while it was in flight;
 * - the generation the embed run claimed before reading the text, so a run
 *   that read older text cannot overwrite a newer run's vectors even when the
 *   fingerprints still match (see `utils/embeddingGeneration.ts`).
 */
export async function runIndex(
  vectorStoreClient: VectorStoreClient,
  job: DequeuedJob<ZEmbeddingsRequest>,
  data: IndexRequest,
) {
  const jobId = job.id;
  const bookmarkId = data.bookmarkId;
  const repairAttempt = data.repairAttempt ?? 0;

  // Jobs enqueued before the search/similar split carry neither `slots` nor
  // `similarEmbedding`: they only ever computed the search profile. Treating
  // them as "both" would coerce the missing `similarEmbedding` to `null`
  // below, which clears (or, on upgrade, deletes a just-backfilled) similar
  // vector. They are search-only.
  const isLegacyJob =
    data.slots === undefined && data.similarEmbedding === undefined;
  const requestedSlots: EmbeddingSlot[] =
    data.slots ?? (isLegacyJob ? ["search"] : getDefaultEmbeddingSlots());
  // When related articles are disabled, never write the similar vector. Jobs
  // queued before the feature was turned off may still carry one.
  const slots = serverConfig.embedding.enableSimilarArticles
    ? requestedSlots
    : requestedSlots.filter((slot) => slot !== "similar");
  if (slots.length === 0) {
    logger.debug(
      `[embeddings][${jobId}] Similar articles are disabled, skipping similar-only vector indexing`,
    );
    return;
  }

  // The text can change between the "embed" run that generated the vectors and
  // this run that persists them: edits are coalesced by an idempotency key that
  // does not order runs, and with several workers an older run can finish
  // last. Never write vectors for text that is no longer current; queue a
  // refresh and let that run persist the latest text. That enqueue coalesces
  // with any other refresh of the bookmark, which is safe: a queued run reads
  // the current text, and one that already read older text repeats this check
  // when it indexes.
  //
  // Ordering is handled separately by the generation below: the fingerprints
  // only cover runs that carry them (edit-driven refreshes and admin rebuilds),
  // because a crawl's own tagging and summarising may legitimately change the
  // text right after its embed run.
  const bookmark = await fetchBookmark(db, bookmarkId);
  if (!bookmark) {
    logger.info(
      `[embeddings][${jobId}] Bookmark ${bookmarkId} not found anymore, skipping vector indexing`,
    );
    return;
  }
  if (data.textHash || data.fingerprints) {
    const current = await buildEmbeddingTexts(bookmark);
    // Older index jobs carry a single hash of the search text; newer ones
    // carry a fingerprint per slot.
    const hasStaleTextHash = isStaleEmbeddingText(
      current.search,
      data.textHash,
    );
    const fingerprints = data.fingerprints;
    const hasStaleFingerprint =
      !!fingerprints &&
      slots.some((slot) => {
        const expected = fingerprints[slot];
        if (!expected) {
          return false;
        }
        return !current[slot] || fingerprint(current[slot]!) !== expected;
      });
    if (hasStaleTextHash || hasStaleFingerprint) {
      logger.info(
        `[embeddings][${jobId}] Bookmark text changed since the vectors were generated, skipping stale indexing and re-enqueueing an embed`,
      );
      // A text change starts a fresh refresh, not a repair of a store write.
      await triggerEmbeddingRefresh(bookmarkId, {
        priority: job.priority,
        groupId: bookmark.userId,
        ...(data.slots ? { slots: data.slots } : {}),
        // Always force: a delayed write repair can find text that changed
        // since its vector was generated, and the edit's own refresh exits
        // without re-embedding when automatic indexing is disabled. Admin
        // regeneration relies on the same forced replacement.
        force: true,
      });
      return;
    }
  }

  let previousGeneration: number | null = null;

  // A run can hold older text than one that already indexed. Skipping leaves
  // the vectors and the status to that newer run.
  if (data.generation !== undefined) {
    const claim = await claimVectorWrite(bookmarkId, data.generation);
    if (!claim.claimed) {
      if (claim.reason === "missing") {
        workerStatsCounter.labels("embeddings", "deleted").inc();
        logger.info(
          `[embeddings][${jobId}] Bookmark ${bookmarkId} no longer exists, skipping indexing ...`,
        );
        return;
      }
      workerStatsCounter.labels("embeddings", "superseded").inc();
      logger.info(
        `[embeddings][${jobId}] Generation ${claim.recorded} already indexed bookmark ${bookmarkId}, skipping ...`,
      );
      // A previous attempt may have written out of order and failed to enqueue
      // the repair. The flag is durable, so retry the repair from here.
      if (await needsRefresh(bookmarkId)) {
        await requestRepair(bookmarkId, repairAttempt, (nextAttempt) =>
          enqueueRefresh(
            bookmarkId,
            data.userId,
            job.priority,
            nextAttempt,
            data.slots,
          ),
        );
      }
      return;
    }
    previousGeneration = claim.previous;
  }

  const document: BookmarkVectorDocument = {
    id: bookmarkId,
    userId: data.userId,
    vectors: {
      // Only touch the slots this run computed: leaving a key out keeps the
      // stored vector, `null` clears it.
      ...(slots.includes("search") ? { search: data.embedding ?? null } : {}),
      ...(slots.includes("similar")
        ? { similar: data.similarEmbedding ?? null }
        : {}),
    },
  };
  try {
    await vectorStoreClient.addVectors([document]);
  } catch (e) {
    if (data.generation !== undefined) {
      if (isUncertainVectorWriteError(e)) {
        // The store may already hold this vector, so the claim must outlive
        // this attempt: an older queued run must not overwrite it and then
        // confirm its own vector as indexed. The flag makes the retry (or the
        // next run that finds itself superseded) request a repair.
        await markWriteUncertain(bookmarkId, data.generation).catch(
          (flagError) =>
            logger.error(
              `[embeddings][${jobId}] Failed to flag the uncertain write of bookmark ${bookmarkId}: ${flagError}`,
            ),
        );
      } else {
        // The vector never reached the store, so the claim must not outlive
        // this attempt: a queued older run may still store the best vector
        // available.
        await releaseVectorWrite(
          bookmarkId,
          data.generation,
          previousGeneration,
        ).catch((releaseError) =>
          logger.error(
            `[embeddings][${jobId}] Failed to release the vector write claim of bookmark ${bookmarkId}: ${releaseError}`,
          ),
        );
      }
      // Earlier attempts retry by themselves. Once they are exhausted, hand
      // the same vector to a repair job instead of re-embedding it, so a
      // bookmark is not left on an old vector while this one is usable.
      if (job.runNumber >= EmbeddingsQueue.opts.defaultJobArgs.numRetries) {
        await requestRepair(bookmarkId, repairAttempt, (nextAttempt) =>
          enqueueWriteRepair(data, nextAttempt, job.priority),
        );
      }
    }
    throw e;
  }

  // The bookmark (or its whole user) might have been deleted after the "embed"
  // job read it, and the delete could have reached the store before this add.
  // If it's gone now, remove the vector again.
  const afterWrite = await db.query.bookmarks.findFirst({
    where: eq(bookmarks.id, bookmarkId),
    columns: { id: true, embeddingIndexedGeneration: true },
  });
  if (!afterWrite) {
    logger.info(
      `[embeddings][${jobId}] Bookmark ${bookmarkId} was deleted while indexing, removing its embedding ...`,
    );
    await vectorStoreClient.deleteVectors([bookmarkId], {
      userId: data.userId,
    });
    return;
  }

  // Two index jobs for the same bookmark can pass the claim at the same time
  // and write out of order. If a newer generation landed while this run was
  // writing, the store may hold this run's older vectors: re-embed to repair.
  if (
    data.generation !== undefined &&
    afterWrite.embeddingIndexedGeneration !== null &&
    afterWrite.embeddingIndexedGeneration > data.generation
  ) {
    workerStatsCounter.labels("embeddings", "repaired").inc();
    logger.warn(
      `[embeddings][${jobId}] A newer embedding run indexed bookmark ${bookmarkId} while this run was writing, refreshing ...`,
    );
    // Deliberately forced: an index job only exists because auto-indexing is
    // on or the run was an explicit rebuild, and the repair must keep that
    // intent when automatic indexing is off.
    //
    // Recorded before enqueueing: if the enqueue fails, the retried job is
    // rejected at the claim above and re-enqueues the refresh from there.
    await markNeedsRefresh(bookmarkId, data.generation);
    await requestRepair(bookmarkId, repairAttempt, (nextAttempt) =>
      enqueueRefresh(
        bookmarkId,
        data.userId,
        job.priority,
        nextAttempt,
        data.slots,
      ),
    );
    return;
  }

  // Only a run that actually persisted the vectors may confirm "success", and
  // only a run that wrote the search profile: the status tracks whether the
  // bookmark has a usable search vector. The early returns above leave the
  // status untouched so the bookmark stays discoverable by
  // `regenerate-embeddings --status pending/failure`. Only a run that
  // participates in the generation ordering may clear the repair flag.
  if (slots.includes("search")) {
    await markEmbeddingSuccess(bookmarkId, data.generation !== undefined);
  }
  logger.info(
    `[embeddings][${jobId}] Indexed ${slots.join(" + ")} vector(s) for bookmark ${bookmarkId}`,
  );
  if (isLegacyJob && serverConfig.embedding.enableSimilarArticles) {
    // The startup backfill only looked at bookmarks that had already been
    // indexed successfully, so a legacy index job that was still queued at
    // upgrade time left its bookmark without a similar-articles vector.
    // Schedule it now that this job is done. The key is the same one the
    // backfill uses, so the two coalesce.
    logger.info(
      `[embeddings][${jobId}] Legacy index job, scheduling the similar-articles vector for bookmark ${bookmarkId}`,
    );
    await triggerEmbeddingRefresh(bookmarkId, {
      priority: job.priority,
      groupId: bookmark.userId,
      slots: ["similar"],
    });
  }
}

// Generates the bookmark embeddings and dispatches both the tagging job
// (carrying the search vector, so tagging need not wait for indexing) and a
// separate "index" job that persists the vectors. This run never calls
// addVectors, so it does not retry on indexing failures and therefore never
// re-triggers tagging.
// Exported for tests.
export async function runEmbed(
  job: DequeuedJob<ZEmbeddingsRequest>,
  data: EmbedRequest,
) {
  const jobId = job.id;
  const { bookmarkId, force } = data;
  const shouldTag = data.runTaggingOnComplete !== false;

  if (!serverConfig.embedding.enableAutoIndexing && !force) {
    logger.debug(
      `[embeddings][${jobId}] Bookmark embedding indexing is disabled, skipping embedding generation`,
    );
    // Nothing is queued any more, so the bookmark must not stay "pending".
    await clearPendingEmbeddingStatus(bookmarkId);
    if (shouldTag) {
      await enqueueTaggingFallback(job);
    }
    return;
  }

  // Claim the generation and read the text in one transaction: claiming
  // earlier is not enough on its own, because another embed worker could
  // claim, read older text and be skipped as superseded while this run holds
  // the higher generation. The "no embedding client" / "no content" paths below
  // burn a generation, which is harmless.
  const claimed = await claimEmbeddingGenerationAndRead(bookmarkId, (tx) =>
    fetchBookmark(tx, bookmarkId),
  );
  const generation = claimed?.generation;
  const bookmark = claimed?.value;
  if (generation === undefined || !bookmark) {
    logger.warn(
      `[embeddings][${jobId}] Bookmark ${bookmarkId} not found, it might have been deleted already. Skipping ...`,
    );
    return;
  }

  addLogFields<"embeddingsWorker.run">({
    "user.id": bookmark.userId,
  });

  const embeddingClient = EmbeddingClientFactory.build();
  if (!embeddingClient) {
    logger.debug(
      `[embeddings][${jobId}] No embedding client configured, skipping embedding generation`,
    );
    // No vector will be produced, so this bookmark cannot be "pending".
    await clearPendingEmbeddingStatus(bookmarkId);
    if (shouldTag) {
      await enqueueTagging(bookmarkId, bookmark.userId, job.priority);
    }
    return;
  }

  const embeddingTexts = await buildEmbeddingTexts(bookmark);
  // Only compute the vectors whose inputs changed. A narrow refresh on a
  // bookmark that was never indexed would leave it without the other vector,
  // so such bookmarks get both.
  //
  // A forced (admin) regeneration may still request one slot on its own, but a
  // similar-only rebuild of a bookmark without a search vector is not a real
  // use case: it would leave the bookmark permanently without a search vector
  // (and without ever reaching "success"), so it is widened to both as well.
  //
  // When related articles are disabled there is no similar vector to refresh:
  // drop that slot, and skip a similar-only job for an already indexed
  // bookmark. One for an unindexed bookmark still repairs the missing search
  // vector below.
  const activeSlots = data.slots?.filter(
    (slot) =>
      slot !== "similar" || serverConfig.embedding.enableSimilarArticles,
  );
  if (data.slots && activeSlots?.length === 0) {
    if (bookmark.embeddingStatus === "success") {
      logger.debug(
        `[embeddings][${jobId}] Similar articles are disabled, skipping similar-only embedding generation`,
      );
      return;
    }
  }
  const requestedSlots: EmbeddingSlot[] =
    activeSlots &&
    activeSlots.length > 0 &&
    (bookmark.embeddingStatus === "success" ||
      (force && activeSlots.includes("search")))
      ? activeSlots
      : getDefaultEmbeddingSlots();

  const requestedEmbeddings = requestedSlots
    .map((slot) => ({ slot, text: embeddingTexts[slot] }))
    .filter(
      (entry): entry is { slot: EmbeddingSlot; text: string } => !!entry.text,
    );
  const inputs = requestedEmbeddings.map((entry) => entry.text);
  if (inputs.length === 0) {
    logger.info(
      `[embeddings][${jobId}] No content found for bookmark ${bookmarkId}, skipping embedding generation`,
    );
    // There is nothing to embed, so no vector will ever be produced for this
    // bookmark by this job.
    await clearPendingEmbeddingStatus(bookmarkId);
    if (shouldTag) {
      await enqueueTagging(bookmarkId, bookmark.userId, job.priority);
    }
    return;
  }

  for (const { slot, text } of requestedEmbeddings) {
    logger.debug(
      `[embeddings][${jobId}] Embedding text length (${slot === "search" ? "search profile" : "similar articles"}): ${text.length} characters`,
    );
  }

  // One inference call generates all requested vectors (one per slot). The
  // client validates each returned embedding against EMBEDDING_DIMENSIONS.
  const embeddingResponse =
    await embeddingClient.generateEmbeddingFromText(inputs);

  if (
    !embeddingResponse.embeddings ||
    embeddingResponse.embeddings.length !== inputs.length
  ) {
    throw new Error(
      `[embeddings][${jobId}] No embeddings returned from inference client`,
    );
  }

  const vectors: Partial<Record<EmbeddingSlot, number[]>> = {};
  requestedEmbeddings.forEach((entry, i) => {
    vectors[entry.slot] = embeddingResponse.embeddings[i]!;
  });
  if (
    requestedSlots.includes("search") &&
    (!vectors.search || !embeddingTexts.search)
  ) {
    throw new Error(
      `[embeddings][${jobId}] Failed to generate the search-profile embedding for bookmark ${bookmarkId}`,
    );
  }
  addLogFields<"embeddingsWorker.run">({
    "embedding.prompt_tokens": embeddingResponse.promptTokens,
    "embedding.total_tokens": embeddingResponse.totalTokens,
  });

  // Hand off persistence to a separate "index" job whose retries are isolated
  // from tagging, then dispatch tagging last so nothing after it can throw and
  // cause this run to retry (and double-enqueue tagging). Tagging gets the
  // search-profile vector, matching what semantic search ranks against.
  await EmbeddingsQueue.enqueue(
    {
      type: "index",
      bookmarkId,
      userId: bookmark.userId,
      generation,
      // Carry the repair chain forward so a re-embed triggered by a repair
      // cannot reset the bound.
      ...(data.repairAttempt !== undefined
        ? { repairAttempt: data.repairAttempt }
        : {}),
      slots: requestedSlots,
      ...(force ? { force } : {}),
      ...(vectors.search ? { embedding: vectors.search } : {}),
      ...(vectors.similar ? { similarEmbedding: vectors.similar } : {}),
      // Edit-driven refreshes and admin rebuilds verify at index time that the
      // text they embedded is still current. A crawl's own embed does not: its
      // tagging and summarising may legitimately change the text right after
      // this run, and re-embedding for that would double the inference work.
      // These fingerprints are about text currency only: write ordering is
      // covered for every run by `generation`.
      ...(shouldTag
        ? {}
        : {
            ...(embeddingTexts.search && requestedSlots.includes("search")
              ? { textHash: fingerprint(embeddingTexts.search) }
              : {}),
            fingerprints: {
              ...(embeddingTexts.search && requestedSlots.includes("search")
                ? { search: fingerprint(embeddingTexts.search) }
                : {}),
              ...(embeddingTexts.similar && requestedSlots.includes("similar")
                ? { similar: fingerprint(embeddingTexts.similar) }
                : {}),
            },
          }),
    },
    {
      priority: job.priority,
      groupId: bookmark.userId,
    },
  );
  if (shouldTag) {
    await enqueueTagging(
      bookmarkId,
      bookmark.userId,
      job.priority,
      vectors.search,
    );
  }

  logger.info(
    `[embeddings][${jobId}] Generated ${inputs.length} embeddings for bookmark ${bookmarkId} (${inputs.map((t) => `${t.length} chars`).join(", ")}) using ${embeddingResponse.totalTokens ?? "unknown"} tokens; dispatched indexing${shouldTag ? " + tagging" : ""}`,
  );
}
