import { afterEach, describe, expect, it, vi } from "vitest";

import serverConfig from "@karakeep/shared/config";

import {
  buildCrawlIdempotencyKey,
  EmbeddingsQueue,
  embeddingInputsChanged,
  getAffectedEmbeddingSlots,
  triggerEmbeddingRefresh,
  zEmbeddingsRequestSchema,
} from "./queues";

describe("buildCrawlIdempotencyKey", () => {
  it("gives the same key whether a flag is left out or set to its default", () => {
    expect(
      buildCrawlIdempotencyKey({
        bookmarkId: "b1",
        archiveFullPage: true,
        offlineCopiesOnly: true,
      }),
    ).toBe(
      buildCrawlIdempotencyKey({
        offlineCopiesOnly: true,
        storePdf: false,
        archiveFullPage: true,
        bookmarkId: "b1",
      }),
    );
  });

  it("gives different keys for different crawls", () => {
    const base = { bookmarkId: "b1", archiveFullPage: true };
    expect(buildCrawlIdempotencyKey(base)).not.toBe(
      buildCrawlIdempotencyKey({ ...base, offlineCopiesOnly: true }),
    );
    expect(buildCrawlIdempotencyKey(base)).not.toBe(
      buildCrawlIdempotencyKey({ ...base, runInference: false }),
    );
  });
});

describe("zEmbeddingsRequestSchema", () => {
  it("accepts an index job enqueued by a version without generations", () => {
    // Jobs queued before the generation field existed must still validate and
    // write as before.
    expect(
      zEmbeddingsRequestSchema.parse({
        type: "index",
        bookmarkId: "b1",
        userId: "u1",
        embedding: [0.1, 0.2],
      }),
    ).toEqual({
      type: "index",
      bookmarkId: "b1",
      userId: "u1",
      embedding: [0.1, 0.2],
    });
  });

  it("keeps the generation of an index job that carries one", () => {
    expect(
      zEmbeddingsRequestSchema.parse({
        type: "index",
        bookmarkId: "b1",
        userId: "u1",
        embedding: [0.1, 0.2],
        generation: 3,
      }),
    ).toMatchObject({ generation: 3 });
  });

  it("keeps the repair attempt on both job kinds", () => {
    expect(
      zEmbeddingsRequestSchema.parse({
        type: "embed",
        bookmarkId: "b1",
        force: true,
        runTaggingOnComplete: false,
        repairAttempt: 2,
      }),
    ).toMatchObject({ repairAttempt: 2 });
    expect(
      zEmbeddingsRequestSchema.parse({
        type: "index",
        bookmarkId: "b1",
        userId: "u1",
        embedding: [0.1, 0.2],
        generation: 3,
        repairAttempt: 1,
      }),
    ).toMatchObject({ repairAttempt: 1 });
  });
});

describe("embeddingInputsChanged", () => {
  it("is true for any field that feeds the embedding text", () => {
    for (const changes of [
      { title: true },
      { summary: true },
      { content: true },
      { note: true },
      { tags: true },
      { linkMetadata: true },
    ]) {
      expect(embeddingInputsChanged(changes)).toBe(true);
    }
  });

  it("is false when nothing relevant changed", () => {
    expect(embeddingInputsChanged({})).toBe(false);
    expect(embeddingInputsChanged({ title: false, note: false })).toBe(false);
  });
});

describe("getAffectedEmbeddingSlots", () => {
  const original = serverConfig.embedding.enableSimilarArticles;
  afterEach(() => {
    serverConfig.embedding.enableSimilarArticles = original;
  });

  it("only refreshes the search profile for note, tag and metadata edits", () => {
    for (const changes of [
      { note: true },
      { tags: true },
      { linkMetadata: true },
    ]) {
      expect(getAffectedEmbeddingSlots(changes)).toEqual(["search"]);
    }
  });

  it("refreshes both profiles when the title, summary or content changes", () => {
    for (const changes of [
      { title: true },
      { summary: true },
      { content: true },
    ]) {
      expect(getAffectedEmbeddingSlots(changes)).toEqual(["search", "similar"]);
    }
  });

  it("collapses to the search profile when similar articles are disabled", () => {
    serverConfig.embedding.enableSimilarArticles = false;
    expect(getAffectedEmbeddingSlots({ title: true })).toEqual(["search"]);
    expect(getAffectedEmbeddingSlots({})).toEqual([]);
  });

  it("returns nothing when no embedding input changed", () => {
    expect(getAffectedEmbeddingSlots({})).toEqual([]);
  });
});

describe("triggerEmbeddingRefresh", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("enqueues a non-tagging embed with a coalescing key", async () => {
    const enqueue = vi
      .spyOn(EmbeddingsQueue, "enqueue")
      .mockResolvedValue(undefined);

    await triggerEmbeddingRefresh("bookmark-1", {
      groupId: "user-1",
      priority: 5,
    });

    expect(enqueue).toHaveBeenCalledWith(
      {
        bookmarkId: "bookmark-1",
        type: "embed",
        runTaggingOnComplete: false,
      },
      {
        groupId: "user-1",
        priority: 5,
        idempotencyKey: "embed-refresh:bookmark-1",
      },
    );
  });

  it("forwards force so a broken vector can be rebuilt", async () => {
    const enqueue = vi
      .spyOn(EmbeddingsQueue, "enqueue")
      .mockResolvedValue(undefined);

    await triggerEmbeddingRefresh("bookmark-1", { force: true });

    expect(enqueue).toHaveBeenCalledWith(
      expect.objectContaining({ force: true }),
      { idempotencyKey: "embed-refresh:bookmark-1" },
    );
  });

  it("scopes the refresh to the requested slots", async () => {
    const enqueue = vi
      .spyOn(EmbeddingsQueue, "enqueue")
      .mockResolvedValue(undefined);

    await triggerEmbeddingRefresh("bookmark-1", { slots: ["search"] });

    expect(enqueue).toHaveBeenCalledWith(
      {
        bookmarkId: "bookmark-1",
        type: "embed",
        runTaggingOnComplete: false,
        slots: ["search"],
      },
      { idempotencyKey: "embed-refresh:bookmark-1:search" },
    );
  });

  it("drops a similar-only refresh when similar articles are disabled", async () => {
    const original = serverConfig.embedding.enableSimilarArticles;
    serverConfig.embedding.enableSimilarArticles = false;
    const enqueue = vi
      .spyOn(EmbeddingsQueue, "enqueue")
      .mockResolvedValue(undefined);
    try {
      await triggerEmbeddingRefresh("bookmark-1", { slots: ["similar"] });
      expect(enqueue).not.toHaveBeenCalled();
    } finally {
      serverConfig.embedding.enableSimilarArticles = original;
    }
  });
});
