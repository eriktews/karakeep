import { afterEach, describe, expect, it, vi } from "vitest";

import {
  buildCrawlIdempotencyKey,
  EmbeddingsQueue,
  embeddingInputsChanged,
  triggerEmbeddingRefresh,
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
});
