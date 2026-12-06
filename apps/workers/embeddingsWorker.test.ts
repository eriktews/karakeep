import { describe, expect, it } from "vitest";

import type { ZEmbeddingsRequest } from "@karakeep/shared-server";

import { embeddingStatusUpdate } from "./workers/embeddingsWorker";

const embedJob: ZEmbeddingsRequest = {
  type: "embed",
  bookmarkId: "bookmark-1",
  runTaggingOnComplete: true,
};

const indexJob: ZEmbeddingsRequest = {
  type: "index",
  bookmarkId: "bookmark-1",
  userId: "user-1",
  embedding: [0.1, 0.2],
};

const deleteJob: ZEmbeddingsRequest = {
  type: "delete",
  bookmarkId: "bookmark-1",
  userId: "user-1",
};

const deleteUserJob: ZEmbeddingsRequest = {
  type: "delete_user",
  userId: "user-1",
};

describe("embeddingStatusUpdate", () => {
  it("marks success only once an index job persisted the vector", () => {
    expect(embeddingStatusUpdate(embedJob, "success")).toBeNull();
    expect(embeddingStatusUpdate(indexJob, "success")).toEqual({
      value: "success",
      onlyWhenPending: false,
    });
  });

  it("records failures only where the status is still pending", () => {
    expect(embeddingStatusUpdate(embedJob, "failure")).toEqual({
      value: "failure",
      onlyWhenPending: true,
    });
    expect(embeddingStatusUpdate(indexJob, "failure")).toEqual({
      value: "failure",
      onlyWhenPending: true,
    });
  });

  it("never touches the status of a delete job", () => {
    for (const status of ["success", "failure"] as const) {
      expect(embeddingStatusUpdate(deleteJob, status)).toBeNull();
      expect(embeddingStatusUpdate(deleteUserJob, status)).toBeNull();
    }
  });
});
