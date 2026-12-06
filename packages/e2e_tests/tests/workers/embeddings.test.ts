import { assert, beforeEach, describe, expect, inject, it } from "vitest";

import { createKarakeepClient } from "@karakeep/sdk";

import { createTestUser } from "../../utils/api";
import { waitUntil } from "../../utils/general";

interface MeiliVectorDocument {
  id: string;
  userId: string;
}

// The search profile keeps the index name used before the split, so existing
// installations keep their vectors.
const SEARCH_INDEX = "bookmarks_vectors";
const SIMILAR_INDEX = "bookmarks_similar_vectors";

describe("Embeddings Worker Tests", () => {
  const karakeepPort = inject("karakeepPort");
  const meiliPort = inject("meiliPort");

  if (!karakeepPort || !meiliPort) {
    throw new Error("Missing required environment variables");
  }

  let client: ReturnType<typeof createKarakeepClient>;
  let apiKey: string;

  beforeEach(async () => {
    apiKey = await createTestUser();
    client = createKarakeepClient({
      baseUrl: `http://localhost:${karakeepPort}/api/v1/`,
      headers: {
        "Content-Type": "application/json",
        authorization: `Bearer ${apiKey}`,
      },
    });
  });

  it("indexes and deletes all bookmark embeddings", async () => {
    const { data: createdBookmark, error } = await client.POST("/bookmarks", {
      body: {
        type: "text",
        title: "Embedding worker text bookmark",
        text: "Karakeep should generate and index an embedding for this bookmark.",
      },
    });

    if (error) {
      throw error;
    }
    assert(createdBookmark);

    await waitUntil(async () => {
      const { data: bookmark } = await client.GET("/bookmarks/{bookmarkId}", {
        params: {
          path: {
            bookmarkId: createdBookmark.id,
          },
        },
      });
      return bookmark?.embeddingStatus === "success";
    }, "Text bookmark embedding is indexed");

    // "success" is only written once the vectors are persisted, but assert
    // both profiles explicitly so a missing similar vector is caught.
    await waitUntil(async () => {
      const [searchVector, similarVector] = await Promise.all([
        getVectorDocument(meiliPort, SEARCH_INDEX, createdBookmark.id),
        getVectorDocument(meiliPort, SIMILAR_INDEX, createdBookmark.id),
      ]);
      return searchVector !== null && similarVector !== null;
    }, "Both bookmark vectors are indexed");

    const { response: deleteResponse } = await client.DELETE(
      "/bookmarks/{bookmarkId}",
      {
        params: {
          path: {
            bookmarkId: createdBookmark.id,
          },
        },
      },
    );

    expect(deleteResponse.status).toBe(204);

    await waitUntil(async () => {
      const [searchVector, similarVector] = await Promise.all([
        getVectorDocument(meiliPort, SEARCH_INDEX, createdBookmark.id),
        getVectorDocument(meiliPort, SIMILAR_INDEX, createdBookmark.id),
      ]);
      return searchVector === null && similarVector === null;
    }, "Both bookmark vectors are deleted");
  }, 120000);
});

async function getVectorDocument(
  meiliPort: number,
  indexName: string,
  bookmarkId: string,
): Promise<MeiliVectorDocument | null> {
  const response = await fetch(
    `http://localhost:${meiliPort}/indexes/${indexName}/documents/${bookmarkId}?fields=id,userId`,
    {
      headers: {
        Authorization: "Bearer dummy",
      },
    },
  );

  if (response.status === 404) {
    return null;
  }
  if (!response.ok) {
    throw new Error(
      `Failed to fetch vector document: ${response.status} ${await response.text()}`,
    );
  }
  return (await response.json()) as MeiliVectorDocument;
}
