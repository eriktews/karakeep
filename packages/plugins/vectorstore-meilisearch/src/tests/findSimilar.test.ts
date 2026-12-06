import { describe, expect, it, vi } from "vitest";

import { MeiliSearchVectorClient } from "..";

type ConstructorArgs = ConstructorParameters<typeof MeiliSearchVectorClient>;
interface StubIndex {
  searchSimilarDocuments: ReturnType<typeof vi.fn>;
}

function setup(hits: { id: string; _rankingScore: number }[]) {
  const searchIndex: StubIndex = {
    searchSimilarDocuments: vi.fn().mockResolvedValue({
      hits,
      processingTimeMs: 2,
    }),
  };
  const similarIndex: StubIndex = {
    searchSimilarDocuments: vi.fn().mockResolvedValue({
      hits,
      processingTimeMs: 2,
    }),
  };
  const client = new MeiliSearchVectorClient(
    searchIndex as unknown as ConstructorArgs[0],
    similarIndex as unknown as ConstructorArgs[1],
    {} as unknown as ConstructorArgs[2],
    30,
    100,
    100,
  );
  return { client, searchIndex, similarIndex };
}

describe("MeiliSearchVectorClient.findSimilar", () => {
  it("ranks against the search profile by default", async () => {
    const { client, searchIndex, similarIndex } = setup([
      { id: "b1", _rankingScore: 1 },
      { id: "b2", _rankingScore: 0.9 },
      { id: "b3", _rankingScore: 0.8 },
    ]);
    const resp = await client.findSimilar({
      userId: "u1",
      id: "anchor",
      limit: 2,
      offset: 3,
      rankingScoreThreshold: 0.6,
    });

    expect(searchIndex.searchSimilarDocuments).toHaveBeenCalledWith({
      id: "anchor",
      filter: ['userId = "u1"'],
      offset: 3,
      limit: 3,
      attributesToRetrieve: ["id"],
      showRankingScore: true,
      embedder: "default",
      rankingScoreThreshold: 0.6,
    });
    expect(similarIndex.searchSimilarDocuments).not.toHaveBeenCalled();
    expect(resp.hits).toEqual([
      { id: "b1", score: 1 },
      { id: "b2", score: 0.9 },
    ]);
    expect(resp.hasMore).toBe(true);
    expect(resp.processingTimeMs).toBe(2);
  });

  it("reads the similar index when the similar profile is asked for", async () => {
    const { client, searchIndex, similarIndex } = setup([
      { id: "b1", _rankingScore: 0.9 },
    ]);
    const resp = await client.findSimilar({
      userId: "u1",
      id: "anchor",
      embedder: "similar",
      limit: 5,
    });

    expect(similarIndex.searchSimilarDocuments).toHaveBeenCalledWith(
      expect.objectContaining({
        id: "anchor",
        offset: undefined,
        limit: 6,
        filter: ['userId = "u1"'],
      }),
    );
    expect(searchIndex.searchSimilarDocuments).not.toHaveBeenCalled();
    expect(resp.hits).toEqual([{ id: "b1", score: 0.9 }]);
    expect(resp.hasMore).toBe(false);
  });

  it("keeps the default threshold when none is passed", async () => {
    const { client, searchIndex } = setup([]);
    const resp = await client.findSimilar({ userId: "u1", id: "anchor" });

    expect(searchIndex.searchSimilarDocuments.mock.calls[0][0]).toMatchObject({
      limit: 11,
      rankingScoreThreshold: 0.75,
    });
    expect(resp.hasMore).toBe(false);
  });
});
