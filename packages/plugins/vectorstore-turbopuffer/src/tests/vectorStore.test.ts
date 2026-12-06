import { describe, expect, it } from "vitest";

import { isUncertainVectorWriteError } from "@karakeep/shared/vectorStore";
import { APIConnectionTimeoutError } from "@turbopuffer/turbopuffer";

import type { Handler } from "../../../search-turbopuffer/src/tests/fakeTurbopuffer";
import { distanceToScore, TurbopufferVectorClient } from "..";
import { isDefiniteWriteFailure } from "../../../lib/turbopuffer";
import {
  createFakeTurbopuffer,
  notFound,
  queryResponse,
} from "../../../search-turbopuffer/src/tests/fakeTurbopuffer";

const PREFIX = "kk";
const USER = "user1";
const NS_PATH = `/v2/namespaces/${PREFIX}-vec-${USER}`;
const SIMILAR_NS_PATH = `/v2/namespaces/${PREFIX}-vec-similar-${USER}`;

function setup(handler?: Handler) {
  const fake = createFakeTurbopuffer(handler);
  const client = new TurbopufferVectorClient(fake.client, {
    namespacePrefix: PREFIX,
    dimensions: 3,
    consistency: "strong",
  });
  return { ...fake, client };
}

const hits = (...rows: [string, number][]) =>
  queryResponse(rows.map(([id, $dist]) => ({ id, $dist })));

it("maps cosine distance to Meilisearch's (1 + cosine) / 2, clamped to 0..1", () => {
  for (const cosine of [-1, -0.5, 0, 0.5, 1]) {
    // turbopuffer's cosine_distance is 1 - cosine.
    expect(distanceToScore(1 - cosine)).toBeCloseTo((1 + cosine) / 2, 10);
  }
  expect(distanceToScore(-0.0001)).toBe(1);
  expect(distanceToScore(2.0001)).toBe(0);
});

describe("TurbopufferVectorClient", () => {
  it("upserts each profile into its own per-user namespace", async () => {
    const { client, requests } = setup();
    await client.addVectors([
      { id: "b1", userId: USER, vectors: { search: [0.1, 0.2, 0.3] } },
      { id: "b2", userId: USER, vectors: { similar: [0.4, 0.5, 0.6] } },
      {
        id: "b3",
        userId: "other",
        vectors: { search: [0.7, 0.8, 0.9], similar: [0.1, 0.1, 0.1] },
      },
    ]);

    const byPath = requests.map((r) => ({
      path: r.path,
      ids: (r.body as { upsert_rows: { id: string }[] }).upsert_rows.map(
        (row) => row.id,
      ),
    }));
    expect(byPath).toEqual(
      expect.arrayContaining([
        { path: NS_PATH, ids: ["b1"] },
        { path: SIMILAR_NS_PATH, ids: ["b2"] },
        { path: `/v2/namespaces/${PREFIX}-vec-other`, ids: ["b3"] },
        {
          path: `/v2/namespaces/${PREFIX}-vec-similar-other`,
          ids: ["b3"],
        },
      ]),
    );
    expect(byPath).toHaveLength(4);
  });

  it("leaves an omitted profile alone and deletes a null one", async () => {
    const { client, requests } = setup();
    await client.addVectors([
      { id: "b1", userId: USER, vectors: {} },
      { id: "b2", userId: USER, vectors: { search: null } },
    ]);

    expect(requests).toEqual([
      {
        method: "POST",
        path: NS_PATH,
        query: {},
        body: { deletes: ["b2"] },
      },
    ]);
  });

  it("searches with ANN, maps scores and applies the threshold", async () => {
    const { client, requests } = setup(() =>
      hits(["b1", 0], ["b2", 0.6], ["b3", 1]),
    );
    const resp = await client.search({
      userId: USER,
      vector: [1, 0, 0],
      filter: [{ type: "in", field: "id", values: ["b1", "b2"] }],
      limit: 5,
      rankingScoreThreshold: 0.6,
    });
    expect(requests).toEqual([
      {
        method: "POST",
        path: `${NS_PATH}/query`,
        query: {},
        body: {
          rank_by: ["vector", "ANN", [1, 0, 0]],
          top_k: 5,
          filters: ["id", "In", ["b1", "b2"]],
          include_attributes: false,
        },
      },
    ]);
    expect(resp.hits).toEqual([
      { id: "b1", score: 1 },
      { id: "b2", score: 0.7 },
    ]);
  });

  it("finds similar bookmarks: looks up the vector, then excludes the bookmark from the ANN query", async () => {
    const { client, requests } = setup((req) =>
      (req.body as { rank_by: unknown[] }).rank_by[1] === "asc"
        ? queryResponse([{ id: "b1", vector: [0, 1, 0] }])
        : hits(["b2", 0.2], ["b3", 0.8]),
    );
    const resp = await client.findSimilar({
      userId: USER,
      id: "b1",
      filter: [{ type: "in", field: "id", values: ["b2", "b3"] }],
      limit: 7,
    });
    expect(requests.map((r) => r.body)).toEqual([
      {
        rank_by: ["id", "asc"],
        filters: ["id", "Eq", "b1"],
        top_k: 1,
        include_attributes: ["vector"],
      },
      {
        rank_by: ["vector", "ANN", [0, 1, 0]],
        // limit 7 plus one probe row to know whether another page exists.
        top_k: 8,
        filters: [
          "And",
          [
            ["id", "NotEq", "b1"],
            ["id", "In", ["b2", "b3"]],
          ],
        ],
        include_attributes: false,
      },
    ]);
    // b3's score (0.6) is below the 0.75 findSimilar threshold.
    expect(resp.hits).toEqual([{ id: "b2", score: 0.9 }]);
    expect(resp.hasMore).toBe(false);
  });

  it("reads the similar profile from its own namespace when asked", async () => {
    const { client, requests } = setup((req) =>
      (req.body as { rank_by: unknown[] }).rank_by[1] === "asc"
        ? queryResponse([{ id: "b1", vector: [0, 1, 0] }])
        : hits(["b2", 0.2]),
    );
    const resp = await client.findSimilar({
      userId: USER,
      id: "b1",
      embedder: "similar",
      limit: 4,
    });

    expect(requests.map((r) => r.path)).toEqual([
      `${SIMILAR_NS_PATH}/query`,
      `${SIMILAR_NS_PATH}/query`,
    ]);
    expect(resp.hits).toEqual([{ id: "b2", score: 0.9 }]);
  });

  it("pages with an offset after applying the caller's threshold", async () => {
    const { client, requests } = setup((req) =>
      (req.body as { rank_by: unknown[] }).rank_by[1] === "asc"
        ? queryResponse([{ id: "b1", vector: [0, 1, 0] }])
        : hits(["b2", 0], ["b3", 0.2], ["b4", 0.6], ["b5", 0.8]),
    );
    const resp = await client.findSimilar({
      userId: USER,
      id: "b1",
      limit: 2,
      offset: 1,
      // Drops b4 (0.7) and b5 (0.6): only b2 (1) and b3 (0.9) survive.
      rankingScoreThreshold: 0.8,
    });
    expect(requests[1].body).toMatchObject({ top_k: 4 });
    expect(resp.hits).toEqual([{ id: "b3", score: 0.9 }]);
    expect(resp.hasMore).toBe(false);
  });

  it("reports more hits when the window is full", async () => {
    const { client } = setup((req) =>
      (req.body as { rank_by: unknown[] }).rank_by[1] === "asc"
        ? queryResponse([{ id: "b1", vector: [0, 1, 0] }])
        : hits(["b2", 0], ["b3", 0.1], ["b4", 0.2], ["b5", 0.3]),
    );
    const resp = await client.findSimilar({
      userId: USER,
      id: "b1",
      limit: 2,
      rankingScoreThreshold: 0.8,
    });
    expect(resp.hits.map((h) => h.id)).toEqual(["b2", "b3"]);
    expect(resp.hasMore).toBe(true);
  });

  it("returns nothing when the bookmark has no vector", async () => {
    const { client, requests } = setup(() => queryResponse([]));
    const resp = await client.findSimilar({ userId: USER, id: "b1" });
    expect(resp.hits).toEqual([]);
    expect(requests).toHaveLength(1);
  });

  it("returns nothing for a user without a namespace", async () => {
    const { client } = setup(() => notFound);
    const query = { userId: USER, vector: [1, 0, 0] };
    expect((await client.search(query)).hits).toEqual([]);
    expect((await client.findSimilar({ userId: USER, id: "b1" })).hits).toEqual(
      [],
    );
  });

  it("routes deletes by user id and skips legacy jobs without one", async () => {
    const { client, requests } = setup();
    await client.deleteVectors(["b1"], { userId: USER });
    await client.deleteVectors(["b2"]);
    expect(requests).toEqual([
      { method: "POST", path: NS_PATH, query: {}, body: { deletes: ["b1"] } },
      {
        method: "POST",
        path: SIMILAR_NS_PATH,
        query: {},
        body: { deletes: ["b1"] },
      },
    ]);
  });

  it("clears only this deployment's vector namespaces, slot by slot", async () => {
    const { client, requests } = setup((req) => {
      if (req.method !== "GET") {
        return undefined;
      }
      if (req.query.prefix === `${PREFIX}-vec-similar-`) {
        return {
          body: {
            namespaces: [
              { id: `${PREFIX}-vec-similar-u1` },
              { id: `${PREFIX}-vec-u1` },
            ],
          },
        };
      }
      return {
        body: {
          namespaces: [
            { id: `${PREFIX}-vec-u1` },
            { id: `${PREFIX}-vec-u2` },
            { id: `${PREFIX}-vec-similar-u1` },
            { id: `${PREFIX}-vec-staging-u1` },
          ],
        },
      };
    });
    await client.clearIndex();
    expect(
      requests
        .filter((r) => r.method === "DELETE")
        .map((r) => r.path)
        .sort(),
    ).toEqual([
      `/v2/namespaces/${PREFIX}-vec-similar-u1`,
      `/v2/namespaces/${PREFIX}-vec-u1`,
      `/v2/namespaces/${PREFIX}-vec-u2`,
    ]);
  });

  it("clears a single slot when asked", async () => {
    const { client, requests } = setup((req) =>
      req.method === "GET"
        ? { body: { namespaces: [{ id: `${PREFIX}-vec-similar-u1` }] } }
        : undefined,
    );
    await client.clearIndex(["similar"]);
    expect(
      requests.filter((r) => r.method === "DELETE").map((r) => r.path),
    ).toEqual([`/v2/namespaces/${PREFIX}-vec-similar-u1`]);
  });
});

describe("TurbopufferVectorClient write failures", () => {
  it("reports a rejected request as a definite failure", async () => {
    // turbopuffer rejected the write before applying it.
    const { client } = setup(() => ({
      status: 400,
      body: { status: "error", error: "invalid vector" },
    }));

    const error = await client
      .addVectors([
        { id: "b1", userId: USER, vectors: { search: [0.1, 0.2, 0.3] } },
      ])
      .catch((e) => e);

    expect(error).toBeInstanceOf(Error);
    expect(isUncertainVectorWriteError(error)).toBe(false);
  });

  it("reports a server failure as an unknown outcome", async () => {
    // The write may have been applied before the server failed.
    const { client } = setup(() => ({
      status: 503,
      body: { status: "error", error: "unavailable" },
    }));

    const error = await client
      .addVectors([
        { id: "b1", userId: USER, vectors: { search: [0.1, 0.2, 0.3] } },
      ])
      .catch((e) => e);

    expect(isUncertainVectorWriteError(error)).toBe(true);
  });

  it("reports a connection failure as an unknown outcome", () => {
    // A timeout carries no status, so it says nothing about whether the write
    // landed.
    expect(
      isDefiniteWriteFailure(
        new APIConnectionTimeoutError({ message: "timeout" }),
      ),
    ).toBe(false);
  });
});
