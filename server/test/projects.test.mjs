import { test } from "node:test";
import assert from "node:assert/strict";
import { makeServer, jsonInit, login, projectData } from "./helpers.mjs";

async function twoUsers() {
  const server = makeServer();
  const alice = await login(server.call);
  server.discord.user = { id: "222", username: "bob", avatar: null };
  const bob = await login(server.call);
  return { ...server, alice, bob };
}

test("project CRUD round-trip", async () => {
  const { call } = makeServer();
  const { token } = await login(call);

  const createRes = await call(
    "/api/projects",
    jsonInit("POST", { name: "My Game", data: projectData() }, token),
  );
  assert.equal(createRes.status, 201);
  const created = await createRes.json();
  assert.ok(created.id);
  assert.equal(created.name, "My Game");
  assert.equal(created.size, projectData().length);
  assert.equal(created.version, 1);

  const list = await (await call("/api/projects", jsonInit("GET", undefined, token))).json();
  assert.equal(list.length, 1);
  assert.deepEqual(Object.keys(list[0]).sort(), ["id", "name", "size", "updated_at"]);

  const got = await (
    await call(`/api/projects/${created.id}`, jsonInit("GET", undefined, token))
  ).json();
  assert.equal(got.data, projectData());
  assert.equal(got.version, 1);

  const putRes = await call(
    `/api/projects/${created.id}`,
    jsonInit("PUT", { name: "My Game 2", data: projectData("v2") }, token),
  );
  assert.equal(putRes.status, 200);
  assert.equal((await putRes.json()).version, 2);

  const del = await call(`/api/projects/${created.id}`, jsonInit("DELETE", undefined, token));
  assert.equal(del.status, 200);
  assert.equal(
    (await call(`/api/projects/${created.id}`, jsonInit("GET", undefined, token))).status,
    404,
  );
});

test("cross-user isolation: get/put/delete/versions/restore of other's project is 404", async () => {
  const { call, alice, bob } = await twoUsers();
  const created = await (
    await call("/api/projects", jsonInit("POST", { name: "Alice's", data: projectData() }, alice.token))
  ).json();

  assert.equal(
    (await call(`/api/projects/${created.id}`, jsonInit("GET", undefined, bob.token))).status,
    404,
  );
  assert.equal(
    (await call(
      `/api/projects/${created.id}`,
      jsonInit("PUT", { name: "Hacked", data: projectData("x") }, bob.token),
    )).status,
    404,
  );
  assert.equal(
    (await call(`/api/projects/${created.id}`, jsonInit("DELETE", undefined, bob.token))).status,
    404,
  );
  assert.equal(
    (await call(`/api/projects/${created.id}/versions`, jsonInit("GET", undefined, bob.token))).status,
    404,
  );
  assert.equal(
    (await call(
      `/api/projects/${created.id}/restore`,
      jsonInit("POST", { version: 1 }, bob.token),
    )).status,
    404,
  );
  // Bob's list is empty; Alice's project is untouched.
  const bobList = await (await call("/api/projects", jsonInit("GET", undefined, bob.token))).json();
  assert.deepEqual(bobList, []);
  const aliceGot = await (
    await call(`/api/projects/${created.id}`, jsonInit("GET", undefined, alice.token))
  ).json();
  assert.equal(aliceGot.name, "Alice's");
  assert.equal(aliceGot.version, 1);
});

test("quota: 51st project is 403", async () => {
  const { call } = makeServer();
  const { token } = await login(call);
  for (let i = 0; i < 50; i++) {
    const res = await call(
      "/api/projects",
      jsonInit("POST", { name: `P${i}`, data: projectData() }, token),
    );
    assert.equal(res.status, 201, `create ${i}`);
  }
  const res = await call(
    "/api/projects",
    jsonInit("POST", { name: "One too many", data: projectData() }, token),
  );
  assert.equal(res.status, 403);
  assert.equal((await res.json()).error, "quota_exceeded");
});

test("size cap: data over 1 MiB is 413", async () => {
  const { call } = makeServer();
  const { token } = await login(call);
  const big = JSON.stringify({ format: "ainforge/1", blob: "x".repeat(1024 * 1024) });
  const res = await call(
    "/api/projects",
    jsonInit("POST", { name: "Big", data: big }, token),
  );
  assert.equal(res.status, 413);
});

test("validation: bad name, non-JSON data, bad format field", async () => {
  const { call } = makeServer();
  const { token } = await login(call);
  const post = (body) => call("/api/projects", jsonInit("POST", body, token));

  assert.equal((await post({ name: "", data: projectData() })).status, 400);
  assert.equal((await post({ name: "x".repeat(81), data: projectData() })).status, 400);
  assert.equal((await post({ name: "Ok", data: "not json" })).status, 400);
  assert.equal((await post({ name: "Ok", data: "{broken" })).status, 400);
  assert.equal((await post({ name: "Ok", data: "[1,2]" })).status, 400);
  assert.equal(
    (await post({ name: "Ok", data: JSON.stringify({ format: 42 }) })).status,
    400,
  );
  assert.equal((await post({ name: "x".repeat(80), data: projectData() })).status, 201);
});

test("versions: keep last 5, restore creates a new version", async () => {
  const { call } = makeServer();
  const { token } = await login(call);
  const created = await (
    await call("/api/projects", jsonInit("POST", { name: "G", data: projectData("v1") }, token))
  ).json();

  for (let v = 2; v <= 7; v++) {
    const res = await call(
      `/api/projects/${created.id}`,
      jsonInit("PUT", { name: "G", data: projectData(`v${v}`) }, token),
    );
    assert.equal((await res.json()).version, v);
  }

  const versions = await (
    await call(`/api/projects/${created.id}/versions`, jsonInit("GET", undefined, token))
  ).json();
  assert.equal(versions.length, 5);
  assert.deepEqual(versions.map((v) => v.version), [7, 6, 5, 4, 3]);
  for (const v of versions) {
    assert.deepEqual(Object.keys(v).sort(), ["size", "updated_at", "version"]);
  }

  // Pruned version cannot be restored.
  assert.equal(
    (await call(
      `/api/projects/${created.id}/restore`,
      jsonInit("POST", { version: 1 }, token),
    )).status,
    404,
  );

  const restoreRes = await call(
    `/api/projects/${created.id}/restore`,
    jsonInit("POST", { version: 3 }, token),
  );
  assert.equal(restoreRes.status, 200);
  const restored = await restoreRes.json();
  assert.equal(restored.version, 8);
  assert.equal(restored.data, projectData("v3"));

  const got = await (
    await call(`/api/projects/${created.id}`, jsonInit("GET", undefined, token))
  ).json();
  assert.equal(got.data, projectData("v3"));
  assert.equal(got.version, 8);

  const after = await (
    await call(`/api/projects/${created.id}/versions`, jsonInit("GET", undefined, token))
  ).json();
  assert.deepEqual(after.map((v) => v.version), [8, 7, 6, 5, 4]);
});
