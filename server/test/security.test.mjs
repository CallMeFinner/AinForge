import { test } from "node:test";
import assert from "node:assert/strict";
import { makeServer, jsonInit, login, confirm, projectData } from "./helpers.mjs";

async function toConfirmPage(call) {
  const login = await (await call("/auth/code", { method: "POST" })).json();
  const start = await call(`/auth/start?code=${login.code}`);
  const state = new URL(start.headers.get("Location")).searchParams.get("state");
  const page = await (await call(`/auth/discord/callback?code=dc&state=${state}`)).text();
  return { ...login, page };
}

test("restarting a login kills the parked identity", async () => {
  const { call } = makeServer();
  const a = await toConfirmPage(call);
  await call(`/auth/start?code=${a.code}`); // attacker holds the app code
  assert.equal((await confirm(call, a.page, a.user_code)).status, 400);
});

test("five wrong codes burn the login", async () => {
  const { call } = makeServer();
  const a = await toConfirmPage(call);
  for (let i = 0; i < 5; i++) assert.equal((await confirm(call, a.page, "000000")).status, 400);
  assert.equal((await confirm(call, a.page, a.user_code)).status, 410);
});

test("login codes are limited per IP", async () => {
  const { call } = makeServer();
  const init = { method: "POST", headers: { "CF-Connecting-IP": "1.2.3.4" } };
  for (let i = 0; i < 20; i++) assert.equal((await call("/auth/code", init)).status, 200);
  assert.equal((await call("/auth/code", init)).status, 429);
});

test("stale base_version is a 409", async () => {
  const { call } = makeServer();
  const { token } = await login(call);
  const body = { name: "p", data: projectData() };
  const { id } = await (await call("/api/projects", jsonInit("POST", body, token))).json();
  const put = () => call(`/api/projects/${id}`, jsonInit("PUT", { ...body, base_version: 1 }, token));
  assert.equal((await put()).status, 200);
  assert.equal((await put()).status, 409);
});

test("deleting does not reset the publish limit", async () => {
  const { call } = makeServer();
  const { token } = await login(call);
  const body = {
    title: "t", format: "aforge", payload: "{}",
    thumbnail_png_base64: Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]).toString("base64"),
  };
  for (let i = 0; i < 5; i++) {
    const { id } = await (await call("/api/gallery", jsonInit("POST", body, token))).json();
    assert.equal((await call(`/api/gallery/${id}`, jsonInit("DELETE", undefined, token))).status, 200);
    assert.equal((await call(`/api/gallery/${id}`)).status, 404);
  }
  assert.equal((await call("/api/gallery", jsonInit("POST", body, token))).status, 429);
});

test("malformed path escape is a 400", async () => {
  const { call } = makeServer();
  assert.equal((await call("/api/gallery/%E0")).status, 400);
});
