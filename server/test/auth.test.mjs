import { test } from "node:test";
import assert from "node:assert/strict";
import { makeServer, jsonInit, login, confirm, BASE } from "./helpers.mjs";

test("POST /auth/code returns 64-hex code, login_url, expires_in 600", async () => {
  const { call } = makeServer();
  const res = await call("/auth/code", { method: "POST" });
  assert.equal(res.status, 200);
  const body = await res.json();
  assert.match(body.code, /^[0-9a-f]{64}$/);
  assert.equal(body.expires_in, 600);
  assert.equal(body.login_url, `${BASE}/auth/start?code=${body.code}`);
});

test("GET /auth/start redirects to Discord authorize, identify scope only", async () => {
  const { call } = makeServer();
  const { code } = await (await call("/auth/code", { method: "POST" })).json();
  const res = await call(`/auth/start?code=${code}`);
  assert.equal(res.status, 302);
  const url = new URL(res.headers.get("Location"));
  assert.equal(`${url.origin}${url.pathname}`, "https://discord.com/oauth2/authorize");
  assert.equal(url.searchParams.get("response_type"), "code");
  assert.equal(url.searchParams.get("scope"), "identify");
  assert.equal(url.searchParams.get("client_id"), "1017696251510272060");
  assert.equal(
    url.searchParams.get("redirect_uri"),
    `${BASE}/auth/discord/callback`,
  );
  assert.match(url.searchParams.get("state"), /^[0-9a-f]{64}$/);
});

test("GET /auth/start with unknown code is 410", async () => {
  const { call } = makeServer();
  const res = await call(`/auth/start?code=${"0".repeat(64)}`);
  assert.equal(res.status, 410);
});

test("poll: pending -> ok -> consumed (second poll 410)", async () => {
  const { call, discord } = makeServer();
  const { code, user_code } = await (await call("/auth/code", { method: "POST" })).json();

  const pending = await (await call("/auth/poll", jsonInit("POST", { code }))).json();
  assert.deepEqual(pending, { status: "pending" });

  const start = await call(`/auth/start?code=${code}`);
  const state = new URL(start.headers.get("Location")).searchParams.get("state");
  const callback = await call(`/auth/discord/callback?code=dc&state=${state}`);
  assert.equal(callback.status, 200);
  assert.match(callback.headers.get("Content-Type"), /text\/html/);
  const page = await callback.text();
  assert.match(page, /Enter the code/);
  // Approving on Discord alone must not sign the app in.
  assert.deepEqual(await (await call("/auth/poll", jsonInit("POST", { code }))).json(), { status: "pending" });
  assert.match(await (await confirm(call, page, user_code)).text(), /Signed in/);

  // Token exchange went to Discord form-urlencoded with the env secret.
  assert.equal(discord.tokenRequests.length, 1);
  const form = new URLSearchParams(discord.tokenRequests[0].body);
  assert.equal(form.get("grant_type"), "authorization_code");
  assert.equal(form.get("client_id"), "1017696251510272060");
  assert.equal(form.get("client_secret"), "test-only-value");
  assert.equal(form.get("redirect_uri"), `${BASE}/auth/discord/callback`);
  assert.match(discord.tokenRequests[0].headers["User-Agent"], /^AinForge /);
  assert.match(discord.meRequests[0].headers["User-Agent"], /^AinForge /);
  assert.equal(
    discord.meRequests[0].headers.Authorization,
    "Bearer discord-access-token",
  );

  const okRes = await call("/auth/poll", jsonInit("POST", { code }));
  const ok = await okRes.json();
  assert.equal(ok.status, "ok");
  assert.match(ok.token, /^[0-9a-f]{64}$/);
  assert.deepEqual(ok.user, { id: "111", username: "alice", avatar: "abc123" });

  const again = await call("/auth/poll", jsonInit("POST", { code }));
  assert.equal(again.status, 410);
});

test("callback with wrong state is rejected (state mismatch)", async () => {
  const { call } = makeServer();
  const { code } = await (await call("/auth/code", { method: "POST" })).json();
  await call(`/auth/start?code=${code}`);
  const res = await call(`/auth/discord/callback?code=dc&state=${"f".repeat(64)}`);
  assert.equal(res.status, 400);
  assert.match(res.headers.get("Content-Type"), /text\/html/);
  assert.match(await res.text(), /Sign-in failed/);
  // Login is still pending, not completed by the bad callback.
  const poll = await (await call("/auth/poll", jsonInit("POST", { code }))).json();
  assert.deepEqual(poll, { status: "pending" });
});

test("expired login code: poll and start both 410", async () => {
  const { call, clock } = makeServer();
  const { code } = await (await call("/auth/code", { method: "POST" })).json();
  clock.t += 601;
  assert.equal((await call("/auth/poll", jsonInit("POST", { code }))).status, 410);
  assert.equal((await call(`/auth/start?code=${code}`)).status, 410);
});

test("poll with unknown code is 410", async () => {
  const { call } = makeServer();
  const res = await call("/auth/poll", jsonInit("POST", { code: "0".repeat(64) }));
  assert.equal(res.status, 410);
});

test("401 without / with bad Bearer token", async () => {
  const { call } = makeServer();
  assert.equal((await call("/api/me")).status, 401);
  assert.equal(
    (await call("/api/me", { headers: { Authorization: "Bearer nope" } })).status,
    401,
  );
  assert.equal((await call("/api/projects")).status, 401);
  assert.equal((await call("/auth/logout", { method: "POST" })).status, 401);
});

test("GET /api/me returns the Discord user", async () => {
  const { call } = makeServer();
  const { token } = await login(call);
  const res = await call("/api/me", { headers: { Authorization: `Bearer ${token}` } });
  assert.equal(res.status, 200);
  assert.deepEqual(await res.json(), { id: "111", username: "alice", avatar: "abc123" });
});

test("logout revokes the session", async () => {
  const { call } = makeServer();
  const { token } = await login(call);
  const auth = { headers: { Authorization: `Bearer ${token}` } };
  assert.equal((await call("/api/me", auth)).status, 200);
  assert.equal((await call("/auth/logout", { method: "POST", ...auth })).status, 200);
  assert.equal((await call("/api/me", auth)).status, 401);
});

test("expired session (30 days) is 401", async () => {
  const { call, clock } = makeServer();
  const { token } = await login(call);
  clock.t += 30 * 24 * 60 * 60 + 1;
  const res = await call("/api/me", { headers: { Authorization: `Bearer ${token}` } });
  assert.equal(res.status, 401);
});

test("Discord token exchange failure is 502 and login stays pending", async () => {
  const { call, discord } = makeServer();
  discord.failToken = true;
  const { code } = await (await call("/auth/code", { method: "POST" })).json();
  const start = await call(`/auth/start?code=${code}`);
  const state = new URL(start.headers.get("Location")).searchParams.get("state");
  const res = await call(`/auth/discord/callback?code=dc&state=${state}`);
  assert.equal(res.status, 502);
  assert.match(await res.text(), /Sign-in failed/);
  const poll = await (await call("/auth/poll", jsonInit("POST", { code }))).json();
  assert.deepEqual(poll, { status: "pending" });
});

test("Discord fetch throwing is a readable 502 page, not internal_error", async () => {
  const { call, env } = makeServer();
  env.__fetch = async () => { throw new TypeError("Illegal invocation"); };
  const { code } = await (await call("/auth/code", { method: "POST" })).json();
  const start = await call(`/auth/start?code=${code}`);
  const state = new URL(start.headers.get("Location")).searchParams.get("state");
  const res = await call(`/auth/discord/callback?code=dc&state=${state}`);
  assert.equal(res.status, 502);
  assert.match(await res.text(), /Sign-in failed/);
});
