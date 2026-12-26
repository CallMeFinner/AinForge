import { createHandler } from "../src/handler.js";
import { createMemoryStore } from "../src/store-memory.js";

export const BASE = "https://ainforge.kaizenkurosakiyt.workers.dev";

// Builds a handler + env with an in-memory store, a controllable clock,
// and a mocked Discord (token exchange + /users/@me). `discord.user` can
// be swapped between logins to act as different Discord users.
export function makeServer() {
  const clock = { t: 1_700_000_000 };
  const discord = {
    user: { id: "111", username: "alice", avatar: "abc123" },
    tokenRequests: [],
    meRequests: [],
    failToken: false,
  };
  const fetchMock = async (url, init = {}) => {
    if (url === "https://discord.com/api/oauth2/token") {
      discord.tokenRequests.push(init);
      if (discord.failToken) return new Response("nope", { status: 400 });
      return Response.json({ access_token: "discord-access-token", token_type: "Bearer" });
    }
    if (url === "https://discord.com/api/users/@me") {
      discord.meRequests.push(init);
      return Response.json(discord.user);
    }
    throw new Error(`unexpected fetch: ${url}`);
  };
  const env = {
    __store: createMemoryStore(),
    __fetch: fetchMock,
    __now: () => clock.t,
    DISCORD_CLIENT_ID: "1017696251510272060",
    DISCORD_CLIENT_SECRET: "test-only-value",
    REDIRECT_URI: `${BASE}/auth/discord/callback`,
  };
  const handle = createHandler();
  const call = (path, init = {}) => handle(new Request(`${BASE}${path}`, init), env);
  return { call, env, clock, discord };
}

export function jsonInit(method, body, token) {
  return {
    method,
    headers: {
      "Content-Type": "application/json",
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
    },
    body: body === undefined ? undefined : JSON.stringify(body),
  };
}

// Runs the full login flow and returns { token, user, code }.
export async function login(call) {
  const codeRes = await call("/auth/code", { method: "POST" });
  const { code, user_code, login_url } = await codeRes.json();

  const startRes = await call(new URL(login_url).pathname + new URL(login_url).search);
  const authorize = new URL(startRes.headers.get("Location"));
  const state = authorize.searchParams.get("state");

  const callbackRes = await call(
    `/auth/discord/callback?code=discord-code&state=${state}`,
  );
  if (callbackRes.status !== 200) {
    throw new Error(`callback failed: ${callbackRes.status}`);
  }
  const confirmRes = await confirm(call, await callbackRes.text(), user_code);
  if (confirmRes.status !== 200) throw new Error(`confirm failed: ${confirmRes.status}`);
  const pollRes = await call("/auth/poll", jsonInit("POST", { code }));
  const poll = await pollRes.json();
  if (poll.status !== "ok") throw new Error(`poll failed: ${JSON.stringify(poll)}`);
  return { token: poll.token, user: poll.user, code, authorize };
}

export const projectData = (label = "v1") =>
  JSON.stringify({ format: "ainforge/1", label });

export function confirm(call, pageHtml, userCode) {
  const token = pageHtml.match(/name="token" value="([0-9a-f]{64})"/)[1];
  return call("/auth/confirm", {
    method: "POST",
    headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body: new URLSearchParams({ token, user_code: userCode }).toString(),
  });
}
