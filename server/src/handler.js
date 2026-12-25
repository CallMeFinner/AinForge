// AinForge server handler (Cloudflare Worker, plain JS ESM, no deps).
//
// Auth flow: the native app asks for a one-time login code, opens
// login_url in the browser, the user approves on Discord (identify scope
// only), and the app polls with the code to receive a session token once.
// The Discord client secret never leaves this server (env only).
//
// Test seams: env.__store overrides the D1 store, env.__fetch overrides
// outbound fetch (Discord), env.__now overrides the clock (epoch seconds).

import { createD1Store } from "./store-d1.js";

const LOGIN_TTL_SECONDS = 600; // 10 minutes
const SESSION_TTL_SECONDS = 30 * 24 * 60 * 60; // 30 days
const MAX_PROJECTS_PER_USER = 50;
const MAX_DATA_BYTES = 1024 * 1024; // 1 MiB
const MAX_NAME_CHARS = 80;

const DISCORD_AUTHORIZE_URL = "https://discord.com/oauth2/authorize";
const DISCORD_TOKEN_URL = "https://discord.com/api/oauth2/token";
const DISCORD_ME_URL = "https://discord.com/api/users/@me";

// Public values (also set as vars in wrangler.toml). The client secret is
// NOT here and must only come from env.DISCORD_CLIENT_SECRET.
const DEFAULT_CLIENT_ID = "1017696251510272060";
const DEFAULT_REDIRECT_URI =
  "https://ainforge.kaizenkurosakiyt.workers.dev/auth/discord/callback";

export function createHandler(options = {}) {
  return async function handle(request, env = {}) {
    const store = env.__store ?? options.store ?? createD1Store(env.DB);
    // Wrap, never pass bare globalThis.fetch around: an unbound fetch
    // can throw "Illegal invocation" in the Workers runtime.
    const fetchFn = env.__fetch ?? options.fetchFn ?? ((url, init) => globalThis.fetch(url, init));
    const now = () =>
      env.__now ? env.__now() : options.now ? options.now() : Math.floor(Date.now() / 1000);
    const ctx = { request, env, store, fetchFn, now, url: new URL(request.url) };

    try {
      return await route(ctx);
    } catch (err) {
      // Never leak internals (or secrets) to the client.
      console.error("unhandled error", err?.message ?? err);
      return json({ error: "internal_error" }, 500);
    }
  };
}

async function route(ctx) {
  const { pathname } = ctx.url;
  const method = ctx.request.method;

  if (pathname === "/auth/code" && method === "POST") return authCode(ctx);
  if (pathname === "/auth/start" && method === "GET") return authStart(ctx);
  if (pathname === "/auth/discord/callback" && method === "GET") return authCallback(ctx);
  if (pathname === "/auth/poll" && method === "POST") return authPoll(ctx);
  if (pathname === "/auth/logout" && method === "POST") return authLogout(ctx);
  if (pathname === "/api/me" && method === "GET") return apiMe(ctx);

  if (pathname === "/api/projects") {
    if (method === "GET") return listProjects(ctx);
    if (method === "POST") return createProject(ctx);
    return json({ error: "method_not_allowed" }, 405);
  }
  const projectMatch = pathname.match(/^\/api\/projects\/([^/]+)$/);
  if (projectMatch) {
    const id = decodeURIComponent(projectMatch[1]);
    if (method === "GET") return getProject(ctx, id);
    if (method === "PUT") return updateProject(ctx, id);
    if (method === "DELETE") return deleteProject(ctx, id);
    return json({ error: "method_not_allowed" }, 405);
  }
  const versionsMatch = pathname.match(/^\/api\/projects\/([^/]+)\/versions$/);
  if (versionsMatch && method === "GET") {
    return listVersions(ctx, decodeURIComponent(versionsMatch[1]));
  }
  const restoreMatch = pathname.match(/^\/api\/projects\/([^/]+)\/restore$/);
  if (restoreMatch && method === "POST") {
    return restoreProject(ctx, decodeURIComponent(restoreMatch[1]));
  }

  return json({ error: "not_found" }, 404);
}

// ---------------------------------------------------------------- auth ---

async function authCode(ctx) {
  const code = randomHex(32); // 64 hex chars
  const t = ctx.now();
  await ctx.store.createLogin({
    code_hash: await sha256Hex(code),
    expires_at: t + LOGIN_TTL_SECONDS,
    created_at: t,
  });
  return json({
    code,
    login_url: `${ctx.url.origin}/auth/start?code=${code}`,
    expires_in: LOGIN_TTL_SECONDS,
  });
}

async function authStart(ctx) {
  const code = ctx.url.searchParams.get("code");
  if (!code) return json({ error: "missing_code" }, 400);

  const codeHash = await sha256Hex(code);
  const login = await ctx.store.getLoginByCodeHash(codeHash);
  if (!login || login.status !== "pending" || login.expires_at <= ctx.now()) {
    return json({ error: "expired_or_unknown" }, 410);
  }

  // CSRF state, stored hashed on the login row. PKCE is not used: this is
  // a confidential client (the secret stays server-side), and the
  // researched Discord OAuth2 flow for this setup is state-based.
  const state = randomHex(32);
  const ok = await ctx.store.setLoginState(codeHash, await sha256Hex(state));
  if (!ok) return json({ error: "expired_or_unknown" }, 410);

  const params = new URLSearchParams({
    client_id: ctx.env.DISCORD_CLIENT_ID ?? DEFAULT_CLIENT_ID,
    redirect_uri: ctx.env.REDIRECT_URI ?? DEFAULT_REDIRECT_URI,
    response_type: "code",
    scope: "identify", // /users/@me without email; nothing more
    state,
  });
  return new Response(null, {
    status: 302,
    headers: { Location: `${DISCORD_AUTHORIZE_URL}?${params}`, "Cache-Control": "no-store" },
  });
}

async function authCallback(ctx) {
  // Browser-facing route: failures are a readable page, not raw JSON.
  const discordCode = ctx.url.searchParams.get("code");
  const state = ctx.url.searchParams.get("state");
  if (!discordCode || !state) return signInFailed(400);
  if (!ctx.env.DISCORD_CLIENT_SECRET) return signInFailed(500);

  const login = await ctx.store.getLoginByStateHash(await sha256Hex(state));
  if (!login || login.status !== "pending") return signInFailed(400);
  if (login.expires_at <= ctx.now()) {
    await ctx.store.deleteLogin(login.code_hash);
    return signInFailed(410);
  }

  // Exchange the code server-side; the secret goes only to Discord.
  // Discord requires a User-Agent; without one its edge answers
  // 403 (error 1010). Body as a plain string for runtime safety.
  const discordHeaders = {
    "User-Agent": "AinForge (https://ainforge.kaizenkurosakiyt.workers.dev, 1.0)",
  };
  let tokenRes;
  try {
    tokenRes = await ctx.fetchFn(DISCORD_TOKEN_URL, {
      method: "POST",
      headers: { ...discordHeaders, "Content-Type": "application/x-www-form-urlencoded" },
      body: new URLSearchParams({
        client_id: ctx.env.DISCORD_CLIENT_ID ?? DEFAULT_CLIENT_ID,
        client_secret: ctx.env.DISCORD_CLIENT_SECRET,
        code: discordCode,
        grant_type: "authorization_code",
        redirect_uri: ctx.env.REDIRECT_URI ?? DEFAULT_REDIRECT_URI,
      }).toString(),
    });
  } catch (err) {
    console.error("discord token fetch failed", err?.message ?? err);
    return signInFailed(502);
  }
  if (!tokenRes.ok) {
    console.error("discord token exchange status", tokenRes.status);
    return signInFailed(502);
  }
  const tokenBody = await tokenRes.json().catch(() => null);
  if (!tokenBody?.access_token) return signInFailed(502);

  let meRes;
  try {
    meRes = await ctx.fetchFn(DISCORD_ME_URL, {
      headers: { ...discordHeaders, Authorization: `Bearer ${tokenBody.access_token}` },
    });
  } catch (err) {
    console.error("discord user fetch failed", err?.message ?? err);
    return signInFailed(502);
  }
  if (!meRes.ok) return signInFailed(502);
  const me = await meRes.json().catch(() => null);
  if (!me || typeof me.id !== "string" || typeof me.username !== "string") {
    return signInFailed(502);
  }
  const user = { id: me.id, username: me.username, avatar: me.avatar ?? null };

  const t = ctx.now();
  const sessionToken = randomHex(32);
  const tokenHash = await sha256Hex(sessionToken);
  await ctx.store.createSession({
    token_hash: tokenHash,
    user_id: user.id,
    username: user.username,
    avatar: user.avatar,
    expires_at: t + SESSION_TTL_SECONDS,
    created_at: t,
  });
  // The plaintext token sits on the login row only until the app polls
  // once; the session itself is stored hashed. Consuming clears it.
  const completed = await ctx.store.completeLogin(login.code_hash, {
    session_token: sessionToken,
    user_id: user.id,
    username: user.username,
    avatar: user.avatar,
  });
  if (!completed) {
    await ctx.store.deleteSession(tokenHash);
    return signInFailed(410);
  }

  return new Response(SIGNED_IN_HTML, {
    status: 200,
    headers: {
      "Content-Type": "text/html; charset=utf-8",
      "Cache-Control": "no-store",
      "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'",
      "X-Content-Type-Options": "nosniff",
    },
  });
}

async function authPoll(ctx) {
  const body = await readJson(ctx.request);
  if (!body || typeof body.code !== "string" || !body.code) {
    return json({ error: "missing_code" }, 400);
  }
  const codeHash = await sha256Hex(body.code);
  const login = await ctx.store.getLoginByCodeHash(codeHash);
  if (!login || login.status === "consumed") {
    return json({ error: "expired_or_unknown" }, 410);
  }
  if (login.expires_at <= ctx.now()) {
    await ctx.store.deleteLogin(codeHash);
    return json({ error: "expired_or_unknown" }, 410);
  }
  if (login.status === "pending") return json({ status: "pending" });

  const consumed = await ctx.store.consumeLogin(codeHash);
  if (!consumed) return json({ error: "expired_or_unknown" }, 410);
  return json({
    status: "ok",
    token: consumed.session_token,
    user: { id: consumed.user_id, username: consumed.username, avatar: consumed.avatar ?? null },
  });
}

async function authLogout(ctx) {
  const session = await requireSession(ctx);
  if (!session) return json({ error: "unauthorized" }, 401);
  await ctx.store.deleteSession(session.token_hash);
  return json({ ok: true });
}

async function apiMe(ctx) {
  const session = await requireSession(ctx);
  if (!session) return json({ error: "unauthorized" }, 401);
  return json({ id: session.user_id, username: session.username, avatar: session.avatar ?? null });
}

async function requireSession(ctx) {
  const header = ctx.request.headers.get("Authorization") ?? "";
  const match = header.match(/^Bearer\s+(.+)$/i);
  if (!match) return null;
  const tokenHash = await sha256Hex(match[1].trim());
  const session = await ctx.store.getSession(tokenHash);
  if (!session) return null;
  if (session.expires_at <= ctx.now()) {
    await ctx.store.deleteSession(tokenHash);
    return null;
  }
  return session;
}

// ------------------------------------------------------------ projects ---

async function listProjects(ctx) {
  const session = await requireSession(ctx);
  if (!session) return json({ error: "unauthorized" }, 401);
  const rows = await ctx.store.listProjects(session.user_id);
  return json(rows.map(projectSummary));
}

async function createProject(ctx) {
  const session = await requireSession(ctx);
  if (!session) return json({ error: "unauthorized" }, 401);
  const body = await readJson(ctx.request);
  const valid = validateProjectBody(body);
  if (valid.error) return valid.error;

  if ((await ctx.store.countProjects(session.user_id)) >= MAX_PROJECTS_PER_USER) {
    return json({ error: "quota_exceeded" }, 403);
  }
  const t = ctx.now();
  const row = {
    id: crypto.randomUUID(),
    user_id: session.user_id,
    name: valid.name,
    data: valid.data,
    size: valid.size,
    created_at: t,
    updated_at: t,
  };
  const version = await ctx.store.createProject(row);
  return json({ ...projectSummary(row), version }, 201);
}

async function getProject(ctx, id) {
  const session = await requireSession(ctx);
  if (!session) return json({ error: "unauthorized" }, 401);
  const row = await ctx.store.getProject(session.user_id, id);
  if (!row) return json({ error: "not_found" }, 404);
  return json({
    id: row.id, name: row.name, data: row.data,
    size: row.size, updated_at: row.updated_at, version: row.current_version,
  });
}

async function updateProject(ctx, id) {
  const session = await requireSession(ctx);
  if (!session) return json({ error: "unauthorized" }, 401);
  const body = await readJson(ctx.request);
  const valid = validateProjectBody(body);
  if (valid.error) return valid.error;

  const t = ctx.now();
  const version = await ctx.store.updateProject(session.user_id, id, {
    name: valid.name, data: valid.data, size: valid.size, updated_at: t,
  });
  if (version === null) return json({ error: "not_found" }, 404);
  return json({ id, name: valid.name, size: valid.size, updated_at: t, version });
}

async function deleteProject(ctx, id) {
  const session = await requireSession(ctx);
  if (!session) return json({ error: "unauthorized" }, 401);
  const ok = await ctx.store.deleteProject(session.user_id, id);
  if (!ok) return json({ error: "not_found" }, 404);
  return json({ ok: true });
}

async function listVersions(ctx, id) {
  const session = await requireSession(ctx);
  if (!session) return json({ error: "unauthorized" }, 401);
  const rows = await ctx.store.listVersions(session.user_id, id);
  if (rows === null) return json({ error: "not_found" }, 404);
  return json(rows.map((v) => ({
    version: v.version, updated_at: v.created_at, size: v.size,
  })));
}

async function restoreProject(ctx, id) {
  const session = await requireSession(ctx);
  if (!session) return json({ error: "unauthorized" }, 401);
  const body = await readJson(ctx.request);
  if (!body || !Number.isInteger(body.version) || body.version < 1) {
    return json({ error: "invalid_version" }, 400);
  }
  const target = await ctx.store.getVersion(session.user_id, id, body.version);
  if (!target) return json({ error: "not_found" }, 404);

  const t = ctx.now();
  const version = await ctx.store.updateProject(session.user_id, id, {
    name: target.name, data: target.data, size: target.size, updated_at: t,
  });
  if (version === null) return json({ error: "not_found" }, 404);
  return json({
    id, name: target.name, data: target.data,
    size: target.size, updated_at: t, version,
  });
}

function projectSummary(row) {
  return { id: row.id, name: row.name, size: row.size, updated_at: row.updated_at };
}

function validateProjectBody(body) {
  if (!body || typeof body.name !== "string" || typeof body.data !== "string") {
    return { error: json({ error: "invalid_body" }, 400) };
  }
  const name = body.name.trim();
  if (name.length < 1 || name.length > MAX_NAME_CHARS) {
    return { error: json({ error: "invalid_name" }, 400) };
  }
  const size = new TextEncoder().encode(body.data).length;
  if (size > MAX_DATA_BYTES) {
    return { error: json({ error: "data_too_large" }, 413) };
  }
  if (!body.data.trimStart().startsWith("{")) {
    return { error: json({ error: "invalid_data" }, 400) };
  }
  let parsed;
  try {
    parsed = JSON.parse(body.data);
  } catch {
    return { error: json({ error: "invalid_data" }, 400) };
  }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    return { error: json({ error: "invalid_data" }, 400) };
  }
  // If the payload declares a format, it must be a non-empty string.
  if ("format" in parsed && (typeof parsed.format !== "string" || !parsed.format)) {
    return { error: json({ error: "invalid_format" }, 400) };
  }
  return { name, data: body.data, size };
}

// -------------------------------------------------------------- helpers ---

function json(body, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json", "Cache-Control": "no-store" },
  });
}

async function readJson(request) {
  try {
    return await request.json();
  } catch {
    return null;
  }
}

function randomHex(bytes) {
  const buf = new Uint8Array(bytes);
  crypto.getRandomValues(buf);
  return [...buf].map((b) => b.toString(16).padStart(2, "0")).join("");
}

async function sha256Hex(text) {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

function signInFailed(status) {
  return new Response(SIGN_IN_FAILED_HTML, {
    status,
    headers: {
      "Content-Type": "text/html; charset=utf-8",
      "Cache-Control": "no-store",
      "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'",
      "X-Content-Type-Options": "nosniff",
    },
  });
}

const SIGN_IN_FAILED_HTML = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AinForge</title>
<style>
  body { margin: 0; min-height: 100vh; display: grid; place-items: center;
         background: #0a0a0a; color: #e5e5e5;
         font-family: system-ui, sans-serif; text-align: center; }
  main { padding: 2rem; }
  h1 { font-size: 1.4rem; font-weight: 600; margin: 0 0 .5rem; }
  p { color: #a3a3a3; margin: 0; }
</style>
</head>
<body>
<main>
  <h1>Sign-in failed</h1>
  <p>Go back to AinForge and try signing in again.</p>
</main>
</body>
</html>
`;

const SIGNED_IN_HTML = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AinForge</title>
<style>
  body { margin: 0; min-height: 100vh; display: grid; place-items: center;
         background: #0a0a0a; color: #e5e5e5;
         font-family: system-ui, sans-serif; text-align: center; }
  main { padding: 2rem; }
  h1 { font-size: 1.4rem; font-weight: 600; margin: 0 0 .5rem; }
  p { color: #a3a3a3; margin: 0; }
</style>
</head>
<body>
<main>
  <h1>Signed in</h1>
  <p>Return to AinForge to continue. You can close this tab.</p>
</main>
</body>
</html>
`;
