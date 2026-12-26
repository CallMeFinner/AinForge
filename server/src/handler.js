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

// Gallery caps. Thumbnail/payload are base64 TEXT in D1; the decoded caps
// keep one row at ~1.05 MB of text, under D1's 2,000,000-byte row limit.
const MAX_GALLERY_ITEMS_PER_USER = 20;
const MAX_THUMBNAIL_BYTES = 256 * 1024; // 256 KiB decoded PNG
const MAX_PAYLOAD_BYTES = 512 * 1024; // 512 KiB decoded .aforge JSON / GLB
const MAX_TITLE_CHARS = 80;
const MAX_DESCRIPTION_CHARS = 500;
const MAX_REASON_CHARS = 500;
const MAX_PUBLISHES_PER_DAY = 5; // rolling 24 h, counted from item rows
const MAX_LOGIN_CODES_PER_IP = 20; // per LOGIN_TTL window
const MAX_CONFIRM_ATTEMPTS = 5;
// No 0/O, 1/I/L: the code is typed by hand.
const USER_CODE_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789";
// Largest request body read into memory. JSON escaping can roughly
// double a 1 MiB project, so this leaves generous headroom.
const MAX_BODY_BYTES = 8 * 1024 * 1024;
const MAX_FORM_BYTES = 4 * 1024;
const MAX_REPORTS_PER_DAY = 10; // rolling 24 h, counted from report rows
const DAY_SECONDS = 24 * 60 * 60;
const DEFAULT_PAGE_LIMIT = 20;
const MAX_PAGE_LIMIT = 50;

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
      // Malformed percent-escapes in a path are a client error.
      if (err instanceof URIError) return json({ error: "invalid_path" }, 400);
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
  if (pathname === "/auth/confirm" && method === "POST") return authConfirm(ctx);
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

  if (pathname === "/api/gallery") {
    if (method === "GET") return listGallery(ctx);
    if (method === "POST") return publishGalleryItem(ctx);
    return json({ error: "method_not_allowed" }, 405);
  }
  const galleryMatch = pathname.match(/^\/api\/gallery\/([^/]+)$/);
  if (galleryMatch) {
    const id = decodeURIComponent(galleryMatch[1]);
    if (method === "GET") return getGalleryItem(ctx, id);
    if (method === "DELETE") return deleteGalleryItem(ctx, id);
    return json({ error: "method_not_allowed" }, 405);
  }
  const downloadMatch = pathname.match(/^\/api\/gallery\/([^/]+)\/download$/);
  if (downloadMatch && method === "GET") {
    return downloadGalleryItem(ctx, decodeURIComponent(downloadMatch[1]));
  }
  const likeMatch = pathname.match(/^\/api\/gallery\/([^/]+)\/like$/);
  if (likeMatch) {
    const id = decodeURIComponent(likeMatch[1]);
    if (method === "POST") return setLike(ctx, id, true);
    if (method === "DELETE") return setLike(ctx, id, false);
    return json({ error: "method_not_allowed" }, 405);
  }
  const reportMatch = pathname.match(/^\/api\/gallery\/([^/]+)\/report$/);
  if (reportMatch && method === "POST") {
    return reportGalleryItem(ctx, decodeURIComponent(reportMatch[1]));
  }
  const followMatch = pathname.match(/^\/api\/users\/([^/]+)\/follow$/);
  if (followMatch) {
    const id = decodeURIComponent(followMatch[1]);
    if (method === "POST") return setFollow(ctx, id, true);
    if (method === "DELETE") return setFollow(ctx, id, false);
    return json({ error: "method_not_allowed" }, 405);
  }
  const blockMatch = pathname.match(/^\/api\/users\/([^/]+)\/block$/);
  if (blockMatch) {
    const id = decodeURIComponent(blockMatch[1]);
    if (method === "POST") return setBlock(ctx, id, true);
    if (method === "DELETE") return setBlock(ctx, id, false);
    return json({ error: "method_not_allowed" }, 405);
  }
  if (pathname === "/api/admin/reports" && method === "GET") {
    return listReports(ctx);
  }
  const adminItemMatch = pathname.match(/^\/api\/admin\/gallery\/([^/]+)\/(hide|unhide|remove)$/);
  if (adminItemMatch && method === "POST") {
    return moderateGalleryItem(
      ctx,
      decodeURIComponent(adminItemMatch[1]),
      adminItemMatch[2],
    );
  }
  const dismissMatch = pathname.match(/^\/api\/admin\/reports\/([^/]+)\/dismiss$/);
  if (dismissMatch && method === "POST") {
    return dismissReport(ctx, decodeURIComponent(dismissMatch[1]));
  }

  return json({ error: "not_found" }, 404);
}

// ---------------------------------------------------------------- auth ---

async function authCode(ctx) {
  const code = randomHex(32); // 64 hex chars
  const t = ctx.now();
  await ctx.store.purgeExpired(t);
  const ip = ctx.request.headers.get("CF-Connecting-IP");
  const ipHash = ip ? await sha256Hex(ip) : null;
  if (ipHash &&
      (await ctx.store.countLoginsByIpSince(ipHash, t - LOGIN_TTL_SECONDS)) >= MAX_LOGIN_CODES_PER_IP) {
    return json({ error: "rate_limited" }, 429);
  }
  // Shown only inside the app that asked. The browser page must get it
  // back before the sign-in completes, so a forwarded link is not enough.
  const userCode = randomUserCode();
  const created = await ctx.store.createLogin({
    user_code_hash: await sha256Hex(userCode),
    ip_hash: ipHash,
    code_hash: await sha256Hex(code),
    expires_at: t + LOGIN_TTL_SECONDS,
    created_at: t,
  }, { maxPerIp: MAX_LOGIN_CODES_PER_IP, since: t - LOGIN_TTL_SECONDS });
  if (!created) return json({ error: "rate_limited" }, 429);
  return json({
    code,
    user_code: userCode,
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
  // Identity is only parked on the login row here. No session exists
  // until this same browser submits the code shown in the app.
  // The Discord round trips take time, so check expiry again.
  if (login.expires_at <= ctx.now()) {
    await ctx.store.deleteLogin(login.code_hash);
    return signInFailed(410);
  }
  const confirmToken = randomHex(32);
  // Only the first callback for this state wins.
  const stored = await ctx.store.setPendingIdentity(login.code_hash, login.state_hash, await sha256Hex(confirmToken), {
    user_id: me.id,
    username: me.username,
    avatar: me.avatar ?? null,
  });
  if (!stored) return signInFailed(410);
  return htmlPage(confirmHtml(confirmToken, false), 200);
}

async function authConfirm(ctx) {
  const raw = await readText(ctx.request, MAX_FORM_BYTES);
  if (raw === null) return signInFailed(413);
  const form = new URLSearchParams(raw);
  const token = form.get("token") ?? "";
  const typed = (form.get("user_code") ?? "").toUpperCase().replace(/[^A-Z0-9]/g, "");
  if (!token) return signInFailed(400);
  const login = await ctx.store.getLoginByConfirmHash(await sha256Hex(token));
  if (!login || login.status !== "pending") return signInFailed(400);
  if (login.expires_at <= ctx.now()) {
    await ctx.store.deleteLogin(login.code_hash);
    return signInFailed(410);
  }
  // Count first, so parallel guesses cannot get extra tries.
  const attempts = await ctx.store.addConfirmAttempt(login.code_hash);
  if (attempts > MAX_CONFIRM_ATTEMPTS) {
    await ctx.store.deleteLogin(login.code_hash);
    return signInFailed(410);
  }
  if ((await sha256Hex(typed)) !== login.user_code_hash) {
    return htmlPage(confirmHtml(token, true), 400);
  }

  const t = ctx.now();
  const sessionToken = randomHex(32);
  const tokenHash = await sha256Hex(sessionToken);
  await ctx.store.createSession({
    token_hash: tokenHash,
    user_id: login.user_id,
    username: login.username,
    avatar: login.avatar ?? null,
    expires_at: t + SESSION_TTL_SECONDS,
    created_at: t,
  });
  // The plaintext token sits on the login row only until the app polls
  // once; the session itself is stored hashed. Consuming clears it.
  const completed = await ctx.store.completeLogin(login.code_hash, login.confirm_hash, sessionToken);
  if (!completed) {
    await ctx.store.deleteSession(tokenHash);
    return signInFailed(410);
  }
  return htmlPage(SIGNED_IN_HTML, 200);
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
  const version = await ctx.store.createProject(row, MAX_PROJECTS_PER_USER);
  if (version === null) return json({ error: "quota_exceeded" }, 403);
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

  // Optional so older app builds keep working.
  const base = body.base_version ?? null;
  if (base !== null && (!Number.isInteger(base) || base < 1)) {
    return json({ error: "invalid_version" }, 400);
  }
  const t = ctx.now();
  const version = await ctx.store.updateProject(session.user_id, id, {
    name: valid.name, data: valid.data, size: valid.size, updated_at: t,
  }, base);
  if (version === null) return json({ error: "not_found" }, 404);
  if (version === "conflict") return json({ error: "version_conflict" }, 409);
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
  if (version === "conflict") return json({ error: "version_conflict" }, 409);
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

// -------------------------------------------------------------- gallery ---
//
// Public model gallery. Reads are public; an optional Bearer token adds
// liked_by_me / following_creator and applies the viewer's blocks.
// Publishing and every social action need a session. There are no direct
// messages; the only public identity is the Discord username/avatar (plus
// the Discord user ID, which follow/block endpoints address).

async function publishGalleryItem(ctx) {
  const session = await requireSession(ctx);
  if (!session) return json({ error: "unauthorized" }, 401);
  const body = await readJson(ctx.request);
  const valid = validateGalleryBody(body);
  if (valid.error) return valid.error;

  if ((await ctx.store.countGalleryItemsByUser(session.user_id)) >= MAX_GALLERY_ITEMS_PER_USER) {
    return json({ error: "quota_exceeded" }, 403);
  }
  const t = ctx.now();
  const recent = await ctx.store.countGalleryItemsSince(session.user_id, t - DAY_SECONDS);
  if (recent >= MAX_PUBLISHES_PER_DAY) {
    return json({ error: "rate_limited" }, 429);
  }
  const row = {
    id: crypto.randomUUID(),
    creator_id: session.user_id,
    creator_username: session.username,
    creator_avatar: session.avatar ?? null,
    title: valid.title,
    description: valid.description,
    thumbnail_png_base64: valid.thumbnail_png_base64,
    thumbnail_size: valid.thumbnail_size,
    payload_format: valid.payload_format,
    payload_base64: valid.payload_base64,
    payload_size: valid.payload_size,
    status: "visible",
    created_at: t,
    updated_at: t,
    like_count: 0,
    liked_by_me: 0,
    following_creator: 0,
  };
  const published = await ctx.store.createGalleryItem(row, {
    maxItems: MAX_GALLERY_ITEMS_PER_USER,
    maxPerDay: MAX_PUBLISHES_PER_DAY,
    since: t - DAY_SECONDS,
  });
  if (!published) return json({ error: "rate_limited" }, 429);
  return json(gallerySummary(row), 201);
}

async function listGallery(ctx) {
  const { session, error } = await optionalSession(ctx);
  if (error) return error;
  const page = parsePagination(ctx.url);
  if (page.error) return page.error;
  const { rows, total } = await ctx.store.listGallery(
    session?.user_id ?? null,
    page.limit,
    page.offset,
  );
  return json({ items: rows.map(gallerySummary), total, limit: page.limit, offset: page.offset });
}

async function getGalleryItem(ctx, id) {
  const { session, error } = await optionalSession(ctx);
  if (error) return error;
  const row = await visibleGalleryItem(ctx, id, session);
  if (!row) return json({ error: "not_found" }, 404);
  return json(gallerySummary(row));
}

async function downloadGalleryItem(ctx, id) {
  const { session, error } = await optionalSession(ctx);
  if (error) return error;
  const row = await visibleGalleryItem(ctx, id, session);
  // Removed items have no payload left, even for the owner/admin.
  if (!row || row.status === "removed") return json({ error: "not_found" }, 404);
  const out = {
    id: row.id,
    format: row.payload_format,
    payload_base64: row.payload_base64,
    payload_size: row.payload_size,
  };
  if (row.payload_format === "aforge") {
    const decoded = decodeBase64(row.payload_base64);
    if (!decoded) return json({ error: "corrupt_payload" }, 500);
    out.payload = new TextDecoder().decode(decoded.bytes);
  }
  return json(out);
}

async function deleteGalleryItem(ctx, id) {
  const session = await requireSession(ctx);
  if (!session) return json({ error: "unauthorized" }, 401);
  const row = await ctx.store.getGalleryItem(id, session.user_id);
  if (!row) return json({ error: "not_found" }, 404);
  if (row.creator_id !== session.user_id) return json({ error: "forbidden" }, 403);
  await ctx.store.deleteGalleryItem(session.user_id, id, ctx.now());
  return json({ ok: true });
}

async function setLike(ctx, id, liked) {
  const session = await requireSession(ctx);
  if (!session) return json({ error: "unauthorized" }, 401);
  const row = await visibleGalleryItem(ctx, id, session, { requireVisible: true });
  if (!row) return json({ error: "not_found" }, 404);
  const likeCount = liked
    ? await ctx.store.addLike(session.user_id, id, ctx.now())
    : await ctx.store.removeLike(session.user_id, id);
  return json({ liked, like_count: likeCount });
}

async function reportGalleryItem(ctx, id) {
  const session = await requireSession(ctx);
  if (!session) return json({ error: "unauthorized" }, 401);
  const body = await readJson(ctx.request);
  const reason = typeof body?.reason === "string" ? body.reason.trim() : "";
  if (reason.length < 1 || reason.length > MAX_REASON_CHARS) {
    return json({ error: "invalid_reason" }, 400);
  }
  const row = await visibleGalleryItem(ctx, id, session, { requireVisible: true });
  if (!row) return json({ error: "not_found" }, 404);
  if (row.creator_id === session.user_id) return json({ error: "own_item" }, 400);
  const t = ctx.now();
  const recent = await ctx.store.countReportsSince(session.user_id, t - DAY_SECONDS);
  if (recent >= MAX_REPORTS_PER_DAY) {
    return json({ error: "rate_limited" }, 429);
  }
  const report = {
    id: crypto.randomUUID(),
    item_id: id,
    reporter_id: session.user_id,
    reporter_username: session.username,
    reason,
    created_at: t,
  };
  const limit = { max: MAX_REPORTS_PER_DAY, since: t - DAY_SECONDS };
  if (!(await ctx.store.createReport(report, limit))) {
    if ((await ctx.store.countReportsSince(session.user_id, limit.since)) >= limit.max) {
      return json({ error: "rate_limited" }, 429);
    }
    return json({ error: "already_reported" }, 409);
  }
  return json({ id: report.id, item_id: id, status: "open" }, 201);
}

async function setFollow(ctx, userId, following) {
  const session = await requireSession(ctx);
  if (!session) return json({ error: "unauthorized" }, 401);
  if (userId === session.user_id) return json({ error: "self_follow" }, 400);
  if (following) {
    if (!(await ctx.store.isKnownUser(userId))) return json({ error: "not_found" }, 404);
    if (await ctx.store.isBlocked(session.user_id, userId)) {
      return json({ error: "blocked" }, 403);
    }
  }
  const followerCount = following
    ? await ctx.store.addFollow(session.user_id, userId, ctx.now())
    : await ctx.store.removeFollow(session.user_id, userId);
  return json({ user_id: userId, following, follower_count: followerCount });
}

async function setBlock(ctx, userId, blocked) {
  const session = await requireSession(ctx);
  if (!session) return json({ error: "unauthorized" }, 401);
  if (userId === session.user_id) return json({ error: "self_block" }, 400);
  if (blocked) {
    if (!(await ctx.store.isKnownUser(userId))) return json({ error: "not_found" }, 404);
    await ctx.store.addBlock(session.user_id, userId, ctx.now());
  } else {
    await ctx.store.removeBlock(session.user_id, userId);
  }
  return json({ user_id: userId, blocked });
}

// ----------------------------------------------------------- moderation ---

async function listReports(ctx) {
  const { error } = await requireAdmin(ctx);
  if (error) return error;
  const page = parsePagination(ctx.url);
  if (page.error) return page.error;
  const { rows, total } = await ctx.store.listOpenReports(page.limit, page.offset);
  return json({
    reports: rows.map((r) => ({
      id: r.id,
      item_id: r.item_id,
      item_title: r.item_title,
      item_status: r.item_status,
      creator: { id: r.creator_id, username: r.creator_username },
      reporter: { id: r.reporter_id, username: r.reporter_username },
      reason: r.reason,
      status: r.status,
      created_at: r.created_at,
    })),
    total,
    limit: page.limit,
    offset: page.offset,
  });
}

async function moderateGalleryItem(ctx, id, action) {
  const { error } = await requireAdmin(ctx);
  if (error) return error;
  const row = await ctx.store.getGalleryItem(id, null);
  if (!row) return json({ error: "not_found" }, 404);
  if (action !== "remove" && row.status === "removed") {
    // Removal cleared the payload; there is nothing left to hide/unhide.
    return json({ error: "already_removed" }, 409);
  }
  const status = action === "hide" ? "hidden" : action === "unhide" ? "visible" : "removed";
  await ctx.store.setGalleryItemStatus(id, status, ctx.now());
  return json({ id, status });
}

async function dismissReport(ctx, id) {
  const { error } = await requireAdmin(ctx);
  if (error) return error;
  if (!(await ctx.store.dismissReport(id))) return json({ error: "not_found" }, 404);
  const report = await ctx.store.getReport(id);
  if (!report) return json({ error: "not_found" }, 404);
  return json({ ok: true, id, status: report.status });
}

async function requireAdmin(ctx) {
  const session = await requireSession(ctx);
  if (!session) return { error: json({ error: "unauthorized" }, 401) };
  // ADMIN_DISCORD_ID is config (wrangler var), not a secret. Until kaizen
  // replaces the placeholder with his Discord user ID, nobody is admin.
  if (!ctx.env.ADMIN_DISCORD_ID || ctx.env.ADMIN_DISCORD_ID !== session.user_id) {
    return { error: json({ error: "forbidden" }, 403) };
  }
  return { session };
}

function isAdmin(ctx, session) {
  return !!session && !!ctx.env.ADMIN_DISCORD_ID &&
    ctx.env.ADMIN_DISCORD_ID === session.user_id;
}

// Public reads work signed out; a present-but-invalid token is a 401 so
// the app notices an expired session instead of silently going anonymous.
async function optionalSession(ctx) {
  if (!ctx.request.headers.get("Authorization")) return { session: null };
  const session = await requireSession(ctx);
  if (!session) return { error: json({ error: "unauthorized" }, 401) };
  return { session };
}

// The item as this viewer may see it, or null. Hidden/removed items are
// visible only to their owner and the admin; a blocked creator's items
// are invisible to the blocker. requireVisible also hides hidden items
// from the owner (like/report only act on public items).
async function visibleGalleryItem(ctx, id, session, { requireVisible = false } = {}) {
  const row = await ctx.store.getGalleryItem(id, session?.user_id ?? null);
  if (!row) return null;
  if (row.status !== "visible") {
    if (requireVisible) return null;
    const owner = session && row.creator_id === session.user_id;
    if (!owner && !isAdmin(ctx, session)) return null;
  }
  if (
    session &&
    row.creator_id !== session.user_id &&
    (await ctx.store.isBlocked(session.user_id, row.creator_id))
  ) {
    return null;
  }
  return row;
}

function gallerySummary(row) {
  return {
    id: row.id,
    title: row.title,
    description: row.description,
    thumbnail_png_base64: row.thumbnail_png_base64,
    thumbnail_size: row.thumbnail_size,
    format: row.payload_format,
    payload_size: row.payload_size,
    status: row.status,
    creator: {
      id: row.creator_id,
      username: row.creator_username,
      avatar: row.creator_avatar ?? null,
    },
    like_count: row.like_count ?? 0,
    liked_by_me: !!row.liked_by_me,
    following_creator: !!row.following_creator,
    created_at: row.created_at,
    updated_at: row.updated_at,
  };
}

function parsePagination(url) {
  const rawLimit = url.searchParams.get("limit");
  const rawOffset = url.searchParams.get("offset");
  if (rawLimit !== null && !/^\d+$/.test(rawLimit)) {
    return { error: json({ error: "invalid_pagination" }, 400) };
  }
  if (rawOffset !== null && !/^\d+$/.test(rawOffset)) {
    return { error: json({ error: "invalid_pagination" }, 400) };
  }
  const limit = rawLimit === null ? DEFAULT_PAGE_LIMIT : Number(rawLimit);
  const offset = rawOffset === null ? 0 : Number(rawOffset);
  if (limit < 1 || !Number.isSafeInteger(limit) || !Number.isSafeInteger(offset)) {
    return { error: json({ error: "invalid_pagination" }, 400) };
  }
  return { limit: Math.min(limit, MAX_PAGE_LIMIT), offset };
}

function validateGalleryBody(body) {
  if (!body || typeof body !== "object") {
    return { error: json({ error: "invalid_body" }, 400) };
  }
  const title = typeof body.title === "string" ? body.title.trim() : "";
  if (title.length < 1 || title.length > MAX_TITLE_CHARS) {
    return { error: json({ error: "invalid_title" }, 400) };
  }
  const description = body.description === undefined ? "" : body.description;
  if (typeof description !== "string" || description.trim().length > MAX_DESCRIPTION_CHARS) {
    return { error: json({ error: "invalid_description" }, 400) };
  }
  if (body.format !== "aforge" && body.format !== "glb") {
    return { error: json({ error: "invalid_format" }, 400) };
  }

  const thumbnail = decodeBase64Field(body.thumbnail_png_base64, MAX_THUMBNAIL_BYTES, "thumbnail_too_large");
  if (thumbnail.error) return thumbnail;
  if (!isPng(thumbnail.bytes)) {
    return { error: json({ error: "invalid_thumbnail" }, 400) };
  }

  // .aforge payloads may arrive as a JSON string (payload) or base64
  // (payload_base64); GLB is binary, so base64 only. Stored normalized
  // as base64 either way.
  let payloadBase64 = body.payload_base64;
  if (payloadBase64 === undefined && body.format === "aforge" &&
      typeof body.payload === "string") {
    const bytes = new TextEncoder().encode(body.payload);
    if (bytes.length > MAX_PAYLOAD_BYTES) {
      return { error: json({ error: "payload_too_large" }, 413) };
    }
    payloadBase64 = encodeBase64(bytes);
  }
  const payload = decodeBase64Field(payloadBase64, MAX_PAYLOAD_BYTES, "payload_too_large");
  if (payload.error) return payload;
  if (body.format === "glb" ? !isGlb(payload.bytes) : !isAforgeJson(payload.bytes)) {
    return { error: json({ error: "invalid_payload" }, 400) };
  }

  return {
    title,
    description: description.trim(),
    thumbnail_png_base64: body.thumbnail_png_base64,
    thumbnail_size: thumbnail.bytes.length,
    payload_format: body.format,
    payload_base64: payloadBase64,
    payload_size: payload.bytes.length,
  };
}

// Strict base64 with a decoded-size cap. The length pre-check rejects
// oversize input before decoding, so a huge body costs no decode work.
function decodeBase64Field(value, maxBytes, tooLargeError) {
  if (typeof value !== "string" || value.length === 0) {
    return { error: json({ error: "invalid_body" }, 400) };
  }
  if (value.length > Math.ceil(maxBytes / 3) * 4) {
    return { error: json({ error: tooLargeError }, 413) };
  }
  const decoded = decodeBase64(value);
  if (!decoded) return { error: json({ error: "invalid_base64" }, 400) };
  if (decoded.bytes.length > maxBytes) {
    return { error: json({ error: tooLargeError }, 413) };
  }
  return decoded;
}

function decodeBase64(value) {
  if (value.length % 4 !== 0 || !/^[A-Za-z0-9+/]+={0,2}$/.test(value)) return null;
  try {
    const binary = atob(value);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
    return { bytes };
  } catch {
    return null;
  }
}

function encodeBase64(bytes) {
  let binary = "";
  for (let i = 0; i < bytes.length; i += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  }
  return btoa(binary);
}

const PNG_MAGIC = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];

function isPng(bytes) {
  return bytes.length >= PNG_MAGIC.length &&
    PNG_MAGIC.every((b, i) => bytes[i] === b);
}

// GLB header: magic "glTF", version 2, total length (both uint32 LE).
function isGlb(bytes) {
  if (bytes.length < 12) return false;
  if (bytes[0] !== 0x67 || bytes[1] !== 0x6c || bytes[2] !== 0x54 || bytes[3] !== 0x46) {
    return false;
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  return view.getUint32(4, true) === 2 && view.getUint32(8, true) === bytes.length;
}

function isAforgeJson(bytes) {
  let parsed;
  try {
    parsed = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes));
  } catch {
    return false;
  }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return false;
  if ("format" in parsed && (typeof parsed.format !== "string" || !parsed.format)) {
    return false;
  }
  return true;
}

// -------------------------------------------------------------- helpers ---

function json(body, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json", "Cache-Control": "no-store" },
  });
}

// Reads a body as text, giving up (null) once it passes maxBytes.
async function readText(request, maxBytes) {
  if (!request.body) return "";
  const reader = request.body.getReader();
  const chunks = [];
  let total = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    total += value.byteLength;
    if (total > maxBytes) {
      await reader.cancel();
      return null;
    }
    chunks.push(value);
  }
  return new Blob(chunks).text();
}

async function readJson(request) {
  try {
    const text = await readText(request, MAX_BODY_BYTES);
    return text === null ? null : JSON.parse(text);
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
  return htmlPage(SIGN_IN_FAILED_HTML, status);
}

function htmlPage(body, status) {
  return new Response(body, {
    status,
    headers: {
      "Content-Type": "text/html; charset=utf-8",
      "Cache-Control": "no-store",
      "Content-Security-Policy":
        "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; frame-ancestors 'none'",
      "X-Content-Type-Options": "nosniff",
    },
  });
}

function randomUserCode() {
  const limit = 256 - (256 % USER_CODE_ALPHABET.length); // no modulo bias
  let out = "";
  while (out.length < 6) {
    const [b] = crypto.getRandomValues(new Uint8Array(1));
    if (b < limit) out += USER_CODE_ALPHABET[b % USER_CODE_ALPHABET.length];
  }
  return out;
}

// `token` is server-generated hex, safe to place in an attribute.
function confirmHtml(token, wrong) {
  return SIGNED_IN_HTML.replace(/<main>[\s\S]*<\/main>/, `<main>
  <h1>Enter the code from AinForge</h1>
  <p>Only type a code shown in the app on your own device.
     If someone sent you this link, close this page.</p>
  ${wrong ? "<p><strong>That code does not match.</strong></p>" : ""}
  <form method="post" action="/auth/confirm">
    <input type="hidden" name="token" value="${token}">
    <p><input name="user_code" maxlength="8" autocomplete="off" autocapitalize="characters" required></p>
    <p><button type="submit">Finish sign-in</button></p>
  </form>
</main>`);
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
