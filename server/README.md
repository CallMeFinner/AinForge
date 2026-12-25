# AinForge Server

Cloudflare Worker + D1 backend for AinForge: Discord sign-in for the
native app and per-user cloud project storage. Plain JavaScript (ESM),
no dependencies.

## Architecture

```
AinForge app ──POST /auth/code──────────────▶ Worker ──▶ D1 (login_codes)
     │                                            ▲
     │ opens login_url in browser                 │ hashed code/state/session
     ▼                                            │
Discord authorize (scope=identify) ──302──▶ /auth/discord/callback
                                                  │ server-side code exchange
                                                  ▼
                                          discord.com/api/oauth2/token
                                          discord.com/api/users/@me
AinForge app ──POST /auth/poll {code}───────▶ session token (once)
AinForge app ──Bearer token──▶ /api/me, /api/projects[...] ──▶ D1
```

- `src/index.js` — Worker entry point.
- `src/handler.js` — routing, auth flow, validation, quotas. Test seams:
  `env.__store`, `env.__fetch`, `env.__now` override storage, outbound
  fetch, and the clock.
- `src/store-d1.js` — production storage (D1 prepared statements).
- `src/store-memory.js` — in-memory store with the same interface, tests only.
- `schema.sql` — D1 tables: `login_codes`, `sessions`, `projects`,
  `project_versions`.
- `test/` — `node --test` suite with mocked Discord; no network, no D1.

### Sign-in flow

1. App: `POST /auth/code` → `{ code, login_url, expires_in: 600 }`.
   The code is 64 hex chars of randomness, stored SHA-256 hashed,
   valid 10 minutes, single use.
2. App opens `login_url` (`GET /auth/start?code=...`) in the browser.
   The Worker validates the pending code, creates a random `state`
   (stored hashed on the login row), and 302-redirects to Discord:
   `https://discord.com/oauth2/authorize?response_type=code&scope=identify&state=...`
   with the client ID and redirect URI. `identify` only — no email.
3. Discord redirects to `GET /auth/discord/callback?code&state`.
   The Worker verifies `state`, exchanges the code server-side
   (`POST https://discord.com/api/oauth2/token`, form-urlencoded with
   `client_id`, `client_secret`, `code`, `grant_type`, `redirect_uri`),
   then reads `GET https://discord.com/api/users/@me` with the Bearer
   access token. It creates a session (random token, stored SHA-256
   hashed, 30-day expiry), marks the login complete, and shows a small
   "Signed in, return to AinForge" page (no external assets).
4. App polls `POST /auth/poll { code }` →
   `{ status: "pending" }`, then once
   `{ status: "ok", token, user: { id, username, avatar } }`.
   Polling consumes the login; a second poll (or an expired/unknown
   code) returns `410`.
5. `POST /auth/logout` (Bearer) revokes the session.
   `GET /api/me` (Bearer) returns `{ id, username, avatar }`
   (`avatar` is Discord's avatar hash or `null`).

PKCE is not used. This is a confidential client — the client secret
stays on the server and the code exchange happens server-side — and the
researched Discord OAuth2 flow for this setup is state-based, so `state`
(CSRF protection, hashed at rest) is what we implement.

Security notes:

- Login codes, `state`, and session tokens are stored only as SHA-256
  hashes. One exception: the plaintext session token sits on the
  `login_codes` row between callback and the app's first poll, and is
  cleared the moment it is consumed (or the login expires).
- The Discord client secret comes only from the
  `DISCORD_CLIENT_SECRET` Worker secret. It is never in this repo,
  never sent to the app, and only sent to Discord's token endpoint.
- Every project query is scoped by Discord user ID; another user's
  project returns `404`, same as a nonexistent one.
- No CORS headers: the client is a native app, not a browser page.
- Auth failures are `401` JSON (`{ "error": "unauthorized" }`); all API
  errors are JSON `{ "error": "..." }` with `Cache-Control: no-store`.

## API

| Method | Path | Auth | Result |
| --- | --- | --- | --- |
| POST | `/auth/code` | – | `{ code, login_url, expires_in: 600 }` |
| GET | `/auth/start?code=` | – | 302 to Discord authorize (`identify`) |
| GET | `/auth/discord/callback?code&state` | – | HTML "Signed in" page |
| POST | `/auth/poll` `{ code }` | – | `{ status: "pending" }` or `{ status: "ok", token, user }`; `410` expired/unknown/consumed |
| POST | `/auth/logout` | Bearer | `{ ok: true }` |
| GET | `/api/me` | Bearer | `{ id, username, avatar }` |
| GET | `/api/projects` | Bearer | `[{ id, name, size, updated_at }]` newest first |
| POST | `/api/projects` `{ name, data }` | Bearer | `201 { id, name, size, updated_at, version: 1 }` |
| GET | `/api/projects/:id` | Bearer | `{ id, name, data, size, updated_at, version }` |
| PUT | `/api/projects/:id` `{ name, data }` | Bearer | `{ id, name, size, updated_at, version }` |
| DELETE | `/api/projects/:id` | Bearer | `{ ok: true }` |
| GET | `/api/projects/:id/versions` | Bearer | `[{ version, updated_at, size }]` newest first |
| POST | `/api/projects/:id/restore` `{ version }` | Bearer | restored project as a new version |

`size` is the UTF-8 byte length of `data`; `updated_at` is epoch seconds.

### Quotas and validation

- `data`: string, must start with `{`, must parse as a JSON object,
  ≤ 1 MiB (`413` over). If it has a `format` field it must be a
  non-empty string.
- `name`: 1–80 characters (trimmed).
- ≤ 50 projects per user (`403 quota_exceeded` on the 51st).
- Last 5 versions kept per project; older ones are pruned on update.
  Restore writes the old version back as a brand-new current version
  (so a restore can itself be undone while it is still in the last 5).
- Login codes expire in 10 minutes; sessions in 30 days.

## Why D1 (researched free-tier limits)

Researched facts this design is based on:

- Discord OAuth2: the `identify` scope allows `GET /users/@me` without
  email. Authorize at `https://discord.com/oauth2/authorize` with
  `response_type=code`, `scope`, `state`; exchange at
  `POST https://discord.com/api/oauth2/token` (form-urlencoded:
  `client_id`, `client_secret`, `code`, `grant_type`, `redirect_uri`);
  then `GET https://discord.com/api/users/@me` with a Bearer token.
  Source: <https://github.com/justinbeckwith/discord-api-docs/blob/HEAD/docs/topics/OAuth2.md>
- Cloudflare Workers free: 100,000 requests/day, 10 ms CPU per request.
  Source: <https://developers.cloudflare.com/workers/platform/limits/>
- Cloudflare KV free: 100,000 reads/day but only **1,000 writes/day**,
  1 GB storage.
  Source: <https://developers.cloudflare.com/kv/platform/limits/>
- Cloudflare D1 free: 5M rows read/day, 100,000 rows written/day,
  5 GB total storage, 500 MB per database.
  Source: <https://developers.cloudflare.com/d1/platform/limits/>

KV's 1,000 writes/day is the deal-breaker: every login, project save,
and version prune is a write, so a handful of active users would exhaust
it. D1 allows 100× more writes, gives real per-user queries and
isolation (`WHERE user_id = ?`), and its 500 MB per-database cap still
fits the quotas above (50 projects × 1 MiB × 5 versions is the per-user
worst case; typical projects are far smaller). The handler is kept
small and does a handful of indexed queries per request to stay within
the Workers 10 ms CPU budget.

## Deploy status

Deployed 2026-12-25 to kaizen's Cloudflare account:
Worker `ainforge` at https://ainforge.kaizenkurosakiyt.workers.dev,
D1 database `ainforge` (ID in `wrangler.toml`), schema applied.
Verified live: `POST /auth/code` returns a login code and
`GET /api/me` without a session returns 401.

One step remains before Discord sign-in works: set the
`DISCORD_CLIENT_SECRET` Worker secret. **Kaizen enters this himself** —
Cloudflare dashboard → Workers & Pages → ainforge → Settings →
Variables and Secrets → Add → Secret, name `DISCORD_CLIENT_SECRET`,
value from the Discord developer portal. Never paste it in chat or
commit it anywhere. Until it is set, the Discord callback fails and
sign-in cannot complete; everything else runs.

The Discord redirect URI is already added in the developer portal for
application `1017696251510272060`:
`https://ainforge.kaizenkurosakiyt.workers.dev/auth/discord/callback`

To redeploy after code changes, from this `server/` folder with
Wrangler installed and logged in: `wrangler deploy`.

For local development, copy the secret into a `.dev.vars` file
(git-ignored) as `DISCORD_CLIENT_SECRET=...` and run `wrangler dev`
with a local D1 (`wrangler d1 execute ainforge --local --file=schema.sql`).

## Tests

```
node --test test/*.test.mjs
```

Covers: authorize URL (identify only), state mismatch rejection, poll
pending → ok → consumed, expired/unknown codes, 401s, logout revocation,
session expiry, cross-user isolation (get/put/delete/versions/restore
all 404), project-count quota, 1 MiB size cap, input validation, and
the 5-version cap + restore. Discord is mocked; storage is in-memory.
