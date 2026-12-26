# AinForge Server

Cloudflare Worker + D1 backend for AinForge: Discord sign-in for the
native app, per-user cloud project storage, and a public model gallery
(publish, like, follow, report, block, moderation). Plain JavaScript
(ESM), no dependencies. There are no direct messages; the only public
identity is the Discord username/avatar (plus the Discord user ID that
follow/block endpoints address).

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
  `project_versions`, `gallery_items`, `likes`, `follows`, `reports`,
  `blocks`. For a fresh database only: re-applying it to an existing
  database does NOT add new columns. Existing databases use the
  one-time files in `migrations/` (see Deploy order below).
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
| POST | `/api/gallery` | Bearer | publish a model, `201` item summary |
| GET | `/api/gallery?limit&offset` | optional | `{ items, total, limit, offset }` newest first |
| GET | `/api/gallery/:id` | optional | item summary (no payload) |
| GET | `/api/gallery/:id/download` | optional | `{ id, format, payload_base64, payload_size }` (+ `payload` text for `aforge`) |
| DELETE | `/api/gallery/:id` | Bearer | delete own item (`403` for someone else's) |
| POST / DELETE | `/api/gallery/:id/like` | Bearer | `{ liked, like_count }`, idempotent |
| POST | `/api/gallery/:id/report` `{ reason }` | Bearer | `201`; one report per user per item (`409` on repeat) |
| POST / DELETE | `/api/users/:id/follow` | Bearer | `{ user_id, following, follower_count }`, idempotent, no self-follow |
| POST / DELETE | `/api/users/:id/block` | Bearer | `{ user_id, blocked }`, no self-block |
| GET | `/api/admin/reports?limit&offset` | Bearer (admin) | open reports, oldest first |
| POST | `/api/admin/gallery/:id/hide` \| `unhide` \| `remove` | Bearer (admin) | `{ id, status }` |
| POST | `/api/admin/reports/:id/dismiss` | Bearer (admin) | `{ ok, id, status }`, idempotent |

"Optional" auth: reads work signed out; sending a Bearer token adds
`liked_by_me` / `following_creator` and applies your blocks. A present
but invalid token is `401`, not a silent downgrade to anonymous.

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

### Gallery

Publish body:

```json
{
  "title": "Cube",
  "description": "optional, up to 500 chars",
  "thumbnail_png_base64": "<base64 PNG>",
  "format": "aforge",
  "payload": "{\"format\":\"ainforge/1\", ...}"
}
```

`format` is `aforge` or `glb`. An `aforge` payload may be sent as a JSON
string (`payload`) or base64 (`payload_base64`); a `glb` payload is
base64 only. Both are stored normalized as base64 and returned that way
from the download endpoint (plus decoded `payload` text for `aforge`).
Item summaries carry the thumbnail but never the payload, so list pages
stay light; the payload is fetched per item on download.

Validation and caps:

- `title` 1–80 chars, `description` ≤ 500 chars, report `reason`
  1–500 chars.
- Thumbnail: strict base64, PNG magic bytes, ≤ 256 KiB decoded
  (`413 thumbnail_too_large`).
- Payload: ≤ 512 KiB decoded (`413 payload_too_large`); `aforge` must
  parse as a JSON object (same `format`-field rule as projects), `glb`
  must have the `glTF` magic, version 2, and a length field equal to
  the decoded size.
- ≤ 20 live (visible or hidden) items per user
  (`403 quota_exceeded`); deleting or moderator-removal frees a slot.
- Rate limits, counted from rows over a rolling 24 h: ≤ 5 publishes
  and ≤ 10 reports per user (`429 rate_limited`). Basic by design —
  deleting an item also deletes its reports, so the counts are a
  speed bump against spam, not a hard guarantee.
- List pagination: `limit` default 20, clamped to 50; `offset`
  default 0; invalid values are `400`.

Visibility and moderation:

- The list shows visible items only, newest first, excluding creators
  the viewer blocked. A blocked creator's item detail/download is
  `404` for the blocker. Blocking also unfollows; following someone
  you blocked is `403`.
- Follow/block targets must be known users (they have a session or a
  published item), else `404`. There is no users table; usernames ride
  on sessions and items, so an item keeps the creator name/avatar from
  publish time.
- Reports go to a moderation queue. The admin is the Discord user ID
  in the `ADMIN_DISCORD_ID` var (see Deploy status); everyone else
  gets `403` on `/api/admin/*`. Hide makes an item owner/admin-only
  (unhide reverses it); remove is terminal and clears the stored
  payload/thumbnail to free space. Hide/remove marks the item's open
  reports `actioned`; dismiss closes a report without touching the
  item. You cannot report your own item.

#### Why gallery payloads live in D1 as base64 TEXT

The thumbnail and payload are base64 in `TEXT` columns on the
`gallery_items` row — no object storage. That is a deliberate fit for
the free tier, not a shortcut past a limit:

- D1 free: 5 GB total storage, 500 MB per database, 100,000 rows
  written/day, and a 2,000,000-byte maximum row/string size.
  Source: <https://developers.cloudflare.com/d1/platform/limits/>
- The caps bound every row: 256 KiB thumbnail + 512 KiB payload is
  768 KiB decoded, about 1.05 MB as base64 text — under the 2 MB row
  limit with room for metadata. Base64 costs ~33% overhead; at these
  sizes that is cheaper than running a second storage service.
- Worst case per user is 20 items × ~1.05 MB ≈ 21 MB, and the 500 MB
  database holds roughly 500 max-size items. Typical items (small
  thumbnail, small `.aforge` JSON) are far below the caps, so real
  capacity is much higher. If models outgrow 512 KiB, the move is R2
  for payloads with D1 keeping metadata — the API shape would not
  change.
- Writes are one row per publish/like/follow/report/block, bounded by
  the per-user caps, so the 100k writes/day budget is not the
  constraint; storage is.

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

The `DISCORD_CLIENT_SECRET` Worker secret was set by kaizen in the
Cloudflare dashboard and Discord sign-in passed its phone test
(2026-12-26). To rotate it, kaizen enters the new value himself —
Cloudflare dashboard → Workers & Pages → ainforge → Settings →
Variables and Secrets → Add → Secret, name `DISCORD_CLIENT_SECRET`,
value from the Discord developer portal. Never paste it in chat or
commit it anywhere.

The Discord redirect URI is already added in the developer portal for
application `1017696251510272060`:
`https://ainforge.kaizenkurosakiyt.workers.dev/auth/discord/callback`

To redeploy after code changes, from this `server/` folder with
Wrangler installed and logged in: `wrangler deploy`.

**Deploy order for the security fixes (2026-12-26, not yet deployed):**
the sign-in flow now requires typing the 6-character code shown in
the app into the browser page, so older app builds cannot sign in
after this deploy. 1) Back up the D1 database. 2) Run the migration
once: `wrangler d1 execute ainforge --remote --file=migrations/001_security_fixes.sql`
(ALTER TABLE adds columns; running it twice errors, and there is no
down migration). 3) Have the new app build ready to install.
4) `wrangler deploy`, preserving the `DISCORD_CLIENT_SECRET` binding.
5) Install the new app and sign in with the code.

**The gallery (Phase 3B) is deployed** (2026-12-26): gallery tables
applied to the live D1 database, Worker re-uploaded with
`ADMIN_DISCORD_ID` set to kaizen's Discord user ID and the
`DISCORD_CLIENT_SECRET` secret binding preserved. Verified live:
`GET /api/gallery` returns 200 with an empty list,
`POST /api/gallery` without a session returns 401, `GET /api/me`
returns 401, and `POST /auth/code` returns 200. Remaining test is on
the phone: publish a model from the app, see it in the gallery, and
open the admin moderation queue with kaizen's session.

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
the 5-version cap + restore. Gallery (`test/gallery.test.mjs`):
publish aforge/GLB + download round-trip, newest-first list and
pagination, PNG/GLB/JSON validation, 413 caps, like/follow idempotence,
report-once, block filtering, delete own vs others, admin-only
moderation (hide/unhide/remove/dismiss, placeholder config), and the
20-item, 5-publishes/day, and 10-reports/day caps. Discord is mocked;
storage is in-memory (the D1 adapter shares the same interface).
