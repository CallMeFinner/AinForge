-- AinForge D1 schema. Apply with:
--   wrangler d1 execute ainforge --remote --file=schema.sql
-- Timestamps are epoch seconds. Codes, state, and session tokens are
-- stored only as SHA-256 hashes (session_token on login_codes is the one
-- exception: it holds the plaintext token until the app polls once, then
-- it is cleared).

CREATE TABLE IF NOT EXISTS login_codes (
  code_hash     TEXT PRIMARY KEY,
  state_hash    TEXT,
  user_code_hash TEXT,
  confirm_hash  TEXT,
  confirm_attempts INTEGER NOT NULL DEFAULT 0,
  ip_hash       TEXT,
  status        TEXT NOT NULL CHECK (status IN ('pending', 'complete', 'consumed')),
  session_token TEXT,
  user_id       TEXT,
  username      TEXT,
  avatar        TEXT,
  expires_at    INTEGER NOT NULL,
  created_at    INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_login_codes_state ON login_codes (state_hash);
CREATE INDEX IF NOT EXISTS idx_login_codes_confirm ON login_codes (confirm_hash);
CREATE INDEX IF NOT EXISTS idx_login_codes_ip ON login_codes (ip_hash, created_at);

CREATE TABLE IF NOT EXISTS sessions (
  token_hash TEXT PRIMARY KEY,
  user_id    TEXT NOT NULL,
  username   TEXT NOT NULL,
  avatar     TEXT,
  expires_at INTEGER NOT NULL,
  created_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions (user_id);

CREATE TABLE IF NOT EXISTS projects (
  id              TEXT PRIMARY KEY,
  user_id         TEXT NOT NULL,
  name            TEXT NOT NULL,
  data            TEXT NOT NULL,
  size            INTEGER NOT NULL,
  current_version INTEGER NOT NULL,
  created_at      INTEGER NOT NULL,
  updated_at      INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_projects_user ON projects (user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS project_versions (
  project_id TEXT NOT NULL REFERENCES projects (id),
  version    INTEGER NOT NULL,
  name       TEXT NOT NULL,
  data       TEXT NOT NULL,
  size       INTEGER NOT NULL,
  created_at INTEGER NOT NULL,
  PRIMARY KEY (project_id, version)
);

-- Gallery (Phase 3B). Thumbnail and payload are base64 TEXT: the caps in
-- handler.js (256 KiB thumbnail, 512 KiB payload, decoded) keep a row at
-- roughly 1.05 MB of text, under D1's 2,000,000-byte row limit.
-- status: visible = public, hidden = moderator-hidden (owner/admin only),
-- removed = moderator-removed (payload/thumbnail cleared on removal).
CREATE TABLE IF NOT EXISTS gallery_items (
  id                    TEXT PRIMARY KEY,
  creator_id            TEXT NOT NULL,
  creator_username      TEXT NOT NULL,
  creator_avatar        TEXT,
  title                 TEXT NOT NULL,
  description           TEXT NOT NULL DEFAULT '',
  thumbnail_png_base64  TEXT NOT NULL,
  thumbnail_size        INTEGER NOT NULL,
  payload_format        TEXT NOT NULL CHECK (payload_format IN ('aforge', 'glb')),
  payload_base64        TEXT NOT NULL,
  payload_size          INTEGER NOT NULL,
  status                TEXT NOT NULL DEFAULT 'visible'
                        CHECK (status IN ('visible', 'hidden', 'removed')),
  created_at            INTEGER NOT NULL,
  updated_at            INTEGER NOT NULL,
  deleted_at            INTEGER
);
CREATE INDEX IF NOT EXISTS idx_gallery_status_created
  ON gallery_items (status, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_gallery_creator
  ON gallery_items (creator_id, created_at DESC);

CREATE TABLE IF NOT EXISTS likes (
  item_id    TEXT NOT NULL REFERENCES gallery_items (id),
  user_id    TEXT NOT NULL,
  created_at INTEGER NOT NULL,
  PRIMARY KEY (item_id, user_id)
);
CREATE INDEX IF NOT EXISTS idx_likes_user ON likes (user_id);

CREATE TABLE IF NOT EXISTS follows (
  follower_id TEXT NOT NULL,
  followee_id TEXT NOT NULL,
  created_at  INTEGER NOT NULL,
  PRIMARY KEY (follower_id, followee_id)
);
CREATE INDEX IF NOT EXISTS idx_follows_followee ON follows (followee_id);

-- One report per user per item (UNIQUE). status: open -> dismissed by an
-- admin, or actioned when an admin hides/removes the item.
CREATE TABLE IF NOT EXISTS reports (
  id                TEXT PRIMARY KEY,
  item_id           TEXT NOT NULL REFERENCES gallery_items (id),
  reporter_id       TEXT NOT NULL,
  reporter_username TEXT NOT NULL,
  reason            TEXT NOT NULL,
  status            TEXT NOT NULL DEFAULT 'open'
                    CHECK (status IN ('open', 'dismissed', 'actioned')),
  created_at        INTEGER NOT NULL,
  UNIQUE (item_id, reporter_id)
);
CREATE INDEX IF NOT EXISTS idx_reports_status_created
  ON reports (status, created_at ASC);
CREATE INDEX IF NOT EXISTS idx_reports_reporter
  ON reports (reporter_id, created_at DESC);

CREATE TABLE IF NOT EXISTS blocks (
  blocker_id TEXT NOT NULL,
  blocked_id TEXT NOT NULL,
  created_at INTEGER NOT NULL,
  PRIMARY KEY (blocker_id, blocked_id)
);
