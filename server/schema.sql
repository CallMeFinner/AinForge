-- AinForge D1 schema. Apply with:
--   wrangler d1 execute ainforge --remote --file=schema.sql
-- Timestamps are epoch seconds. Codes, state, and session tokens are
-- stored only as SHA-256 hashes (session_token on login_codes is the one
-- exception: it holds the plaintext token until the app polls once, then
-- it is cleared).

CREATE TABLE IF NOT EXISTS login_codes (
  code_hash     TEXT PRIMARY KEY,
  state_hash    TEXT,
  status        TEXT NOT NULL CHECK (status IN ('pending', 'complete', 'consumed')),
  session_token TEXT,
  user_id       TEXT,
  username      TEXT,
  avatar        TEXT,
  expires_at    INTEGER NOT NULL,
  created_at    INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_login_codes_state ON login_codes (state_hash);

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
