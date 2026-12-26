-- Run ONCE on an existing database, BEFORE deploying the new Worker:
--   wrangler d1 execute ainforge --remote --file=migrations/001_security_fixes.sql
ALTER TABLE login_codes ADD COLUMN user_code_hash TEXT;
ALTER TABLE login_codes ADD COLUMN confirm_hash TEXT;
ALTER TABLE login_codes ADD COLUMN confirm_attempts INTEGER NOT NULL DEFAULT 0;
ALTER TABLE login_codes ADD COLUMN ip_hash TEXT;
ALTER TABLE gallery_items ADD COLUMN deleted_at INTEGER;
CREATE INDEX IF NOT EXISTS idx_login_codes_confirm ON login_codes (confirm_hash);
CREATE INDEX IF NOT EXISTS idx_login_codes_ip ON login_codes (ip_hash, created_at);
