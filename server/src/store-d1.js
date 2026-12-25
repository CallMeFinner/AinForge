// D1 adapter: same interface as store-memory.js, backed by prepared
// statements. Every project query is scoped by user_id (Discord ID) so
// one user can never read or modify another user's rows.

export function createD1Store(db) {
  const run = (sql, ...binds) => db.prepare(sql).bind(...binds).run();
  const first = (sql, ...binds) => db.prepare(sql).bind(...binds).first();
  const all = async (sql, ...binds) =>
    (await db.prepare(sql).bind(...binds).all()).results;
  const changed = (result) => (result?.meta?.changes ?? 0) > 0;

  return {
    // --- login codes ---
    async createLogin(row) {
      await run(
        "INSERT INTO login_codes (code_hash, status, expires_at, created_at) VALUES (?, 'pending', ?, ?)",
        row.code_hash, row.expires_at, row.created_at,
      );
    },
    getLoginByCodeHash(codeHash) {
      return first("SELECT * FROM login_codes WHERE code_hash = ?", codeHash);
    },
    getLoginByStateHash(stateHash) {
      return first("SELECT * FROM login_codes WHERE state_hash = ?", stateHash);
    },
    async setLoginState(codeHash, stateHash) {
      return changed(await run(
        "UPDATE login_codes SET state_hash = ? WHERE code_hash = ? AND status = 'pending'",
        stateHash, codeHash,
      ));
    },
    async completeLogin(codeHash, f) {
      return changed(await run(
        `UPDATE login_codes
            SET status = 'complete', state_hash = NULL, session_token = ?,
                user_id = ?, username = ?, avatar = ?
          WHERE code_hash = ? AND status = 'pending'`,
        f.session_token, f.user_id, f.username, f.avatar, codeHash,
      ));
    },
    async consumeLogin(codeHash) {
      const row = await first(
        "SELECT * FROM login_codes WHERE code_hash = ? AND status = 'complete'",
        codeHash,
      );
      if (!row) return null;
      const ok = changed(await run(
        `UPDATE login_codes SET status = 'consumed', session_token = NULL
          WHERE code_hash = ? AND status = 'complete'`,
        codeHash,
      ));
      return ok ? row : null;
    },
    async deleteLogin(codeHash) {
      await run("DELETE FROM login_codes WHERE code_hash = ?", codeHash);
    },

    // --- sessions ---
    async createSession(row) {
      await run(
        "INSERT INTO sessions (token_hash, user_id, username, avatar, expires_at, created_at) VALUES (?, ?, ?, ?, ?, ?)",
        row.token_hash, row.user_id, row.username, row.avatar, row.expires_at, row.created_at,
      );
    },
    getSession(tokenHash) {
      return first("SELECT * FROM sessions WHERE token_hash = ?", tokenHash);
    },
    async deleteSession(tokenHash) {
      await run("DELETE FROM sessions WHERE token_hash = ?", tokenHash);
    },

    // --- projects ---
    listProjects(userId) {
      return all(
        "SELECT id, user_id, name, size, current_version, created_at, updated_at FROM projects WHERE user_id = ? ORDER BY updated_at DESC",
        userId,
      );
    },
    async countProjects(userId) {
      const row = await first("SELECT COUNT(*) AS n FROM projects WHERE user_id = ?", userId);
      return row?.n ?? 0;
    },
    async createProject(row) {
      await db.batch([
        db.prepare(
          "INSERT INTO projects (id, user_id, name, data, size, current_version, created_at, updated_at) VALUES (?, ?, ?, ?, ?, 1, ?, ?)",
        ).bind(row.id, row.user_id, row.name, row.data, row.size, row.created_at, row.updated_at),
        db.prepare(
          "INSERT INTO project_versions (project_id, version, name, data, size, created_at) VALUES (?, 1, ?, ?, ?, ?)",
        ).bind(row.id, row.name, row.data, row.size, row.created_at),
      ]);
      return 1;
    },
    getProject(userId, id) {
      return first("SELECT * FROM projects WHERE id = ? AND user_id = ?", id, userId);
    },
    async updateProject(userId, id, f) {
      const current = await first(
        "SELECT current_version FROM projects WHERE id = ? AND user_id = ?",
        id, userId,
      );
      if (!current) return null;
      const version = current.current_version + 1;
      // Batch is transactional in D1. The version insert is guarded on the
      // update having landed (current_version = new version), and the
      // update itself is guarded on the version we read, so a concurrent
      // write cannot produce a version row for a change that did not happen.
      const results = await db.batch([
        db.prepare(
          `UPDATE projects SET name = ?, data = ?, size = ?, current_version = ?, updated_at = ?
            WHERE id = ? AND user_id = ? AND current_version = ?`,
        ).bind(f.name, f.data, f.size, version, f.updated_at, id, userId, current.current_version),
        db.prepare(
          `INSERT INTO project_versions (project_id, version, name, data, size, created_at)
           SELECT ?, ?, ?, ?, ?, ?
            WHERE EXISTS (SELECT 1 FROM projects WHERE id = ? AND user_id = ? AND current_version = ?)`,
        ).bind(id, version, f.name, f.data, f.size, f.updated_at, id, userId, version),
        db.prepare(
          `DELETE FROM project_versions
            WHERE project_id = ?
              AND version NOT IN (SELECT version FROM project_versions WHERE project_id = ? ORDER BY version DESC LIMIT 5)`,
        ).bind(id, id),
      ]);
      return changed(results[0]) ? version : null;
    },
    async deleteProject(userId, id) {
      const results = await db.batch([
        db.prepare(
          `DELETE FROM project_versions
            WHERE project_id = ?
              AND EXISTS (SELECT 1 FROM projects WHERE id = ? AND user_id = ?)`,
        ).bind(id, id, userId),
        db.prepare("DELETE FROM projects WHERE id = ? AND user_id = ?").bind(id, userId),
      ]);
      return changed(results[1]);
    },
    async listVersions(userId, projectId) {
      const project = await first(
        "SELECT id FROM projects WHERE id = ? AND user_id = ?",
        projectId, userId,
      );
      if (!project) return null;
      return all(
        "SELECT project_id, version, name, size, created_at FROM project_versions WHERE project_id = ? ORDER BY version DESC",
        projectId,
      );
    },
    getVersion(userId, projectId, version) {
      return first(
        `SELECT v.* FROM project_versions v
           JOIN projects p ON p.id = v.project_id
          WHERE v.project_id = ? AND v.version = ? AND p.user_id = ?`,
        projectId, version, userId,
      );
    },
  };
}
