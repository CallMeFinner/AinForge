// In-memory store with the same interface as the D1 adapter (store-d1.js).
// Used by tests only; production uses D1 via env.DB.

export function createMemoryStore() {
  const logins = new Map(); // code_hash -> row
  const sessions = new Map(); // token_hash -> row
  const projects = new Map(); // id -> row
  const versions = new Map(); // `${project_id}:${version}` -> row

  const clone = (row) => (row ? { ...row } : null);

  return {
    // --- login codes ---
    async createLogin(row) {
      logins.set(row.code_hash, { state_hash: null, status: "pending", session_token: null, user_id: null, username: null, avatar: null, ...row });
    },
    async getLoginByCodeHash(codeHash) {
      return clone(logins.get(codeHash));
    },
    async getLoginByStateHash(stateHash) {
      for (const row of logins.values()) {
        if (row.state_hash === stateHash) return clone(row);
      }
      return null;
    },
    async setLoginState(codeHash, stateHash) {
      const row = logins.get(codeHash);
      if (!row || row.status !== "pending") return false;
      row.state_hash = stateHash;
      return true;
    },
    async completeLogin(codeHash, fields) {
      const row = logins.get(codeHash);
      if (!row || row.status !== "pending") return false;
      Object.assign(row, fields, { status: "complete", state_hash: null });
      return true;
    },
    async consumeLogin(codeHash) {
      const row = logins.get(codeHash);
      if (!row || row.status !== "complete") return null;
      const out = clone(row);
      row.status = "consumed";
      row.session_token = null;
      return out;
    },
    async deleteLogin(codeHash) {
      logins.delete(codeHash);
    },

    // --- sessions ---
    async createSession(row) {
      sessions.set(row.token_hash, { ...row });
    },
    async getSession(tokenHash) {
      return clone(sessions.get(tokenHash));
    },
    async deleteSession(tokenHash) {
      sessions.delete(tokenHash);
    },

    // --- projects ---
    async listProjects(userId) {
      return [...projects.values()]
        .filter((p) => p.user_id === userId)
        .sort((a, b) => b.updated_at - a.updated_at)
        .map(clone);
    },
    async countProjects(userId) {
      let n = 0;
      for (const p of projects.values()) if (p.user_id === userId) n++;
      return n;
    },
    async createProject(row) {
      projects.set(row.id, { ...row, current_version: 1 });
      versions.set(`${row.id}:1`, {
        project_id: row.id, version: 1, name: row.name, data: row.data,
        size: row.size, created_at: row.created_at,
      });
      return 1;
    },
    async getProject(userId, id) {
      const row = projects.get(id);
      return row && row.user_id === userId ? clone(row) : null;
    },
    async updateProject(userId, id, fields) {
      const row = projects.get(id);
      if (!row || row.user_id !== userId) return null;
      const version = row.current_version + 1;
      Object.assign(row, fields, { current_version: version });
      versions.set(`${id}:${version}`, {
        project_id: id, version, name: fields.name, data: fields.data,
        size: fields.size, created_at: fields.updated_at,
      });
      pruneVersions(id);
      return version;
    },
    async deleteProject(userId, id) {
      const row = projects.get(id);
      if (!row || row.user_id !== userId) return false;
      projects.delete(id);
      for (const key of [...versions.keys()]) {
        if (versions.get(key).project_id === id) versions.delete(key);
      }
      return true;
    },
    async listVersions(userId, projectId) {
      const row = projects.get(projectId);
      if (!row || row.user_id !== userId) return null;
      return [...versions.values()]
        .filter((v) => v.project_id === projectId)
        .sort((a, b) => b.version - a.version)
        .map(clone);
    },
    async getVersion(userId, projectId, version) {
      const row = projects.get(projectId);
      if (!row || row.user_id !== userId) return null;
      return clone(versions.get(`${projectId}:${version}`));
    },
  };

  function pruneVersions(projectId) {
    const mine = [...versions.values()]
      .filter((v) => v.project_id === projectId)
      .sort((a, b) => b.version - a.version);
    for (const v of mine.slice(5)) versions.delete(`${projectId}:${v.version}`);
  }
}
