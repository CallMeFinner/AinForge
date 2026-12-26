// In-memory store with the same interface as the D1 adapter (store-d1.js).
// Used by tests only; production uses D1 via env.DB.

export function createMemoryStore() {
  const logins = new Map(); // code_hash -> row
  const sessions = new Map(); // token_hash -> row
  const projects = new Map(); // id -> row
  const versions = new Map(); // `${project_id}:${version}` -> row
  const galleryItems = new Map(); // id -> row (with internal _seq)
  const likes = new Map(); // `${item_id}:${user_id}` -> row
  const follows = new Map(); // `${follower_id}:${followee_id}` -> row
  const reports = new Map(); // id -> row (with internal _seq)
  const blocks = new Map(); // `${blocker_id}:${blocked_id}` -> row
  let seq = 0; // insertion order, mirrors D1 rowid for same-second ties

  const clone = (row) => (row ? { ...row } : null);

  return {
    // --- login codes ---
    async createLogin(row, limit) {
      if (row.ip_hash && limit &&
          [...logins.values()].filter((r) => r.ip_hash === row.ip_hash && r.created_at > limit.since).length >= limit.maxPerIp) {
        return false;
      }
      logins.set(row.code_hash, { state_hash: null, status: "pending", session_token: null, user_id: null, username: null, avatar: null, confirm_hash: null, confirm_attempts: 0, ...row });
      return true;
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
      Object.assign(row, { state_hash: stateHash, confirm_hash: null, user_id: null, username: null, avatar: null });
      return true;
    },
    async setPendingIdentity(codeHash, stateHash, confirmHash, fields) {
      const row = logins.get(codeHash);
      if (!row || row.status !== "pending" || row.state_hash !== stateHash) return false;
      Object.assign(row, fields, { state_hash: null, confirm_hash: confirmHash });
      return true;
    },
    async getLoginByConfirmHash(confirmHash) {
      for (const row of logins.values()) {
        if (row.confirm_hash === confirmHash) return clone(row);
      }
      return null;
    },
    async addConfirmAttempt(codeHash) {
      const row = logins.get(codeHash);
      return row && row.status === "pending" ? ++row.confirm_attempts : Infinity;
    },
    async completeLogin(codeHash, confirmHash, sessionToken) {
      const row = logins.get(codeHash);
      if (!row || row.status !== "pending" || row.confirm_hash !== confirmHash) return false;
      Object.assign(row, { status: "complete", confirm_hash: null, session_token: sessionToken });
      return true;
    },
    async purgeExpired(now) {
      for (const [k, v] of logins) if (v.expires_at <= now) logins.delete(k);
      for (const [k, v] of sessions) if (v.expires_at <= now) sessions.delete(k);
    },
    async countLoginsByIpSince(ipHash, since) {
      return [...logins.values()].filter((r) => r.ip_hash === ipHash && r.created_at > since).length;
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
    async createProject(row, maxPerUser) {
      if ([...projects.values()].filter((p) => p.user_id === row.user_id).length >= maxPerUser) return null;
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
    async updateProject(userId, id, fields, baseVersion = null) {
      const row = projects.get(id);
      if (!row || row.user_id !== userId) return null;
      if (baseVersion !== null && baseVersion !== row.current_version) return "conflict";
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

    // --- gallery ---
    async createGalleryItem(row, limit) {
      const mine = [...galleryItems.values()].filter((i) => i.creator_id === row.creator_id);
      if (mine.filter((i) => i.status !== "removed").length >= limit.maxItems ||
          mine.filter((i) => i.created_at >= limit.since).length >= limit.maxPerDay) {
        return false;
      }
      galleryItems.set(row.id, { status: "visible", ...row, _seq: ++seq });
      return true;
    },
    async countGalleryItemsByUser(userId) {
      let n = 0;
      for (const item of galleryItems.values()) {
        if (item.creator_id === userId && item.status !== "removed") n++;
      }
      return n;
    },
    async countGalleryItemsSince(userId, since) {
      let n = 0;
      for (const item of galleryItems.values()) {
        if (item.creator_id === userId && item.created_at >= since) n++;
      }
      return n;
    },
    async listGallery(viewerId, limit, offset) {
      const visible = [...galleryItems.values()]
        .filter((item) => item.status === "visible" && !item.deleted_at)
        .filter((item) => !viewerId || !blocks.has(`${viewerId}:${item.creator_id}`))
        .sort((a, b) => b.created_at - a.created_at || b._seq - a._seq);
      return {
        rows: visible.slice(offset, offset + limit).map((item) => galleryRow(item, viewerId)),
        total: visible.length,
      };
    },
    async getGalleryItem(id, viewerId) {
      const item = galleryItems.get(id);
      return item && !item.deleted_at ? galleryRow(item, viewerId) : null;
    },
    async deleteGalleryItem(userId, id, deletedAt) {
      const item = galleryItems.get(id);
      if (!item || item.creator_id !== userId || item.deleted_at) return false;
      Object.assign(item, {
        status: "removed", deleted_at: deletedAt, updated_at: deletedAt,
        payload_base64: "", payload_size: 0, thumbnail_png_base64: "", thumbnail_size: 0,
      });
      for (const [key, like] of [...likes]) if (like.item_id === id) likes.delete(key);
      return true;
    },
    async setGalleryItemStatus(id, status, updatedAt) {
      const item = galleryItems.get(id);
      if (!item || item.deleted_at) return false;
      item.status = status;
      item.updated_at = updatedAt;
      if (status === "removed") {
        // Removal is terminal: free the storage the payload/thumbnail held.
        item.payload_base64 = "";
        item.payload_size = 0;
        item.thumbnail_png_base64 = "";
        item.thumbnail_size = 0;
        for (const [key, like] of [...likes]) if (like.item_id === id) likes.delete(key);
      }
      if (status === "hidden" || status === "removed") {
        for (const report of reports.values()) {
          if (report.item_id === id && report.status === "open") report.status = "actioned";
        }
      }
      return true;
    },

    // --- likes / follows / blocks ---
    async addLike(userId, itemId, createdAt) {
      const key = `${itemId}:${userId}`;
      if (!likes.has(key)) likes.set(key, { item_id: itemId, user_id: userId, created_at: createdAt });
      return countLikes(itemId);
    },
    async removeLike(userId, itemId) {
      likes.delete(`${itemId}:${userId}`);
      return countLikes(itemId);
    },
    async addFollow(followerId, followeeId, createdAt) {
      const key = `${followerId}:${followeeId}`;
      if (!follows.has(key)) {
        follows.set(key, { follower_id: followerId, followee_id: followeeId, created_at: createdAt });
      }
      return countFollowers(followeeId);
    },
    async removeFollow(followerId, followeeId) {
      follows.delete(`${followerId}:${followeeId}`);
      return countFollowers(followeeId);
    },
    async addBlock(blockerId, blockedId, createdAt) {
      const key = `${blockerId}:${blockedId}`;
      if (!blocks.has(key)) {
        blocks.set(key, { blocker_id: blockerId, blocked_id: blockedId, created_at: createdAt });
      }
      follows.delete(key); // blocking also unfollows
    },
    async removeBlock(blockerId, blockedId) {
      blocks.delete(`${blockerId}:${blockedId}`);
    },
    async isBlocked(blockerId, blockedId) {
      return blocks.has(`${blockerId}:${blockedId}`);
    },
    // A user is "known" if they have a session or have published an item.
    // There is no users table; usernames ride on sessions and items.
    async isKnownUser(userId) {
      for (const s of sessions.values()) if (s.user_id === userId) return true;
      for (const item of galleryItems.values()) if (item.creator_id === userId) return true;
      return false;
    },

    // --- reports / moderation ---
    async createReport(row, limit) {
      if ([...reports.values()].filter((r) => r.reporter_id === row.reporter_id && r.created_at >= limit.since).length >= limit.max) {
        return false;
      }
      for (const report of reports.values()) {
        if (report.item_id === row.item_id && report.reporter_id === row.reporter_id) return false;
      }
      reports.set(row.id, { status: "open", ...row, _seq: ++seq });
      return true;
    },
    async countReportsSince(userId, since) {
      let n = 0;
      for (const report of reports.values()) {
        if (report.reporter_id === userId && report.created_at >= since) n++;
      }
      return n;
    },
    async listOpenReports(limit, offset) {
      const open = [...reports.values()]
        .filter((r) => r.status === "open")
        .sort((a, b) => a.created_at - b.created_at || a._seq - b._seq);
      return {
        rows: open.slice(offset, offset + limit).map((r) => {
          const item = galleryItems.get(r.item_id);
          return {
            ...clone(r),
            item_title: item?.title ?? null,
            item_status: item?.status ?? null,
            creator_id: item?.creator_id ?? null,
            creator_username: item?.creator_username ?? null,
          };
        }),
        total: open.length,
      };
    },
    async getReport(id) {
      return clone(reports.get(id));
    },
    async dismissReport(id) {
      const report = reports.get(id);
      if (!report) return false;
      if (report.status === "open") report.status = "dismissed";
      return true;
    },
  };

  function countLikes(itemId) {
    let n = 0;
    for (const like of likes.values()) if (like.item_id === itemId) n++;
    return n;
  }

  function countFollowers(userId) {
    let n = 0;
    for (const f of follows.values()) if (f.followee_id === userId) n++;
    return n;
  }

  // Item row plus the per-viewer aggregates the D1 query computes.
  function galleryRow(item, viewerId) {
    const { _seq, ...row } = item;
    return {
      ...row,
      like_count: countLikes(item.id),
      liked_by_me: viewerId && likes.has(`${item.id}:${viewerId}`) ? 1 : 0,
      following_creator:
        viewerId && follows.has(`${viewerId}:${item.creator_id}`) ? 1 : 0,
    };
  }

  function pruneVersions(projectId) {
    const mine = [...versions.values()]
      .filter((v) => v.project_id === projectId)
      .sort((a, b) => b.version - a.version);
    for (const v of mine.slice(5)) versions.delete(`${projectId}:${v.version}`);
  }
}
