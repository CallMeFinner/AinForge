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
        "INSERT INTO login_codes (code_hash, status, user_code_hash, ip_hash, expires_at, created_at) VALUES (?, 'pending', ?, ?, ?, ?)",
        row.code_hash, row.user_code_hash, row.ip_hash, row.expires_at, row.created_at,
      );
    },
    getLoginByCodeHash(codeHash) {
      return first("SELECT * FROM login_codes WHERE code_hash = ?", codeHash);
    },
    getLoginByStateHash(stateHash) {
      return first("SELECT * FROM login_codes WHERE state_hash = ?", stateHash);
    },
    async setLoginState(codeHash, stateHash) {
      // Restarting drops any parked identity, so its confirm token dies.
      return changed(await run(
        `UPDATE login_codes SET state_hash = ?, confirm_hash = NULL, user_id = NULL,
                username = NULL, avatar = NULL
          WHERE code_hash = ? AND status = 'pending'`,
        stateHash, codeHash,
      ));
    },
    async setPendingIdentity(codeHash, confirmHash, f) {
      return changed(await run(
        `UPDATE login_codes
            SET state_hash = NULL, confirm_hash = ?, user_id = ?, username = ?, avatar = ?
          WHERE code_hash = ? AND status = 'pending'`,
        confirmHash, f.user_id, f.username, f.avatar, codeHash,
      ));
    },
    getLoginByConfirmHash(confirmHash) {
      return first("SELECT * FROM login_codes WHERE confirm_hash = ?", confirmHash);
    },
    async addConfirmAttempt(codeHash) {
      const row = await first(
        "UPDATE login_codes SET confirm_attempts = confirm_attempts + 1 WHERE code_hash = ? RETURNING confirm_attempts",
        codeHash,
      );
      return row?.confirm_attempts ?? Infinity;
    },
    async completeLogin(codeHash, confirmHash, sessionToken) {
      return changed(await run(
        `UPDATE login_codes SET status = 'complete', confirm_hash = NULL, session_token = ?
          WHERE code_hash = ? AND confirm_hash = ? AND status = 'pending'`,
        sessionToken, codeHash, confirmHash,
      ));
    },
    async purgeExpired(now) {
      await db.batch([
        db.prepare("DELETE FROM login_codes WHERE expires_at <= ?").bind(now),
        db.prepare("DELETE FROM sessions WHERE expires_at <= ?").bind(now),
      ]);
    },
    async countLoginsByIpSince(ipHash, since) {
      const row = await first(
        "SELECT COUNT(*) AS n FROM login_codes WHERE ip_hash = ? AND created_at > ?",
        ipHash, since,
      );
      return row?.n ?? 0;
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
    async updateProject(userId, id, f, baseVersion = null) {
      const current = await first(
        "SELECT current_version FROM projects WHERE id = ? AND user_id = ?",
        id, userId,
      );
      if (!current) return null;
      if (baseVersion !== null && baseVersion !== current.current_version) return "conflict";
      const version = current.current_version + 1;
      // Batch is transactional in D1. The version insert is guarded on the
      // update having landed (current_version = new version), and the
      // update itself is guarded on the version we read, so a concurrent
      // write cannot produce a version row for a change that did not happen.
      let results;
      try {
        results = await db.batch([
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
      } catch (err) {
        // A concurrent writer took this version number first.
        const now = await first("SELECT current_version FROM projects WHERE id = ?", id);
        if (now && now.current_version !== current.current_version) return "conflict";
        throw err;
      }
      return changed(results[0]) ? version : "conflict";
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

    // --- gallery ---
    async createGalleryItem(row) {
      await run(
        `INSERT INTO gallery_items
           (id, creator_id, creator_username, creator_avatar, title, description,
            thumbnail_png_base64, thumbnail_size, payload_format, payload_base64,
            payload_size, status, created_at, updated_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'visible', ?, ?)`,
        row.id, row.creator_id, row.creator_username, row.creator_avatar,
        row.title, row.description, row.thumbnail_png_base64, row.thumbnail_size,
        row.payload_format, row.payload_base64, row.payload_size,
        row.created_at, row.updated_at,
      );
    },
    async countGalleryItemsByUser(userId) {
      const row = await first(
        "SELECT COUNT(*) AS n FROM gallery_items WHERE creator_id = ? AND status != 'removed'",
        userId,
      );
      return row?.n ?? 0;
    },
    async countGalleryItemsSince(userId, since) {
      const row = await first(
        "SELECT COUNT(*) AS n FROM gallery_items WHERE creator_id = ? AND created_at >= ?",
        userId, since,
      );
      return row?.n ?? 0;
    },
    async listGallery(viewerId, limit, offset) {
      // Visible items only, minus creators the viewer blocked. rowid breaks
      // same-second ties in insertion order (newest publish first).
      const where = `g.status = 'visible' AND g.deleted_at IS NULL
        AND (? IS NULL OR NOT EXISTS (
          SELECT 1 FROM blocks b
           WHERE b.blocker_id = ? AND b.blocked_id = g.creator_id))`;
      const [rows, count] = await Promise.all([
        all(
          `SELECT ${GALLERY_SUMMARY_COLUMNS}, ${galleryAggregates()}
             FROM gallery_items g WHERE ${where}
            ORDER BY g.created_at DESC, g.rowid DESC LIMIT ? OFFSET ?`,
          viewerId, viewerId, viewerId, viewerId, limit, offset,
        ),
        first(
          `SELECT COUNT(*) AS n FROM gallery_items g WHERE ${where}`,
          viewerId, viewerId,
        ),
      ]);
      return { rows, total: count?.n ?? 0 };
    },
    getGalleryItem(id, viewerId) {
      return first(
        `SELECT g.*, ${galleryAggregates()}
           FROM gallery_items g WHERE g.id = ? AND g.deleted_at IS NULL`,
        viewerId, viewerId, id,
      );
    },
    async deleteGalleryItem(userId, id, deletedAt) {
      // Soft delete: the row still counts toward the daily publish limit
      // and its reports survive. Model data is freed immediately.
      const results = await db.batch([
        db.prepare(
          `DELETE FROM likes WHERE item_id = ?
             AND EXISTS (SELECT 1 FROM gallery_items WHERE id = ? AND creator_id = ?)`,
        ).bind(id, id, userId),
        db.prepare(
          `UPDATE gallery_items SET status = 'removed', deleted_at = ?, updated_at = ?,
                  payload_base64 = '', payload_size = 0,
                  thumbnail_png_base64 = '', thumbnail_size = 0
            WHERE id = ? AND creator_id = ? AND deleted_at IS NULL`,
        ).bind(deletedAt, deletedAt, id, userId),
      ]);
      return changed(results[1]);
    },
    async setGalleryItemStatus(id, status, updatedAt) {
      // Removal is terminal: clear payload/thumbnail to free storage.
      // Hide/remove also closes the item's open reports as actioned.
      const clear = status === "removed"
        ? ", payload_base64 = '', payload_size = 0, thumbnail_png_base64 = '', thumbnail_size = 0"
        : "";
      const statements = [
        db.prepare(
          `UPDATE gallery_items SET status = ?, updated_at = ?${clear} WHERE id = ? AND deleted_at IS NULL`,
        ).bind(status, updatedAt, id),
      ];
      if (status === "hidden" || status === "removed") {
        statements.push(
          db.prepare(
            `UPDATE reports SET status = 'actioned'
              WHERE item_id = ? AND status = 'open'
                AND EXISTS (SELECT 1 FROM gallery_items WHERE id = ?)`,
          ).bind(id, id),
        );
      }
      const results = await db.batch(statements);
      return changed(results[0]);
    },

    // --- likes / follows / blocks ---
    async addLike(userId, itemId, createdAt) {
      await run(
        "INSERT OR IGNORE INTO likes (item_id, user_id, created_at) VALUES (?, ?, ?)",
        itemId, userId, createdAt,
      );
      return countLikes(itemId);
    },
    async removeLike(userId, itemId) {
      await run("DELETE FROM likes WHERE item_id = ? AND user_id = ?", itemId, userId);
      return countLikes(itemId);
    },
    async addFollow(followerId, followeeId, createdAt) {
      await run(
        "INSERT OR IGNORE INTO follows (follower_id, followee_id, created_at) VALUES (?, ?, ?)",
        followerId, followeeId, createdAt,
      );
      return countFollowers(followeeId);
    },
    async removeFollow(followerId, followeeId) {
      await run(
        "DELETE FROM follows WHERE follower_id = ? AND followee_id = ?",
        followerId, followeeId,
      );
      return countFollowers(followeeId);
    },
    async addBlock(blockerId, blockedId, createdAt) {
      await db.batch([
        db.prepare(
          "INSERT OR IGNORE INTO blocks (blocker_id, blocked_id, created_at) VALUES (?, ?, ?)",
        ).bind(blockerId, blockedId, createdAt),
        // Blocking also unfollows.
        db.prepare("DELETE FROM follows WHERE follower_id = ? AND followee_id = ?")
          .bind(blockerId, blockedId),
      ]);
    },
    async removeBlock(blockerId, blockedId) {
      await run(
        "DELETE FROM blocks WHERE blocker_id = ? AND blocked_id = ?",
        blockerId, blockedId,
      );
    },
    async isBlocked(blockerId, blockedId) {
      const row = await first(
        "SELECT 1 AS x FROM blocks WHERE blocker_id = ? AND blocked_id = ?",
        blockerId, blockedId,
      );
      return !!row;
    },
    // A user is "known" if they have a session or have published an item.
    // There is no users table; usernames ride on sessions and items.
    async isKnownUser(userId) {
      const row = await first(
        `SELECT 1 AS x FROM sessions WHERE user_id = ?
         UNION SELECT 1 FROM gallery_items WHERE creator_id = ? LIMIT 1`,
        userId, userId,
      );
      return !!row;
    },

    // --- reports / moderation ---
    async createReport(row) {
      // UNIQUE (item_id, reporter_id): a second report inserts nothing.
      return changed(await run(
        `INSERT OR IGNORE INTO reports
           (id, item_id, reporter_id, reporter_username, reason, status, created_at)
         VALUES (?, ?, ?, ?, ?, 'open', ?)`,
        row.id, row.item_id, row.reporter_id, row.reporter_username,
        row.reason, row.created_at,
      ));
    },
    async countReportsSince(userId, since) {
      const row = await first(
        "SELECT COUNT(*) AS n FROM reports WHERE reporter_id = ? AND created_at >= ?",
        userId, since,
      );
      return row?.n ?? 0;
    },
    async listOpenReports(limit, offset) {
      const [rows, count] = await Promise.all([
        all(
          `SELECT r.id, r.item_id, r.reporter_id, r.reporter_username, r.reason,
                  r.status, r.created_at,
                  g.title AS item_title, g.status AS item_status,
                  g.creator_id, g.creator_username
             FROM reports r
             LEFT JOIN gallery_items g ON g.id = r.item_id
            WHERE r.status = 'open'
            ORDER BY r.created_at ASC, r.rowid ASC LIMIT ? OFFSET ?`,
          limit, offset,
        ),
        first("SELECT COUNT(*) AS n FROM reports WHERE status = 'open'"),
      ]);
      return { rows, total: count?.n ?? 0 };
    },
    getReport(id) {
      return first("SELECT * FROM reports WHERE id = ?", id);
    },
    async dismissReport(id) {
      const row = await first("SELECT status FROM reports WHERE id = ?", id);
      if (!row) return false;
      if (row.status === "open") {
        await run("UPDATE reports SET status = 'dismissed' WHERE id = ?", id);
      }
      return true;
    },
  };

  async function countLikes(itemId) {
    const row = await first("SELECT COUNT(*) AS n FROM likes WHERE item_id = ?", itemId);
    return row?.n ?? 0;
  }

  async function countFollowers(userId) {
    const row = await first(
      "SELECT COUNT(*) AS n FROM follows WHERE followee_id = ?",
      userId,
    );
    return row?.n ?? 0;
  }
}

// List columns exclude payload_base64 so a page never ships model data;
// the payload is fetched per item from the download endpoint.
const GALLERY_SUMMARY_COLUMNS = `g.id, g.creator_id, g.creator_username,
  g.creator_avatar, g.title, g.description, g.thumbnail_png_base64,
  g.thumbnail_size, g.payload_format, g.payload_size, g.status,
  g.created_at, g.updated_at`;

// Per-viewer aggregates. Bind order: viewerId (liked), viewerId (following).
// A null viewer makes both EXISTS checks false, so public reads work.
function galleryAggregates() {
  return `(SELECT COUNT(*) FROM likes l WHERE l.item_id = g.id) AS like_count,
    CASE WHEN EXISTS (
      SELECT 1 FROM likes l WHERE l.item_id = g.id AND l.user_id = ?
    ) THEN 1 ELSE 0 END AS liked_by_me,
    CASE WHEN EXISTS (
      SELECT 1 FROM follows f
       WHERE f.follower_id = ? AND f.followee_id = g.creator_id
    ) THEN 1 ELSE 0 END AS following_creator`;
}
