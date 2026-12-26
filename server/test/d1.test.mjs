// Runs the real D1 SQL against SQLite, so the production store is
// covered and not only the in-memory one. Needs node:sqlite (Node 22.5+).
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createD1Store } from "../src/store-d1.js";

const sqlite = await import("node:sqlite").catch(() => null);

function d1() {
  const db = new sqlite.DatabaseSync(":memory:");
  db.exec(readFileSync(new URL("../schema.sql", import.meta.url), "utf8"));
  const prepare = (sql) => ({
    bind(...binds) {
      const run = () => ({ meta: { changes: Number(db.prepare(sql).run(...binds).changes) } });
      return {
        run: async () => run(),
        first: async () => db.prepare(sql).get(...binds) ?? null,
        all: async () => ({ results: db.prepare(sql).all(...binds) }),
        exec: run,
      };
    },
    all: async () => ({ results: db.prepare(sql).all() }),
    first: async () => db.prepare(sql).get() ?? null,
  });
  return { prepare, batch: async (list) => list.map((s) => s.exec()) };
}

const skip = sqlite ? false : "node:sqlite not available";

test("D1: quotas are enforced inside the insert", { skip }, async () => {
  const store = createD1Store(d1());
  const project = (id) => ({ id, user_id: "u", name: "n", data: "{}", size: 2, created_at: 1, updated_at: 1 });
  assert.equal(await store.createProject(project("a"), 1), 1);
  assert.equal(await store.createProject(project("b"), 1), null);
  assert.equal(await store.listVersions("u", "b"), null);

  const login = (n) => ({ code_hash: `c${n}`, user_code_hash: "x", ip_hash: "ip", expires_at: 100, created_at: 10 });
  assert.equal(await store.createLogin(login(1), { maxPerIp: 1, since: 0 }), true);
  assert.equal(await store.createLogin(login(2), { maxPerIp: 1, since: 0 }), false);

  const item = (id) => ({
    id, creator_id: "u", creator_username: "n", creator_avatar: null, title: "t", description: "",
    thumbnail_png_base64: "x", thumbnail_size: 1, payload_format: "aforge", payload_base64: "e30=",
    payload_size: 2, created_at: 10, updated_at: 10,
  });
  const limit = { maxItems: 5, maxPerDay: 1, since: 0 };
  assert.equal(await store.createGalleryItem(item("g1"), limit), true);
  assert.equal(await store.createGalleryItem(item("g2"), limit), false);

  const report = (id, itemId) => ({ id, item_id: itemId, reporter_id: "r", reporter_username: "n", reason: "x", created_at: 10 });
  assert.equal(await store.createReport(report("r1", "g1"), { max: 1, since: 0 }), true);
  assert.equal(await store.createReport(report("r2", "g9"), { max: 1, since: 0 }), false);

  await store.addLike("z", "g1", 11);
  await store.setGalleryItemStatus("g1", "removed", 12);
  assert.equal((await store.getGalleryItem("g1", null)).like_count, 0);
});

test("D1: a second OAuth callback cannot overwrite the first", { skip }, async () => {
  const store = createD1Store(d1());
  await store.createLogin(
    { code_hash: "c", user_code_hash: "x", ip_hash: null, expires_at: 100, created_at: 1 },
    { maxPerIp: 20, since: 0 },
  );
  await store.setLoginState("c", "s");
  const who = (id) => ({ user_id: id, username: id, avatar: null });
  assert.equal(await store.setPendingIdentity("c", "s", "first", who("a")), true);
  assert.equal(await store.setPendingIdentity("c", "s", "second", who("b")), false);
  assert.equal(await store.addConfirmAttempt("c"), 1);
});
