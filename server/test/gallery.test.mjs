import { test } from "node:test";
import assert from "node:assert/strict";
import { makeServer, jsonInit, login } from "./helpers.mjs";

const PNG_MAGIC = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
const pngBase64 = (extraBytes = 16) =>
  Buffer.from([...PNG_MAGIC, ...new Array(extraBytes).fill(0)]).toString("base64");

function glbBase64(extraBytes = 8) {
  const buf = Buffer.alloc(12 + extraBytes);
  buf.write("glTF", 0, "ascii");
  buf.writeUInt32LE(2, 4); // version
  buf.writeUInt32LE(buf.length, 8); // total length
  return buf.toString("base64");
}

const aforgePayload = (label = "cube") =>
  JSON.stringify({ format: "ainforge/1", label });

function publishBody(overrides = {}) {
  return {
    title: "Cube",
    description: "A cube",
    thumbnail_png_base64: pngBase64(),
    format: "aforge",
    payload: aforgePayload(),
    ...overrides,
  };
}

async function publish(call, token, overrides) {
  const res = await call("/api/gallery", jsonInit("POST", publishBody(overrides), token));
  assert.equal(res.status, 201, await res.clone().text());
  return res.json();
}

// Alice (111, the default Discord user) and Bob (222), both signed in.
async function twoUsers() {
  const server = makeServer();
  const alice = await login(server.call);
  server.discord.user = { id: "222", username: "bob", avatar: null };
  const bob = await login(server.call);
  return { ...server, alice, bob };
}

async function adminUser(server) {
  server.env.ADMIN_DISCORD_ID = "999";
  server.discord.user = { id: "999", username: "kaizen", avatar: null };
  return login(server.call);
}

test("publish aforge + glb, public list newest first, detail, download", async () => {
  const { call, alice } = await twoUsers();

  const first = await publish(call, alice.token, { title: "First" });
  assert.equal(first.creator.username, "alice");
  assert.equal(first.creator.id, "111");
  assert.equal(first.format, "aforge");
  assert.equal(first.like_count, 0);
  assert.equal(first.liked_by_me, false);
  assert.equal(first.status, "visible");
  assert.ok(!("payload_base64" in first), "summary must not ship the payload");

  const second = await publish(call, alice.token, {
    title: "Second",
    format: "glb",
    payload: undefined,
    payload_base64: glbBase64(),
  });
  assert.equal(second.format, "glb");

  // Public: no token needed. Same-second publishes order by insertion.
  const list = await (await call("/api/gallery")).json();
  assert.equal(list.total, 2);
  assert.deepEqual(list.items.map((i) => i.title), ["Second", "First"]);
  assert.equal(list.items[0].thumbnail_png_base64, pngBase64());

  const detail = await (await call(`/api/gallery/${first.id}`)).json();
  assert.equal(detail.title, "First");
  assert.equal(detail.description, "A cube");

  const download = await (await call(`/api/gallery/${first.id}/download`)).json();
  assert.equal(download.format, "aforge");
  assert.equal(download.payload, aforgePayload());
  assert.equal(
    Buffer.from(download.payload_base64, "base64").toString(),
    aforgePayload(),
  );

  const glbDownload = await (await call(`/api/gallery/${second.id}/download`)).json();
  assert.equal(glbDownload.payload_base64, glbBase64());
  assert.ok(!("payload" in glbDownload));
});

test("unauthenticated writes are 401; bad token on public read is 401", async () => {
  const { call, alice } = await twoUsers();
  const item = await publish(call, alice.token);

  assert.equal((await call("/api/gallery", jsonInit("POST", publishBody()))).status, 401);
  assert.equal((await call(`/api/gallery/${item.id}/like`, { method: "POST" })).status, 401);
  assert.equal(
    (await call(`/api/gallery/${item.id}/report`, jsonInit("POST", { reason: "x" }))).status,
    401,
  );
  assert.equal((await call("/api/users/111/follow", { method: "POST" })).status, 401);
  assert.equal((await call("/api/users/111/block", { method: "POST" })).status, 401);
  assert.equal((await call(`/api/gallery/${item.id}`, { method: "DELETE" })).status, 401);
  assert.equal((await call("/api/admin/reports")).status, 401);
  assert.equal(
    (await call("/api/gallery", { headers: { Authorization: "Bearer nope" } })).status,
    401,
  );
});

test("publish validation: title, description, format, thumbnail, payload", async () => {
  const { call, alice } = await twoUsers();
  const post = (body) => call("/api/gallery", jsonInit("POST", body, alice.token));

  assert.equal((await post(publishBody({ title: "" }))).status, 400);
  assert.equal((await post(publishBody({ title: "x".repeat(81) }))).status, 400);
  assert.equal((await post(publishBody({ description: "x".repeat(501) }))).status, 400);
  assert.equal((await post(publishBody({ format: "obj" }))).status, 400);
  assert.equal(
    (await post(publishBody({ thumbnail_png_base64: Buffer.from("not a png!").toString("base64") }))).status,
    400,
  );
  assert.equal((await post(publishBody({ thumbnail_png_base64: "!!!" }))).status, 400);
  assert.equal((await post(publishBody({ payload: "{broken" }))).status, 400);
  assert.equal((await post(publishBody({ payload: "[1,2]" }))).status, 400);
  assert.equal(
    (await post(publishBody({ payload: JSON.stringify({ format: 42 }) }))).status,
    400,
  );
  // GLB: bad magic, wrong version, wrong length field.
  const badMagic = Buffer.alloc(12);
  badMagic.writeUInt32LE(2, 4);
  badMagic.writeUInt32LE(12, 8);
  assert.equal(
    (await post(publishBody({ format: "glb", payload: undefined, payload_base64: badMagic.toString("base64") }))).status,
    400,
  );
  const badVersion = Buffer.from(glbBase64(), "base64");
  badVersion.writeUInt32LE(1, 4);
  assert.equal(
    (await post(publishBody({ format: "glb", payload: undefined, payload_base64: badVersion.toString("base64") }))).status,
    400,
  );
  const badLength = Buffer.from(glbBase64(), "base64");
  badLength.writeUInt32LE(999, 8);
  assert.equal(
    (await post(publishBody({ format: "glb", payload: undefined, payload_base64: badLength.toString("base64") }))).status,
    400,
  );
  // Boundary values pass.
  assert.equal((await post(publishBody({ title: "x".repeat(80) }))).status, 201);
});

test("size caps: thumbnail over 256 KiB and payload over 512 KiB are 413", async () => {
  const { call, alice } = await twoUsers();
  const post = (body) => call("/api/gallery", jsonInit("POST", body, alice.token));

  const bigThumb = Buffer.alloc(256 * 1024 + 1);
  PNG_MAGIC.forEach((b, i) => { bigThumb[i] = b; });
  const thumbRes = await post(publishBody({ thumbnail_png_base64: bigThumb.toString("base64") }));
  assert.equal(thumbRes.status, 413);
  assert.equal((await thumbRes.json()).error, "thumbnail_too_large");

  const bigPayload = JSON.stringify({ format: "ainforge/1", blob: "x".repeat(512 * 1024) });
  const payloadRes = await post(publishBody({ payload: bigPayload }));
  assert.equal(payloadRes.status, 413);
  assert.equal((await payloadRes.json()).error, "payload_too_large");

  const bigGlb = Buffer.alloc(512 * 1024 + 12);
  bigGlb.write("glTF", 0, "ascii");
  bigGlb.writeUInt32LE(2, 4);
  bigGlb.writeUInt32LE(bigGlb.length, 8);
  assert.equal(
    (await post(publishBody({
      format: "glb", payload: undefined, payload_base64: bigGlb.toString("base64"),
    }))).status,
    413,
  );
});

test("list pagination: limit/offset/total, clamp, invalid is 400", async () => {
  const { call, clock, alice } = await twoUsers();
  for (let i = 0; i < 5; i++) await publish(call, alice.token, { title: `Item ${i}` });
  clock.t += 0; // all same second; insertion order decides

  const page1 = await (await call("/api/gallery?limit=2&offset=0")).json();
  assert.equal(page1.total, 5);
  assert.equal(page1.limit, 2);
  assert.deepEqual(page1.items.map((i) => i.title), ["Item 4", "Item 3"]);

  const page3 = await (await call("/api/gallery?limit=2&offset=4")).json();
  assert.deepEqual(page3.items.map((i) => i.title), ["Item 0"]);

  const clamped = await (await call("/api/gallery?limit=500")).json();
  assert.equal(clamped.limit, 50);
  assert.equal(clamped.items.length, 5);

  assert.equal((await call("/api/gallery?limit=0")).status, 400);
  assert.equal((await call("/api/gallery?limit=abc")).status, 400);
  assert.equal((await call("/api/gallery?offset=-1")).status, 400);
});

test("like/unlike is idempotent and liked_by_me is per viewer", async () => {
  const { call, alice, bob } = await twoUsers();
  const item = await publish(call, alice.token);

  const like = () => call(`/api/gallery/${item.id}/like`, jsonInit("POST", undefined, bob.token));
  assert.deepEqual(await (await like()).json(), { liked: true, like_count: 1 });
  assert.deepEqual(await (await like()).json(), { liked: true, like_count: 1 });

  const bobList = await (await call("/api/gallery", jsonInit("GET", undefined, bob.token))).json();
  assert.equal(bobList.items[0].liked_by_me, true);
  assert.equal(bobList.items[0].like_count, 1);
  const anonList = await (await call("/api/gallery")).json();
  assert.equal(anonList.items[0].liked_by_me, false);
  assert.equal(anonList.items[0].like_count, 1);

  const unlike = () =>
    call(`/api/gallery/${item.id}/like`, jsonInit("DELETE", undefined, bob.token));
  assert.deepEqual(await (await unlike()).json(), { liked: false, like_count: 0 });
  assert.deepEqual(await (await unlike()).json(), { liked: false, like_count: 0 });

  assert.equal(
    (await call("/api/gallery/nope/like", jsonInit("POST", undefined, bob.token))).status,
    404,
  );
});

test("follow/unfollow idempotent, no self-follow, unknown user 404", async () => {
  const { call, alice, bob } = await twoUsers();
  await publish(call, alice.token);

  const follow = () => call("/api/users/111/follow", jsonInit("POST", undefined, bob.token));
  assert.deepEqual(await (await follow()).json(), {
    user_id: "111", following: true, follower_count: 1,
  });
  assert.equal((await (await follow()).json()).follower_count, 1);

  const list = await (await call("/api/gallery", jsonInit("GET", undefined, bob.token))).json();
  assert.equal(list.items[0].following_creator, true);

  assert.equal(
    (await call("/api/users/111/follow", jsonInit("POST", undefined, alice.token))).status,
    400,
  );
  assert.equal(
    (await call("/api/users/424242/follow", jsonInit("POST", undefined, bob.token))).status,
    404,
  );

  const unfollow = () =>
    call("/api/users/111/follow", jsonInit("DELETE", undefined, bob.token));
  assert.deepEqual(await (await unfollow()).json(), {
    user_id: "111", following: false, follower_count: 0,
  });
  assert.equal((await (await unfollow()).json()).follower_count, 0);
});

test("report: one per user per item, no own item, reason caps", async () => {
  const { call, alice, bob } = await twoUsers();
  const item = await publish(call, alice.token);
  const report = (token, reason) =>
    call(`/api/gallery/${item.id}/report`, jsonInit("POST", { reason }, token));

  const res = await report(bob.token, "spam");
  assert.equal(res.status, 201);
  assert.equal((await res.json()).status, "open");
  assert.equal((await report(bob.token, "spam again")).status, 409);
  assert.equal((await report(alice.token, "mine")).status, 400);
  assert.equal((await report(bob.token, "")).status, 400);
  assert.equal((await report(bob.token, "x".repeat(501))).status, 400);
  assert.equal(
    (await call("/api/gallery/nope/report", jsonInit("POST", { reason: "x" }, bob.token))).status,
    404,
  );
});

test("block filters list/detail/download, unfollows, unblock restores", async () => {
  const server = await twoUsers();
  const { call, alice, bob } = server;
  const item = await publish(call, alice.token, { title: "Alice item" });
  await call("/api/users/111/follow", jsonInit("POST", undefined, bob.token));

  assert.equal(
    (await call("/api/users/222/block", jsonInit("POST", undefined, bob.token))).status,
    400,
  );
  const blockRes = await call("/api/users/111/block", jsonInit("POST", undefined, bob.token));
  assert.deepEqual(await blockRes.json(), { user_id: "111", blocked: true });

  const bobList = await (await call("/api/gallery", jsonInit("GET", undefined, bob.token))).json();
  assert.equal(bobList.total, 0);
  assert.equal(
    (await call(`/api/gallery/${item.id}`, jsonInit("GET", undefined, bob.token))).status,
    404,
  );
  assert.equal(
    (await call(`/api/gallery/${item.id}/download`, jsonInit("GET", undefined, bob.token))).status,
    404,
  );
  // Still public for everyone else.
  assert.equal((await (await call("/api/gallery")).json()).total, 1);

  // Blocking unfollowed Alice, and following her while blocked is refused.
  assert.equal(
    (await call("/api/users/111/follow", jsonInit("POST", undefined, bob.token))).status,
    403,
  );
  await call("/api/users/111/block", jsonInit("DELETE", undefined, bob.token));
  const after = await (await call("/api/gallery", jsonInit("GET", undefined, bob.token))).json();
  assert.equal(after.total, 1);
  assert.equal(after.items[0].following_creator, false);
});

test("delete own item works, deleting another user's is 403", async () => {
  const { call, alice, bob } = await twoUsers();
  const item = await publish(call, alice.token);

  assert.equal(
    (await call(`/api/gallery/${item.id}`, jsonInit("DELETE", undefined, bob.token))).status,
    403,
  );
  assert.equal((await call(`/api/gallery/${item.id}`)).status, 200);

  assert.equal(
    (await call(`/api/gallery/${item.id}`, jsonInit("DELETE", undefined, alice.token))).status,
    200,
  );
  assert.equal((await call(`/api/gallery/${item.id}`)).status, 404);
  assert.equal((await call(`/api/gallery/${item.id}/download`)).status, 404);
  assert.equal(
    (await call(`/api/gallery/${item.id}`, jsonInit("DELETE", undefined, alice.token))).status,
    404,
  );
});

test("moderation: admin-only queue, hide/unhide/remove", async () => {
  const server = await twoUsers();
  const { call, alice, bob } = server;
  const item = await publish(call, alice.token, { title: "Reported" });
  await call(`/api/gallery/${item.id}/report`, jsonInit("POST", { reason: "spam" }, bob.token));

  // Non-admin (and placeholder admin config) cannot moderate.
  assert.equal(
    (await call("/api/admin/reports", jsonInit("GET", undefined, bob.token))).status,
    403,
  );
  assert.equal(
    (await call(`/api/admin/gallery/${item.id}/hide`, jsonInit("POST", undefined, bob.token))).status,
    403,
  );

  const admin = await adminUser(server);
  const queue = await (await call("/api/admin/reports", jsonInit("GET", undefined, admin.token))).json();
  assert.equal(queue.total, 1);
  assert.equal(queue.reports[0].item_title, "Reported");
  assert.equal(queue.reports[0].reporter.username, "bob");
  assert.equal(queue.reports[0].reason, "spam");

  const hide = await call(
    `/api/admin/gallery/${item.id}/hide`,
    jsonInit("POST", undefined, admin.token),
  );
  assert.deepEqual(await hide.json(), { id: item.id, status: "hidden" });
  assert.equal((await (await call("/api/gallery")).json()).total, 0);
  assert.equal((await call(`/api/gallery/${item.id}`)).status, 404);
  // Owner still sees it, marked hidden; likes on hidden items are 404.
  const ownerView = await (
    await call(`/api/gallery/${item.id}`, jsonInit("GET", undefined, alice.token))
  ).json();
  assert.equal(ownerView.status, "hidden");
  assert.equal(
    (await call(`/api/gallery/${item.id}/like`, jsonInit("POST", undefined, bob.token))).status,
    404,
  );
  // Hiding actioned the report: queue is empty.
  const queueAfter = await (
    await call("/api/admin/reports", jsonInit("GET", undefined, admin.token))
  ).json();
  assert.equal(queueAfter.total, 0);

  await call(`/api/admin/gallery/${item.id}/unhide`, jsonInit("POST", undefined, admin.token));
  assert.equal((await (await call("/api/gallery")).json()).total, 1);

  const remove = await call(
    `/api/admin/gallery/${item.id}/remove`,
    jsonInit("POST", undefined, admin.token),
  );
  assert.deepEqual(await remove.json(), { id: item.id, status: "removed" });
  assert.equal((await (await call("/api/gallery")).json()).total, 0);
  assert.equal(
    (await call(`/api/gallery/${item.id}/download`, jsonInit("GET", undefined, alice.token))).status,
    404,
  );
  assert.equal(
    (await call(`/api/admin/gallery/${item.id}/unhide`, jsonInit("POST", undefined, admin.token))).status,
    409,
  );
  assert.equal(
    (await call("/api/admin/gallery/nope/hide", jsonInit("POST", undefined, admin.token))).status,
    404,
  );
});

test("admin placeholder config keeps moderation closed", async () => {
  const server = makeServer();
  server.env.ADMIN_DISCORD_ID = "REPLACE_WITH_KAIZEN_DISCORD_ID";
  const { token } = await login(server.call);
  assert.equal(
    (await server.call("/api/admin/reports", jsonInit("GET", undefined, token))).status,
    403,
  );
});

test("dismiss report: queue empties, item stays visible, idempotent", async () => {
  const server = await twoUsers();
  const { call, alice, bob } = server;
  const item = await publish(call, alice.token);
  const report = await (
    await call(`/api/gallery/${item.id}/report`, jsonInit("POST", { reason: "meh" }, bob.token))
  ).json();
  const admin = await adminUser(server);

  const dismiss = () =>
    call(`/api/admin/reports/${report.id}/dismiss`, jsonInit("POST", undefined, admin.token));
  assert.deepEqual(await (await dismiss()).json(), {
    ok: true, id: report.id, status: "dismissed",
  });
  assert.equal((await (await dismiss()).json()).status, "dismissed");
  assert.equal((await (await call("/api/gallery")).json()).total, 1);
  assert.equal(
    (await call("/api/admin/reports/nope/dismiss", jsonInit("POST", undefined, admin.token))).status,
    404,
  );
  assert.equal(
    (await call(`/api/admin/reports/${report.id}/dismiss`, jsonInit("POST", undefined, bob.token))).status,
    403,
  );
});

test("daily publish cap: 5 per rolling 24 h, then 429", async () => {
  const { call, clock, alice } = await twoUsers();
  for (let i = 0; i < 5; i++) await publish(call, alice.token, { title: `Day ${i}` });
  const sixth = await call("/api/gallery", jsonInit("POST", publishBody(), alice.token));
  assert.equal(sixth.status, 429);
  assert.equal((await sixth.json()).error, "rate_limited");

  clock.t += 24 * 60 * 60 + 1;
  await publish(call, alice.token, { title: "Next day" });
});

test("per-user cap: 21st live item is 403 quota_exceeded", async () => {
  const { call, clock, alice } = await twoUsers();
  for (let batch = 0; batch < 4; batch++) {
    for (let i = 0; i < 5; i++) {
      await publish(call, alice.token, { title: `B${batch}-${i}` });
    }
    clock.t += 24 * 60 * 60 + 1;
  }
  const res = await call("/api/gallery", jsonInit("POST", publishBody(), alice.token));
  assert.equal(res.status, 403);
  assert.equal((await res.json()).error, "quota_exceeded");
});

test("daily report cap: 10 per rolling 24 h, then 429", async () => {
  const { call, clock, alice, bob } = await twoUsers();
  const items = [];
  for (let i = 0; i < 11; i++) {
    if (i > 0 && i % 5 === 0) clock.t += 24 * 60 * 60 + 1;
    items.push(await publish(call, alice.token, { title: `R${i}` }));
  }
  for (let i = 0; i < 10; i++) {
    const res = await call(
      `/api/gallery/${items[i].id}/report`,
      jsonInit("POST", { reason: "spam" }, bob.token),
    );
    assert.equal(res.status, 201, `report ${i}`);
  }
  const eleventh = await call(
    `/api/gallery/${items[10].id}/report`,
    jsonInit("POST", { reason: "spam" }, bob.token),
  );
  assert.equal(eleventh.status, 429);
});
