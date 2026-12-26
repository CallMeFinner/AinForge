//! AinForge cloud account and project sync (Phase 1B).
//!
//! Sign-in is a device-code style flow: the app asks the server
//! for a login code, opens the returned Discord login URL in the
//! system browser, and polls until the server hands back a
//! session token. The Discord client *secret* lives only on the
//! server; the app never sees it. The one direct Discord fetch
//! is the public avatar image from the CDN (see avatar.rs),
//! which needs no token and carries no account data.
//!
//! Everything network-shaped runs on background threads and
//! reports back through an mpsc channel that the UI drains once
//! per frame, so a slow or dead connection can never freeze the
//! editor. Signed-out (guest) local editing does not depend on
//! any of this: no session file, no threads doing work, and the
//! local autosave/projects paths are untouched.
//!
//! The session token is stored in `session.json` in the app's
//! private storage, written atomically, and is never logged.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::avatar::{self, AvatarImage};

/// Cloud API base. All endpoints hang off this origin.
pub const BASE_URL: &str = "https://ainforge.kaizenkurosakiyt.workers.dev";
/// Discord application client ID. This is a *public* identifier
/// (it appears in every OAuth login URL); the matching client
/// secret exists only on the server and must never ship in the
/// app. Kept here for reference/support; the server builds the
/// actual login URL.
pub const DISCORD_CLIENT_ID: &str = "1017696251510272060";
/// Server quotas, shown in the UI so limits are visible before
/// they bite. The server is still the authority (403/413).
pub const MAX_CLOUD_PROJECTS: usize = 50;
pub const MAX_CLOUD_PROJECT_BYTES: usize = 1024 * 1024; // 1 MiB
/// Gallery caps, mirroring server/src/handler.js. The server is
/// still the authority; the app checks first so publish fails
/// with a plain reason instead of a round trip.
pub const MAX_GALLERY_ITEMS_PER_USER: usize = 20;
pub const MAX_GALLERY_PUBLISHES_PER_DAY: usize = 5;
pub const MAX_GALLERY_THUMBNAIL_BYTES: usize = 256 * 1024;
pub const MAX_GALLERY_PAYLOAD_BYTES: usize = 512 * 1024;
pub const GALLERY_PAGE_LIMIT: usize = 20;

/// Server session lifetime, mirroring `SESSION_TTL_SECONDS`
/// in server/src/handler.js (30 days). The poll reply does
/// not carry the expiry yet, so a fresh sign-in stamps
/// `now + SESSION_TTL_SECONDS` locally: the server created
/// the session moments earlier (inside the 10-minute login
/// window), so the local stamp is never early, at most a
/// few minutes late — and the launch `/api/me` check still
/// catches a token the server has already dropped. If the
/// server starts sending `expires_at`/`expires_in`, that
/// wins over this mirror (see `parse_poll_at`).
pub const SESSION_TTL_SECONDS: i64 = 30 * 24 * 60 * 60;

const POLL_INTERVAL: Duration = Duration::from_secs(2);
/// Whole-request ceiling. Generous for a 1 MiB upload on a slow
/// phone connection, short enough that "offline" surfaces.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
/// Response body ceiling: a 1 MiB project plus JSON escaping
/// overhead, with headroom. Anything bigger is not our API.
const MAX_RESPONSE_BYTES: u64 = 8 * 1024 * 1024;

// -- types ---------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct User {
    #[serde(deserialize_with = "flex_string")]
    pub id: String,
    pub username: String,
    #[serde(default)]
    pub avatar: Option<String>,
}

impl User {
    /// First letter of the username, for the avatar circle.
    pub fn initial(&self) -> String {
        self.username
            .chars()
            .next()
            .map(|c| c.to_uppercase().collect())
            .unwrap_or_else(|| "?".to_string())
    }
}

/// A signed-in session. `Debug` is implemented by hand so the
/// token can never end up in a log line by accident.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Session {
    pub token: String,
    pub user: User,
    /// Epoch seconds when the server stops accepting the
    /// token, when known. `None` in session files written
    /// before this field existed: those load normally and
    /// the launch `/api/me` validation decides (a 401 there
    /// is the expired/revoked signal), so an old file is
    /// never declared expired on a guess.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<i64>,
}

impl std::fmt::Debug for Session {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Session")
            .field("token", &"<redacted>")
            .field("user", &self.user)
            .field("expires_at", &self.expires_at)
            .finish()
    }
}

/// Wall-clock epoch seconds for expiry checks. A clock set
/// before 1970 yields 0, which can only make a session look
/// younger, never falsely expired.
pub fn now_epoch_seconds() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs() as i64)
        .unwrap_or(0)
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct CloudProject {
    #[serde(deserialize_with = "flex_string")]
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub size: u64,
    #[serde(default, deserialize_with = "flex_string_opt")]
    pub updated_at: String,
}

/// One kept version of a cloud project (server keeps the
/// last 5). `updated_at` is epoch seconds as text.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct ProjectVersion {
    pub version: u64,
    #[serde(default)]
    pub size: u64,
    #[serde(default, deserialize_with = "flex_string_opt")]
    pub updated_at: String,
}

/// A downloaded cloud project: `data` is the `.aforge` JSON text,
/// still to be validated by `forge_core::project::load_json`
/// before it touches the editor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DownloadedProject {
    pub id: String,
    pub name: String,
    pub data: String,
    /// Server version of `data`; sent back when saving over it.
    pub version: Option<u64>,
}

/// Public gallery creator. Username/avatar only — the server
/// never exposes email, and there are no direct messages.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct GalleryCreator {
    #[serde(deserialize_with = "flex_string")]
    pub id: String,
    pub username: String,
    #[serde(default)]
    pub avatar: Option<String>,
}

/// One public gallery model. The thumbnail arrives inline as
/// base64 PNG in the summary; it is decoded on the background
/// thread (one at a time, so decode work is capped) and only
/// the pixels are kept. `None` thumbnail = missing/damaged
/// image; the UI draws a placeholder, the item still works.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GalleryItem {
    pub id: String,
    pub title: String,
    pub description: String,
    /// "aforge" or "glb".
    pub format: String,
    pub payload_size: u64,
    pub status: String,
    pub creator: GalleryCreator,
    pub like_count: u64,
    pub liked_by_me: bool,
    pub following_creator: bool,
    /// Epoch seconds as text (server shape).
    pub created_at: String,
    pub thumbnail: Option<AvatarImage>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GalleryPage {
    pub items: Vec<GalleryItem>,
    pub total: u64,
    pub limit: u64,
    pub offset: u64,
}

/// Downloaded gallery payload. `.aforge` arrives as JSON text
/// ready for `forge_core::project::load_json`; GLB arrives as
/// bytes the app can save but not import yet.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GalleryDownload {
    pub id: String,
    pub format: String,
    pub payload: Option<String>,
    pub glb_bytes: Option<Vec<u8>>,
    pub payload_size: u64,
}

/// One open moderation report (admin queue only).
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct AdminReport {
    #[serde(deserialize_with = "flex_string")]
    pub id: String,
    #[serde(deserialize_with = "flex_string")]
    pub item_id: String,
    #[serde(default)]
    pub item_title: String,
    #[serde(default)]
    pub item_status: String,
    pub creator: GalleryCreator,
    pub reporter: GalleryCreator,
    pub reason: String,
    #[serde(default)]
    pub status: String,
    #[serde(default, deserialize_with = "flex_string_opt")]
    pub created_at: String,
}

/// Plain-language cloud failure. The UI shows `Display` as-is;
/// the variants let it react (401 signs out, 404 unlinks, …).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CloudError {
    /// 401: token missing/expired/revoked.
    Unauthorized,
    /// 410: login code expired before sign-in finished.
    LoginExpired,
    /// Any other HTTP status, with a plain message.
    Http { status: u16, message: String },
    /// No usable connection (offline, DNS, TLS, timeout).
    Network(String),
    /// Server answered, but not in the documented shape.
    BadResponse(String),
}

impl std::fmt::Display for CloudError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CloudError::Unauthorized => {
                write!(
                    f,
                    "Session expired — sign in again. Local projects still work."
                )
            }
            CloudError::LoginExpired => {
                write!(
                    f,
                    "Sign-in timed out. Tap Sign in with Discord to try again."
                )
            }
            CloudError::Http { message, .. } => write!(f, "{message}"),
            CloudError::Network(message) => write!(f, "{message}"),
            CloudError::BadResponse(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for CloudError {}

impl CloudError {
    pub fn is_unauthorized(&self) -> bool {
        matches!(self, CloudError::Unauthorized)
    }

    pub fn is_not_found(&self) -> bool {
        matches!(self, CloudError::Http { status: 404, .. })
    }

    /// The cloud copy changed since this device last read it.
    pub fn is_conflict(&self) -> bool {
        matches!(self, CloudError::Http { status: 409, message } if message == "version_conflict")
    }
}

/// IDs and timestamps may arrive as JSON strings or numbers
/// depending on the server's storage; accept both, keep text.
fn flex_string<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = serde_json::Value::deserialize(deserializer)?;
    Ok(value_to_string(&value))
}

fn flex_string_opt<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = Option::<serde_json::Value>::deserialize(deserializer)?;
    Ok(value.as_ref().map(value_to_string).unwrap_or_default())
}

fn value_to_string(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::String(text) => text.clone(),
        serde_json::Value::Null => String::new(),
        other => other.to_string(),
    }
}

// -- URLs ----------------------------------------------------------

fn url_for(path: &str) -> String {
    format!("{BASE_URL}{path}")
}

/// `/api/projects/<id>` with the id percent-encoded as one path
/// segment, so an id can never escape into another route.
fn project_path(id: &str) -> String {
    format!("/api/projects/{}", encode_segment(id))
}

fn gallery_path(id: &str) -> String {
    format!("/api/gallery/{}", encode_segment(id))
}

fn user_action_path(id: &str, action: &str) -> String {
    format!("/api/users/{}/{action}", encode_segment(id))
}

fn encode_segment(segment: &str) -> String {
    let mut out = String::with_capacity(segment.len());
    for byte in segment.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(byte as char)
            }
            _ => out.push_str(&format!("%{byte:02X}")),
        }
    }
    out
}

/// Only ever hand an https URL to the system browser.
pub fn is_https_url(url: &str) -> bool {
    url.starts_with("https://") && url.len() > "https://".len()
}

// -- response parsing (pure, unit-tested) --------------------------

#[derive(Debug, PartialEq, Eq)]
struct LoginCode {
    code: String,
    user_code: String,
    login_url: String,
    expires_in: u64,
}

fn parse_login_code(body: &str) -> Result<LoginCode, CloudError> {
    #[derive(Deserialize)]
    struct Raw {
        code: String,
        #[serde(default)]
        user_code: String,
        login_url: String,
        #[serde(default)]
        expires_in: u64,
    }
    let raw: Raw = serde_json::from_str(body)
        .map_err(|_| bad_response("The server sent an unexpected sign-in reply."))?;
    if raw.code.is_empty() || !is_https_url(&raw.login_url) {
        return Err(bad_response("The server sent an unexpected sign-in reply."));
    }
    Ok(LoginCode {
        code: raw.code,
        user_code: raw.user_code,
        login_url: raw.login_url,
        // A missing/zero expiry still gets a sane polling window.
        expires_in: if raw.expires_in == 0 {
            300
        } else {
            raw.expires_in.min(3600)
        },
    })
}

#[derive(Debug, PartialEq, Eq)]
enum PollOutcome {
    Pending,
    Done(Session),
}

fn parse_poll(status: u16, body: &str) -> Result<PollOutcome, CloudError> {
    parse_poll_at(status, body, now_epoch_seconds())
}

/// `now` is injected so the expiry stamp is unit-testable.
/// Expiry precedence: a server-sent `expires_at` (epoch
/// seconds), then `expires_in` (seconds from now), then the
/// local [`SESSION_TTL_SECONDS`] mirror — the current server
/// sends neither field.
fn parse_poll_at(status: u16, body: &str, now: i64) -> Result<PollOutcome, CloudError> {
    if status == 410 {
        return Err(CloudError::LoginExpired);
    }
    if !(200..300).contains(&status) {
        return Err(map_http_error(status, body));
    }
    #[derive(Deserialize)]
    struct Raw {
        status: String,
        #[serde(default)]
        token: Option<String>,
        #[serde(default)]
        user: Option<User>,
        #[serde(default)]
        expires_at: Option<i64>,
        #[serde(default)]
        expires_in: Option<i64>,
    }
    let raw: Raw = serde_json::from_str(body)
        .map_err(|_| bad_response("The server sent an unexpected sign-in reply."))?;
    match raw.status.as_str() {
        "pending" => Ok(PollOutcome::Pending),
        "ok" => match (raw.token, raw.user) {
            (Some(token), Some(user)) if !token.trim().is_empty() => {
                let expires_at = match (raw.expires_at, raw.expires_in) {
                    (Some(at), _) if at > 0 => at,
                    (_, Some(seconds)) if seconds > 0 => {
                        now.saturating_add(seconds.min(366 * 24 * 60 * 60))
                    }
                    _ => now.saturating_add(SESSION_TTL_SECONDS),
                };
                Ok(PollOutcome::Done(Session {
                    token,
                    user,
                    expires_at: Some(expires_at),
                }))
            }
            _ => Err(bad_response("The server sent an unexpected sign-in reply.")),
        },
        _ => Err(bad_response("The server sent an unexpected sign-in reply.")),
    }
}

/// `GET /api/me` may wrap the user (`{user: {...}}`) or return it
/// directly; accept both.
fn parse_me(body: &str) -> Result<User, CloudError> {
    #[derive(Deserialize)]
    struct Wrapped {
        user: User,
    }
    if let Ok(wrapped) = serde_json::from_str::<Wrapped>(body) {
        return Ok(wrapped.user);
    }
    serde_json::from_str::<User>(body)
        .map_err(|_| bad_response("The server sent an unexpected account reply."))
}

/// `GET /api/projects` is a bare array; a `{projects: [...]}`
/// wrapper is accepted too so a server-side shape tweak does not
/// break the app.
fn parse_project_list(body: &str) -> Result<Vec<CloudProject>, CloudError> {
    if let Ok(list) = serde_json::from_str::<Vec<CloudProject>>(body) {
        return Ok(list);
    }
    #[derive(Deserialize)]
    struct Wrapped {
        projects: Vec<CloudProject>,
    }
    serde_json::from_str::<Wrapped>(body)
        .map(|wrapped| wrapped.projects)
        .map_err(|_| bad_response("The server sent an unexpected project list."))
}

fn parse_project(body: &str) -> Result<DownloadedProject, CloudError> {
    #[derive(Deserialize)]
    struct Raw {
        #[serde(deserialize_with = "flex_string")]
        id: String,
        name: String,
        data: serde_json::Value,
        #[serde(default)]
        version: Option<u64>,
    }
    let raw: Raw = serde_json::from_str(body)
        .map_err(|_| bad_response("The server sent an unexpected project reply."))?;
    // `data` is the .aforge JSON text. If the server ever stores
    // it as a JSON object instead, re-serialize to the same text
    // the validated loader expects.
    let data = match raw.data {
        serde_json::Value::String(text) => text,
        other => other.to_string(),
    };
    Ok(DownloadedProject {
        id: raw.id,
        name: raw.name,
        data,
        version: raw.version,
    })
}

fn parse_versions(body: &str) -> Result<Vec<ProjectVersion>, CloudError> {
    if let Ok(list) = serde_json::from_str::<Vec<ProjectVersion>>(body) {
        return Ok(list);
    }
    #[derive(Deserialize)]
    struct Wrapped {
        versions: Vec<ProjectVersion>,
    }
    serde_json::from_str::<Wrapped>(body)
        .map(|wrapped| wrapped.versions)
        .map_err(|_| bad_response("The server sent an unexpected version list."))
}

fn parse_created_id(body: &str) -> Result<String, CloudError> {
    #[derive(Deserialize)]
    struct Raw {
        #[serde(deserialize_with = "flex_string")]
        id: String,
    }
    serde_json::from_str::<Raw>(body)
        .map(|raw| raw.id)
        .map_err(|_| bad_response("The server saved the project but sent no id back."))
}

/// The `version` field of a create/update reply, if any.
fn parse_version(body: &str) -> Option<u64> {
    serde_json::from_str::<serde_json::Value>(body)
        .ok()?
        .get("version")?
        .as_u64()
}

fn bad_response(message: &str) -> CloudError {
    CloudError::BadResponse(message.to_string())
}

#[derive(Deserialize)]
struct RawGalleryItem {
    #[serde(deserialize_with = "flex_string")]
    id: String,
    title: String,
    #[serde(default)]
    description: String,
    #[serde(default)]
    thumbnail_png_base64: Option<String>,
    format: String,
    #[serde(default)]
    payload_size: u64,
    #[serde(default)]
    status: String,
    creator: GalleryCreator,
    #[serde(default)]
    like_count: u64,
    #[serde(default)]
    liked_by_me: bool,
    #[serde(default)]
    following_creator: bool,
    #[serde(default, deserialize_with = "flex_string_opt")]
    created_at: String,
}

impl RawGalleryItem {
    fn into_item(self) -> GalleryItem {
        // Decode here, on the background thread that fetched
        // the page: sequential, capped by the byte/dimension
        // limits in avatar::decode_png, never on the UI thread.
        let thumbnail = self.thumbnail_png_base64.as_deref().and_then(|text| {
            use base64::Engine as _;
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(text)
                .ok()?;
            if bytes.len() > MAX_GALLERY_THUMBNAIL_BYTES {
                return None;
            }
            avatar::decode_png(&bytes).ok()
        });
        GalleryItem {
            id: self.id,
            title: self.title,
            description: self.description,
            format: self.format,
            payload_size: self.payload_size,
            status: self.status,
            creator: self.creator,
            like_count: self.like_count,
            liked_by_me: self.liked_by_me,
            following_creator: self.following_creator,
            created_at: self.created_at,
            thumbnail,
        }
    }
}

fn parse_gallery_page(body: &str) -> Result<GalleryPage, CloudError> {
    #[derive(Deserialize)]
    struct Raw {
        items: Vec<RawGalleryItem>,
        #[serde(default)]
        total: u64,
        #[serde(default)]
        limit: u64,
        #[serde(default)]
        offset: u64,
    }
    let raw: Raw = serde_json::from_str(body)
        .map_err(|_| bad_response("The server sent an unexpected gallery reply."))?;
    Ok(GalleryPage {
        items: raw
            .items
            .into_iter()
            .map(RawGalleryItem::into_item)
            .collect(),
        total: raw.total,
        limit: raw.limit,
        offset: raw.offset,
    })
}

fn parse_gallery_item(body: &str) -> Result<GalleryItem, CloudError> {
    serde_json::from_str::<RawGalleryItem>(body)
        .map(RawGalleryItem::into_item)
        .map_err(|_| bad_response("The server sent an unexpected gallery reply."))
}

fn parse_gallery_download(body: &str) -> Result<GalleryDownload, CloudError> {
    use base64::Engine as _;
    #[derive(Deserialize)]
    struct Raw {
        #[serde(deserialize_with = "flex_string")]
        id: String,
        format: String,
        #[serde(default)]
        payload: Option<String>,
        #[serde(default)]
        payload_base64: Option<String>,
        #[serde(default)]
        payload_size: u64,
    }
    let raw: Raw = serde_json::from_str(body)
        .map_err(|_| bad_response("The server sent an unexpected download reply."))?;
    let decoded = raw.payload_base64.as_deref().and_then(|text| {
        base64::engine::general_purpose::STANDARD
            .decode(text)
            .ok()
            .filter(|bytes| bytes.len() <= MAX_GALLERY_PAYLOAD_BYTES)
    });
    match raw.format.as_str() {
        "aforge" => {
            let payload = raw
                .payload
                .filter(|text| text.len() <= MAX_GALLERY_PAYLOAD_BYTES)
                .or_else(|| decoded.and_then(|bytes| String::from_utf8(bytes).ok()));
            match payload {
                Some(payload) => Ok(GalleryDownload {
                    id: raw.id,
                    format: raw.format,
                    payload: Some(payload),
                    glb_bytes: None,
                    payload_size: raw.payload_size,
                }),
                None => Err(bad_response("The downloaded model was damaged.")),
            }
        }
        "glb" => match decoded {
            Some(bytes) => Ok(GalleryDownload {
                id: raw.id,
                format: raw.format,
                payload: None,
                glb_bytes: Some(bytes),
                payload_size: raw.payload_size,
            }),
            None => Err(bad_response("The downloaded model was damaged.")),
        },
        _ => Err(bad_response("That gallery format is not supported yet.")),
    }
}

fn parse_admin_reports(body: &str) -> Result<Vec<AdminReport>, CloudError> {
    #[derive(Deserialize)]
    struct Raw {
        reports: Vec<AdminReport>,
    }
    serde_json::from_str::<Raw>(body)
        .map(|raw| raw.reports)
        .map_err(|_| bad_response("The server sent an unexpected moderation reply."))
}

fn server_error_code(body: &str) -> Option<String> {
    serde_json::from_str::<serde_json::Value>(body)
        .ok()
        .and_then(|value| {
            value
                .get("error")
                .and_then(|v| v.as_str())
                .map(str::to_string)
        })
        .filter(|text| !text.trim().is_empty() && text.len() <= 80)
}

/// Gallery failures in plain words. Known server codes get
/// exact wording with the real caps; anything else shows the
/// server's own error text, so "not deployed yet" is never
/// claimed when the server actually said something else.
/// `context` is "publish" / "report" for the daily-limit text.
fn map_gallery_error(status: u16, body: &str, context: &str) -> CloudError {
    if status == 401 {
        return CloudError::Unauthorized;
    }
    let code = server_error_code(body).unwrap_or_default();
    let message = match code.as_str() {
        "quota_exceeded" => format!(
 "Gallery full: max {MAX_GALLERY_ITEMS_PER_USER} published models per account. Delete one of yours, then publish again."
        ),
        "rate_limited" if context == "report" => {
            "Daily report limit reached (10 per day). Try again tomorrow.".to_string()
        }
        "rate_limited" => format!(
 "Daily publish limit reached ({MAX_GALLERY_PUBLISHES_PER_DAY} per day). Try again tomorrow."
        ),
        "thumbnail_too_large" => format!(
            "Thumbnail is over {} KiB — publish stopped before upload.",
            MAX_GALLERY_THUMBNAIL_BYTES / 1024
        ),
        "payload_too_large" => format!(
 "Project is over {} KiB — too large to publish. Embedded textures count toward the limit.",
            MAX_GALLERY_PAYLOAD_BYTES / 1024
        ),
        "invalid_title" => "Title must be 1-80 characters.".to_string(),
        "invalid_description" => "Description must be 500 characters or less.".to_string(),
        "invalid_reason" => "Report reason must be 1-500 characters.".to_string(),
        "invalid_thumbnail" | "invalid_base64" => {
            "The thumbnail image was rejected by the server.".to_string()
        }
        "invalid_payload" | "invalid_format" | "invalid_body" => {
            "The project file was rejected by the server.".to_string()
        }
        "already_reported" => "You already reported this model.".to_string(),
        "own_item" => "You cannot report your own model.".to_string(),
        "self_follow" => "You cannot follow yourself.".to_string(),
        "self_block" => "You cannot block yourself.".to_string(),
        "blocked" => "You blocked this creator. Unblock is not in the app yet.".to_string(),
        "forbidden" => "Not allowed for your account.".to_string(),
        "already_removed" => "That model was already removed.".to_string(),
        "not_found" => "Not found (server said: not_found). The model may have been removed, its creator blocked, or the gallery server is not deployed yet."
            .to_string(),
        _ if status == 404 => format!(
            "Gallery not found (HTTP 404{}). The gallery server may not be deployed yet.",
            if code.is_empty() {
                String::new()
            } else {
                format!(", server said: {code}")
            }
        ),
        _ if (500..=599).contains(&status) => {
            "The AinForge server had a problem. Try again in a bit.".to_string()
        }
        _ if !code.is_empty() => {
            format!("Gallery request failed (HTTP {status}, server said: {code}).")
        }
        _ => format!("Gallery request failed (HTTP {status})."),
    };
    CloudError::Http { status, message }
}

/// HTTP status + body to a plain message. Quota statuses get
/// fixed wording with the actual limits; other statuses prefer
/// the server's own `error`/`message` text when it sent one.
fn map_http_error(status: u16, body: &str) -> CloudError {
    match status {
        401 => return CloudError::Unauthorized,
        410 => return CloudError::LoginExpired,
        413 => {
            return CloudError::Http {
                status,
                message: format!(
                    "Project is too large for cloud storage (max {} MiB each). \
                     It is still saved locally.",
                    MAX_CLOUD_PROJECT_BYTES / (1024 * 1024)
                ),
            }
        }
        403 => {
            return CloudError::Http {
                status,
                message: format!(
                    "Cloud limit reached (max {MAX_CLOUD_PROJECTS} projects, \
                     {} MiB each). Delete a cloud project, then try again.",
                    MAX_CLOUD_PROJECT_BYTES / (1024 * 1024)
                ),
            }
        }
        _ => {}
    }
    let server_message = serde_json::from_str::<serde_json::Value>(body)
        .ok()
        .and_then(|value| {
            ["error", "message"]
                .iter()
                .find_map(|key| value.get(key).and_then(|v| v.as_str()))
                .map(str::to_string)
        })
        .filter(|text| !text.trim().is_empty() && text.len() <= 200);
    let message = server_message.unwrap_or_else(|| match status {
        404 => "That cloud project no longer exists.".to_string(),
        429 => "Too many requests — wait a moment and try again.".to_string(),
        500..=599 => "The AinForge server had a problem. Try again in a bit.".to_string(),
        _ => format!("Cloud request failed (HTTP {status})."),
    });
    CloudError::Http { status, message }
}

fn map_network_error(error: &ureq::Error) -> CloudError {
    let message = match error {
        ureq::Error::Timeout(_) => "Connection timed out — check your internet and try again.",
        ureq::Error::HostNotFound
        | ureq::Error::ConnectionFailed
        | ureq::Error::Io(_)
        | ureq::Error::Tls(_)
        | ureq::Error::Rustls(_) => {
            "Offline or server unreachable — check your internet and try again. \
             Local projects still work."
        }
        _ => "Cloud request failed — check your internet and try again.",
    };
    CloudError::Network(message.to_string())
}

// -- HTTP client (blocking; background threads only) ---------------

struct Client {
    agent: ureq::Agent,
}

impl Client {
    fn new() -> Self {
        // ureq's rustls has no crypto provider of its own in our
        // feature set (the default aws-lc-rs provider needs a
        // native C/CMake build that does not fit the Android
        // toolchain); ring is the provider, installed once.
        static INSTALL: std::sync::Once = std::sync::Once::new();
        INSTALL.call_once(|| {
            // Deprecated only for lacking post-quantum key
            // exchange; ring remains the provider that builds
            // for both Android ABIs without a native toolchain.
            #[allow(deprecated)]
            let _ = rustls::crypto::ring::default_provider().install_default();
        });
        debug_assert!(!DISCORD_CLIENT_ID.is_empty());
        let config = ureq::Agent::config_builder()
            // Statuses are data here (401/410/413 drive the UI),
            // not transport errors.
            .http_status_as_error(false)
            .https_only(true)
            .timeout_global(Some(REQUEST_TIMEOUT))
            .timeout_connect(Some(Duration::from_secs(10)))
            .user_agent("AinForge/0.1.0")
            .build();
        Self {
            agent: ureq::Agent::new_with_config(config),
        }
    }

    /// One JSON request. Returns (status, body text); transport
    /// failures become `CloudError::Network`.
    fn request(
        &self,
        method: &str,
        path: &str,
        token: Option<&str>,
        body: Option<serde_json::Value>,
    ) -> Result<(u16, String), CloudError> {
        let url = url_for(path);
        let auth = token.map(|token| format!("Bearer {token}"));
        let result = match (method, body) {
            ("GET", _) => {
                let mut request = self.agent.get(&url);
                if let Some(auth) = &auth {
                    request = request.header("Authorization", auth.as_str());
                }
                request.call()
            }
            ("DELETE", _) => {
                let mut request = self.agent.delete(&url);
                if let Some(auth) = &auth {
                    request = request.header("Authorization", auth.as_str());
                }
                request.call()
            }
            ("POST", Some(body)) => {
                let mut request = self.agent.post(&url);
                if let Some(auth) = &auth {
                    request = request.header("Authorization", auth.as_str());
                }
                request.send_json(body)
            }
            ("POST", None) => {
                let mut request = self.agent.post(&url);
                if let Some(auth) = &auth {
                    request = request.header("Authorization", auth.as_str());
                }
                request.send_empty()
            }
            ("PUT", Some(body)) => {
                let mut request = self.agent.put(&url);
                if let Some(auth) = &auth {
                    request = request.header("Authorization", auth.as_str());
                }
                request.send_json(body)
            }
            _ => return Err(bad_response("Unsupported cloud request.")),
        };
        let mut response = result.map_err(|error| map_network_error(&error))?;
        let status = response.status().as_u16();
        let text = response
            .body_mut()
            .with_config()
            .limit(MAX_RESPONSE_BYTES)
            .read_to_string()
            .map_err(|error| map_network_error(&error))?;
        Ok((status, text))
    }

    /// Request that must succeed with a 2xx; anything else is the
    /// mapped plain error.
    fn request_ok(
        &self,
        method: &str,
        path: &str,
        token: Option<&str>,
        body: Option<serde_json::Value>,
    ) -> Result<String, CloudError> {
        let (status, text) = self.request(method, path, token, body)?;
        if (200..300).contains(&status) {
            Ok(text)
        } else {
            Err(map_http_error(status, &text))
        }
    }

    fn request_login_code(&self) -> Result<LoginCode, CloudError> {
        let body = self.request_ok("POST", "/auth/code", None, None)?;
        parse_login_code(&body)
    }

    fn poll_login(&self, code: &str) -> Result<PollOutcome, CloudError> {
        let (status, body) = self.request(
            "POST",
            "/auth/poll",
            None,
            Some(serde_json::json!({ "code": code })),
        )?;
        parse_poll(status, &body)
    }

    fn me(&self, token: &str) -> Result<User, CloudError> {
        let body = self.request_ok("GET", "/api/me", Some(token), None)?;
        parse_me(&body)
    }

    fn logout(&self, token: &str) -> Result<(), CloudError> {
        self.request_ok("POST", "/auth/logout", Some(token), None)?;
        Ok(())
    }

    fn list_projects(&self, token: &str) -> Result<Vec<CloudProject>, CloudError> {
        let body = self.request_ok("GET", "/api/projects", Some(token), None)?;
        parse_project_list(&body)
    }

    fn create_project(
        &self,
        token: &str,
        name: &str,
        data: &str,
    ) -> Result<(String, Option<u64>), CloudError> {
        let body = self.request_ok(
            "POST",
            "/api/projects",
            Some(token),
            Some(serde_json::json!({ "name": name, "data": data })),
        )?;
        Ok((parse_created_id(&body)?, parse_version(&body)))
    }

    fn update_project(
        &self,
        token: &str,
        id: &str,
        name: &str,
        data: &str,
        base_version: Option<u64>,
    ) -> Result<Option<u64>, CloudError> {
        let body = self.request_ok(
            "PUT",
            &project_path(id),
            Some(token),
            Some(serde_json::json!({ "name": name, "data": data, "base_version": base_version })),
        )?;
        Ok(parse_version(&body))
    }

    fn get_project(&self, token: &str, id: &str) -> Result<DownloadedProject, CloudError> {
        let body = self.request_ok("GET", &project_path(id), Some(token), None)?;
        parse_project(&body)
    }

    fn delete_project(&self, token: &str, id: &str) -> Result<(), CloudError> {
        self.request_ok("DELETE", &project_path(id), Some(token), None)?;
        Ok(())
    }

    fn list_versions(&self, token: &str, id: &str) -> Result<Vec<ProjectVersion>, CloudError> {
        let body = self.request_ok(
            "GET",
            &format!("{}/versions", project_path(id)),
            Some(token),
            None,
        )?;
        parse_versions(&body)
    }

    /// Restores an old version as the new current version. The
    /// server returns the restored project; when it includes
    /// `data` the caller can load it straight into the editor.
    fn restore_version(
        &self,
        token: &str,
        id: &str,
        version: u64,
    ) -> Result<Option<DownloadedProject>, CloudError> {
        let body = self.request_ok(
            "POST",
            &format!("{}/restore", project_path(id)),
            Some(token),
            Some(serde_json::json!({ "version": version })),
        )?;
        Ok(parse_project(&body).ok())
    }

    /// Gallery request that must succeed; failures use the
    /// gallery wording (caps, daily limits, server text).
    fn gallery_ok(
        &self,
        method: &str,
        path: &str,
        token: Option<&str>,
        body: Option<serde_json::Value>,
        context: &str,
    ) -> Result<String, CloudError> {
        let (status, text) = self.request(method, path, token, body)?;
        if (200..300).contains(&status) {
            Ok(text)
        } else {
            Err(map_gallery_error(status, &text, context))
        }
    }

    fn gallery_list(
        &self,
        token: Option<&str>,
        limit: usize,
        offset: usize,
    ) -> Result<GalleryPage, CloudError> {
        let body = self.gallery_ok(
            "GET",
            &format!("/api/gallery?limit={limit}&offset={offset}"),
            token,
            None,
            "",
        )?;
        parse_gallery_page(&body)
    }

    fn gallery_get(&self, token: Option<&str>, id: &str) -> Result<GalleryItem, CloudError> {
        let body = self.gallery_ok("GET", &gallery_path(id), token, None, "")?;
        parse_gallery_item(&body)
    }

    fn gallery_publish(
        &self,
        token: &str,
        title: &str,
        description: &str,
        thumbnail_png: &[u8],
        payload: &str,
    ) -> Result<GalleryItem, CloudError> {
        use base64::Engine as _;
        let body = self.gallery_ok(
            "POST",
            "/api/gallery",
            Some(token),
            Some(serde_json::json!({
                "title": title,
                "description": description,
                "thumbnail_png_base64":
                    base64::engine::general_purpose::STANDARD.encode(thumbnail_png),
                "format": "aforge",
                "payload": payload,
            })),
            "publish",
        )?;
        parse_gallery_item(&body)
    }

    fn gallery_download(
        &self,
        token: Option<&str>,
        id: &str,
    ) -> Result<GalleryDownload, CloudError> {
        let body = self.gallery_ok(
            "GET",
            &format!("{}/download", gallery_path(id)),
            token,
            None,
            "",
        )?;
        parse_gallery_download(&body)
    }

    fn gallery_delete(&self, token: &str, id: &str) -> Result<(), CloudError> {
        self.gallery_ok("DELETE", &gallery_path(id), Some(token), None, "")?;
        Ok(())
    }

    fn gallery_like(&self, token: &str, id: &str, liked: bool) -> Result<(bool, u64), CloudError> {
        let body = self.gallery_ok(
            if liked { "POST" } else { "DELETE" },
            &format!("{}/like", gallery_path(id)),
            Some(token),
            None,
            "",
        )?;
        #[derive(Deserialize)]
        struct Raw {
            liked: bool,
            #[serde(default)]
            like_count: u64,
        }
        serde_json::from_str::<Raw>(&body)
            .map(|raw| (raw.liked, raw.like_count))
            .map_err(|_| bad_response("The server sent an unexpected like reply."))
    }

    fn gallery_report(&self, token: &str, id: &str, reason: &str) -> Result<(), CloudError> {
        self.gallery_ok(
            "POST",
            &format!("{}/report", gallery_path(id)),
            Some(token),
            Some(serde_json::json!({ "reason": reason })),
            "report",
        )?;
        Ok(())
    }

    fn user_follow(
        &self,
        token: &str,
        user_id: &str,
        following: bool,
    ) -> Result<(bool, u64), CloudError> {
        let body = self.gallery_ok(
            if following { "POST" } else { "DELETE" },
            &user_action_path(user_id, "follow"),
            Some(token),
            None,
            "",
        )?;
        #[derive(Deserialize)]
        struct Raw {
            following: bool,
            #[serde(default)]
            follower_count: u64,
        }
        serde_json::from_str::<Raw>(&body)
            .map(|raw| (raw.following, raw.follower_count))
            .map_err(|_| bad_response("The server sent an unexpected follow reply."))
    }

    fn user_block(&self, token: &str, user_id: &str, blocked: bool) -> Result<bool, CloudError> {
        let body = self.gallery_ok(
            if blocked { "POST" } else { "DELETE" },
            &user_action_path(user_id, "block"),
            Some(token),
            None,
            "",
        )?;
        #[derive(Deserialize)]
        struct Raw {
            blocked: bool,
        }
        serde_json::from_str::<Raw>(&body)
            .map(|raw| raw.blocked)
            .map_err(|_| bad_response("The server sent an unexpected block reply."))
    }

    fn admin_reports(&self, token: &str) -> Result<Vec<AdminReport>, CloudError> {
        let body = self.gallery_ok(
            "GET",
            "/api/admin/reports?limit=50&offset=0",
            Some(token),
            None,
            "",
        )?;
        parse_admin_reports(&body)
    }

    /// Hide / unhide / remove; returns the item's new status.
    fn admin_moderate(
        &self,
        token: &str,
        item_id: &str,
        action: &str,
    ) -> Result<String, CloudError> {
        let body = self.gallery_ok(
            "POST",
            &format!("/api/admin/gallery/{}/{action}", encode_segment(item_id)),
            Some(token),
            None,
            "",
        )?;
        #[derive(Deserialize)]
        struct Raw {
            #[serde(default)]
            status: String,
        }
        serde_json::from_str::<Raw>(&body)
            .map(|raw| raw.status)
            .map_err(|_| bad_response("The server sent an unexpected moderation reply."))
    }

    fn admin_dismiss(&self, token: &str, report_id: &str) -> Result<(), CloudError> {
        self.gallery_ok(
            "POST",
            &format!("/api/admin/reports/{}/dismiss", encode_segment(report_id)),
            Some(token),
            None,
            "",
        )?;
        Ok(())
    }

    /// Downloads the public Discord avatar PNG. No auth header:
    /// the CDN URL is public, and the session token must never
    /// leave for a third-party origin. Size-capped like every
    /// other response; the caller decodes before trusting it.
    fn download_avatar(&self, url: &str) -> Result<Vec<u8>, CloudError> {
        let mut response = self
            .agent
            .get(url)
            .call()
            .map_err(|error| map_network_error(&error))?;
        let status = response.status().as_u16();
        if !(200..300).contains(&status) {
            return Err(map_http_error(status, ""));
        }
        let bytes = response
            .body_mut()
            .with_config()
            .limit(avatar::MAX_AVATAR_BYTES as u64)
            .read_to_vec()
            .map_err(|error| map_network_error(&error))?;
        if bytes.len() > avatar::MAX_AVATAR_BYTES {
            return Err(bad_response("Avatar image is too large."));
        }
        Ok(bytes)
    }
}

// -- session file ----------------------------------------------------

/// `session.json` in the app's private storage root (next to
/// `projects/`), so clearing projects never signs the user out.
pub fn session_path(data_dir: &Path) -> PathBuf {
    data_dir.join("session.json")
}

/// Why a launch did or did not restore a sign-in. The old
/// `Option` load collapsed every failure into silent guest
/// mode, so "session lost" had no explainable cause: a
/// wiped app-data directory (reinstall, signing-key change,
/// clear-data), a damaged file, and a genuinely expired
/// token all looked identical. The UI matches on this and
/// shows [`SessionLoad::status_message`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SessionLoad {
    /// Usable saved session. Still validate with `/api/me`:
    /// the server may have revoked it, and files written
    /// before `expires_at` existed carry no local expiry.
    Loaded(Session),
    /// No `session.json` at all: first launch, signed out,
    /// or app data was wiped (uninstall/reinstall, signing
    /// change forcing a reinstall, clear-data). The file
    /// lives in private internal storage, so nothing outside
    /// the app can preserve it across those.
    Missing,
    /// The file exists but is not a usable session (bad
    /// JSON, empty token). The token, if any, is not handed
    /// out; the UI should clear the file and ask to sign in.
    Corrupt,
    /// The file exists but could not be read (I/O error
    /// other than not-found). Distinct from `Corrupt`: the
    /// contents were never seen, so do not claim damage.
    Unreadable,
    /// A well-formed session whose known expiry has passed.
    /// The dead token is deliberately not returned, so it
    /// cannot be sent anywhere; the username is kept only
    /// so the UI can say whose session expired. The UI
    /// should clear the file.
    Expired { username: String },
}

impl SessionLoad {
    /// Plain-language status for the account panel, or
    /// `None` when a session loaded. `Missing` also fires
    /// on a genuine first launch, so the UI may keep that
    /// one in the account panel instead of a launch toast.
    pub fn status_message(&self) -> Option<String> {
        match self {
            SessionLoad::Loaded(_) => None,
            SessionLoad::Missing => Some(
                "No saved session on this device — sign in to sync. \
                 Reinstalling or changing the app signing key wipes \
                 app data, including the saved sign-in."
                    .to_string(),
            ),
            SessionLoad::Corrupt => Some(
                "Saved session was damaged and could not be read — \
                 sign in again. Local projects still work."
                    .to_string(),
            ),
            SessionLoad::Unreadable => Some(
                "Saved session could not be read — sign in again. \
                 Local projects still work."
                    .to_string(),
            ),
            SessionLoad::Expired { username } => Some(format!(
                "Session expired for {username} — sign in again. \
                 Local projects still work."
            )),
        }
    }
}

pub fn load_session_detailed(path: &Path) -> SessionLoad {
    load_session_detailed_at(path, now_epoch_seconds())
}

/// `now` is injected so expiry is unit-testable without
/// waiting 30 days or touching the system clock.
pub fn load_session_detailed_at(path: &Path, now: i64) -> SessionLoad {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return SessionLoad::Missing;
        }
        Err(_) => return SessionLoad::Unreadable,
    };
    let session: Session = match serde_json::from_str(&text) {
        Ok(session) => session,
        Err(_) => return SessionLoad::Corrupt,
    };
    if session.token.trim().is_empty() || session.user.username.trim().is_empty() {
        return SessionLoad::Corrupt;
    }
    if session
        .expires_at
        .is_some_and(|expires_at| expires_at <= now)
    {
        return SessionLoad::Expired {
            username: session.user.username,
        };
    }
    SessionLoad::Loaded(session)
}

/// Atomic write (temp file + rename, same pattern as project
/// saves) so a crash mid-write cannot leave a half token. On
/// Unix/Android the temp file is created owner-only (0600)
/// from the first byte — never created wide and narrowed
/// after — and a stale temp from a crashed save is removed
/// first so `create_new` cannot fail on it forever. The
/// parent directory is fsynced after the rename (best
/// effort) so the rename itself survives power loss; without
/// it a crash could resurrect the previous file or none.
pub fn save_session(path: &Path, session: &Session) -> Result<(), String> {
    use std::io::Write;
    if session.token.trim().is_empty() {
        return Err("Could not save the sign-in session.".to_string());
    }
    let text = serde_json::to_string(session)
        .map_err(|_| "Could not save the sign-in session.".to_string())?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|error| format!("Could not save the sign-in session: {error}"))?;
        }
    }
    let tmp = path.with_file_name(format!(
        "{}.tmp",
        path.file_name().unwrap_or_default().to_string_lossy()
    ));
    let result = (|| -> std::io::Result<()> {
        let _ = std::fs::remove_file(&tmp);
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options.open(&tmp)?;
        file.write_all(text.as_bytes())?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&tmp, path)?;
        #[cfg(unix)]
        if let Some(parent) = path.parent() {
            if let Ok(dir) = std::fs::File::open(parent) {
                let _ = dir.sync_all();
            }
        }
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result.map_err(|error| format!("Could not save the sign-in session: {error}"))
}

pub fn clear_session(path: &Path) {
    let _ = std::fs::remove_file(path);
}

// -- background service ----------------------------------------------

/// Results delivered to the UI thread. Login events carry the
/// generation of the attempt they belong to, so a cancelled or
/// superseded attempt can never sign the user in by surprise.
pub enum CloudEvent {
    /// Open this URL in the system browser; polling has started.
    LoginUrl {
        generation: u64,
        /// Typed into the browser page to finish signing in.
        user_code: String,
        url: String,
        expires_in: u64,
    },
    LoginDone {
        generation: u64,
        result: Result<Session, CloudError>,
    },
    /// Launch-time `/api/me` validation of a stored session.
    Me(Result<User, CloudError>),
    Projects(Result<Vec<CloudProject>, CloudError>),
    Opened(Result<DownloadedProject, CloudError>),
    Saved(Result<SavedProject, CloudError>),
    Deleted {
        id: String,
        result: Result<(), CloudError>,
    },
    Versions {
        id: String,
        result: Result<Vec<ProjectVersion>, CloudError>,
    },
    Restored {
        id: String,
        result: Result<Option<DownloadedProject>, CloudError>,
    },

    /// Gallery page; `append` = Load more (keep shown items).
    GalleryPage {
        append: bool,
        result: Result<Box<GalleryPage>, CloudError>,
    },
    GalleryDetail(Result<Box<GalleryItem>, CloudError>),
    GalleryPublished(Result<Box<GalleryItem>, CloudError>),
    GalleryDownloaded {
        title: String,
        result: Result<Box<GalleryDownload>, CloudError>,
    },
    GalleryDeleted {
        id: String,
        result: Result<(), CloudError>,
    },
    GalleryLiked {
        id: String,
        result: Result<(bool, u64), CloudError>,
    },
    GalleryReported(Result<(), CloudError>),
    UserFollowed {
        user_id: String,
        result: Result<(bool, u64), CloudError>,
    },
    UserBlocked {
        user_id: String,
        result: Result<bool, CloudError>,
    },
    /// Moderation queue probe: Ok only for the admin account,
    /// 403 for everyone else (the UI then hides the section).
    AdminReports(Result<Vec<AdminReport>, CloudError>),
    AdminModerated {
        item_id: String,
        action: String,
        result: Result<String, CloudError>,
    },
    AdminDismissed {
        report_id: String,
        result: Result<(), CloudError>,
    },
    /// Discord avatar image for `key` (see `avatar::avatar_key`),
    /// from cache or CDN. `None` = unavailable; the UI keeps the
    /// initial circle. The key lets the UI drop a download that
    /// belongs to a previous account/avatar.
    Avatar {
        key: String,
        image: Option<AvatarImage>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SavedProject {
    pub id: String,
    pub name: String,
    pub size: u64,
    pub created: bool,
    pub version: Option<u64>,
}

/// Owns the result channel and spawns one short-lived thread per
/// operation (the login poll loop is the only long one). The UI
/// thread only ever calls `try_recv`.
pub struct CloudService {
    sender: Sender<(u64, CloudEvent)>,
    receiver: Receiver<(u64, CloudEvent)>,
    /// Bumped on every login start/cancel; a poll thread stops
    /// as soon as its generation is no longer current.
    login_generation: Arc<AtomicU64>,
    /// Bumped when the signed-in account changes (sign-in,
    /// sign-out). Results from work spawned under an older
    /// epoch are dropped, so a slow reply for the previous
    /// account can never overwrite the new one's state.
    epoch: Arc<AtomicU64>,
}

/// Sender handed to background threads; stamps every event
/// with the epoch the work was spawned under.
struct EventSender {
    epoch: u64,
    sender: Sender<(u64, CloudEvent)>,
}

impl EventSender {
    fn send(&self, event: CloudEvent) -> Result<(), std::sync::mpsc::SendError<CloudEvent>> {
        self.sender
            .send((self.epoch, event))
            .map_err(|error| std::sync::mpsc::SendError(error.0 .1))
    }
}

impl Default for CloudService {
    fn default() -> Self {
        Self::new()
    }
}

impl CloudService {
    pub fn new() -> Self {
        let (sender, receiver) = std::sync::mpsc::channel();
        Self {
            sender,
            receiver,
            login_generation: Arc::new(AtomicU64::new(0)),
            epoch: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Next finished result, if any. Called every UI frame.
    /// Results spawned under an older account epoch are
    /// silently dropped (see `invalidate_pending`).
    pub fn poll_event(&self) -> Option<CloudEvent> {
        loop {
            let (epoch, event) = self.receiver.try_recv().ok()?;
            if epoch == self.epoch.load(Ordering::SeqCst) {
                return Some(event);
            }
        }
    }

    /// Drops every result from work spawned so far. Call when
    /// the signed-in account changes.
    pub fn invalidate_pending(&self) {
        self.epoch.fetch_add(1, Ordering::SeqCst);
    }

    fn spawn<F>(&self, work: F)
    where
        F: FnOnce(&Client, &EventSender) + Send + 'static,
    {
        let sender = EventSender {
            epoch: self.epoch.load(Ordering::SeqCst),
            sender: self.sender.clone(),
        };
        std::thread::spawn(move || {
            let client = Client::new();
            work(&client, &sender);
        });
    }

    /// Starts a sign-in attempt; returns its generation. The
    /// thread requests a code, reports the login URL for the UI
    /// to open in the browser, then polls every 2s until the
    /// code expires, sign-in completes, or the attempt is
    /// cancelled/superseded. Transient poll failures (a dropped
    /// connection mid-wait) keep polling until expiry; the last
    /// error is what the user sees if it never recovers.
    pub fn start_login(&self) -> u64 {
        let generation = self.login_generation.fetch_add(1, Ordering::SeqCst) + 1;
        let current = Arc::clone(&self.login_generation);
        self.spawn(move |client, sender| {
            let is_current = || current.load(Ordering::SeqCst) == generation;
            let code = match client.request_login_code() {
                Ok(code) => code,
                Err(error) => {
                    if is_current() {
                        let _ = sender.send(CloudEvent::LoginDone {
                            generation,
                            result: Err(error),
                        });
                    }
                    return;
                }
            };
            if !is_current() {
                return;
            }
            let _ = sender.send(CloudEvent::LoginUrl {
                generation,
                url: code.login_url.clone(),
                user_code: code.user_code.clone(),
                expires_in: code.expires_in,
            });
            let deadline = Instant::now() + Duration::from_secs(code.expires_in);
            let mut last_error: Option<CloudError> = None;
            loop {
                // Sleep in slices so Cancel reacts promptly
                // instead of after the next poll.
                let wake = Instant::now() + POLL_INTERVAL;
                while Instant::now() < wake {
                    if !is_current() {
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(100));
                }
                if !is_current() {
                    return;
                }
                if Instant::now() >= deadline {
                    let _ = sender.send(CloudEvent::LoginDone {
                        generation,
                        result: Err(last_error.unwrap_or(CloudError::LoginExpired)),
                    });
                    return;
                }
                match client.poll_login(&code.code) {
                    Ok(PollOutcome::Pending) => {}
                    Ok(PollOutcome::Done(session)) => {
                        if is_current() {
                            let _ = sender.send(CloudEvent::LoginDone {
                                generation,
                                result: Ok(session),
                            });
                        }
                        return;
                    }
                    Err(CloudError::LoginExpired) => {
                        if is_current() {
                            let _ = sender.send(CloudEvent::LoginDone {
                                generation,
                                result: Err(CloudError::LoginExpired),
                            });
                        }
                        return;
                    }
                    Err(error) => last_error = Some(error),
                }
            }
        });
        generation
    }

    /// Cancels any in-progress sign-in attempt. The poll thread
    /// notices within ~100ms and exits without reporting.
    pub fn cancel_login(&self) {
        self.login_generation.fetch_add(1, Ordering::SeqCst);
    }

    pub fn validate_session(&self, token: String) {
        self.spawn(move |client, sender| {
            let _ = sender.send(CloudEvent::Me(client.me(&token)));
        });
    }

    /// Best-effort server logout. The UI clears the local session
    /// immediately either way, so no result is reported.
    pub fn logout(&self, token: String) {
        self.spawn(move |client, _sender| {
            let _ = client.logout(&token);
        });
    }

    pub fn refresh_projects(&self, token: String) {
        self.spawn(move |client, sender| {
            let _ = sender.send(CloudEvent::Projects(client.list_projects(&token)));
        });
    }

    pub fn open_project(&self, token: String, id: String) {
        self.spawn(move |client, sender| {
            let _ = sender.send(CloudEvent::Opened(client.get_project(&token, &id)));
        });
    }

    /// Creates when `id` is None, updates the linked cloud
    /// project otherwise.
    pub fn save_project(
        &self,
        token: String,
        id: Option<String>,
        base_version: Option<u64>,
        name: String,
        data: String,
    ) {
        self.spawn(move |client, sender| {
            let size = data.len() as u64;
            let result = match &id {
                Some(id) => client
                    .update_project(&token, id, &name, &data, base_version)
                    .map(|version| SavedProject {
                        version,
                        id: id.clone(),
                        name: name.clone(),
                        size,
                        created: false,
                    }),
                None => client
                    .create_project(&token, &name, &data)
                    .map(|(id, version)| SavedProject {
                        version,
                        id,
                        name: name.clone(),
                        size,
                        created: true,
                    }),
            };
            let _ = sender.send(CloudEvent::Saved(result));
        });
    }

    pub fn list_versions(&self, token: String, id: String) {
        self.spawn(move |client, sender| {
            let result = client.list_versions(&token, &id);
            let _ = sender.send(CloudEvent::Versions { id, result });
        });
    }

    pub fn restore_version(&self, token: String, id: String, version: u64) {
        self.spawn(move |client, sender| {
            let result = client.restore_version(&token, &id, version);
            let _ = sender.send(CloudEvent::Restored { id, result });
        });
    }

    pub fn delete_project(&self, token: String, id: String) {
        self.spawn(move |client, sender| {
            let result = client.delete_project(&token, &id);
            let _ = sender.send(CloudEvent::Deleted { id, result });
        });
    }

    // -- gallery (Phase 3B) --------------------------------------
    // Reads take an optional token: browse/download work
    // signed out; a token adds liked/following state and
    // applies blocks. The token only ever goes to BASE_URL
    // (Client::request builds every URL from it).

    pub fn gallery_list(&self, token: Option<String>, offset: usize, append: bool) {
        self.spawn(move |client, sender| {
            let result = client
                .gallery_list(token.as_deref(), GALLERY_PAGE_LIMIT, offset)
                .map(Box::new);
            let _ = sender.send(CloudEvent::GalleryPage { append, result });
        });
    }

    pub fn gallery_detail(&self, token: Option<String>, id: String) {
        self.spawn(move |client, sender| {
            let result = client.gallery_get(token.as_deref(), &id).map(Box::new);
            let _ = sender.send(CloudEvent::GalleryDetail(result));
        });
    }

    pub fn gallery_publish(
        &self,
        token: String,
        title: String,
        description: String,
        thumbnail_png: Vec<u8>,
        payload: String,
    ) {
        self.spawn(move |client, sender| {
            let result = client
                .gallery_publish(&token, &title, &description, &thumbnail_png, &payload)
                .map(Box::new);
            let _ = sender.send(CloudEvent::GalleryPublished(result));
        });
    }

    pub fn gallery_download(&self, token: Option<String>, id: String, title: String) {
        self.spawn(move |client, sender| {
            let result = client.gallery_download(token.as_deref(), &id).map(Box::new);
            let _ = sender.send(CloudEvent::GalleryDownloaded { title, result });
        });
    }

    pub fn gallery_delete(&self, token: String, id: String) {
        self.spawn(move |client, sender| {
            let result = client.gallery_delete(&token, &id);
            let _ = sender.send(CloudEvent::GalleryDeleted { id, result });
        });
    }

    pub fn gallery_like(&self, token: String, id: String, liked: bool) {
        self.spawn(move |client, sender| {
            let result = client.gallery_like(&token, &id, liked);
            let _ = sender.send(CloudEvent::GalleryLiked { id, result });
        });
    }

    pub fn gallery_report(&self, token: String, id: String, reason: String) {
        self.spawn(move |client, sender| {
            let result = client.gallery_report(&token, &id, &reason);
            let _ = sender.send(CloudEvent::GalleryReported(result));
        });
    }

    pub fn user_follow(&self, token: String, user_id: String, following: bool) {
        self.spawn(move |client, sender| {
            let result = client.user_follow(&token, &user_id, following);
            let _ = sender.send(CloudEvent::UserFollowed { user_id, result });
        });
    }

    pub fn user_block(&self, token: String, user_id: String, blocked: bool) {
        self.spawn(move |client, sender| {
            let result = client.user_block(&token, &user_id, blocked);
            let _ = sender.send(CloudEvent::UserBlocked { user_id, result });
        });
    }

    pub fn admin_reports(&self, token: String) {
        self.spawn(move |client, sender| {
            let result = client.admin_reports(&token);
            let _ = sender.send(CloudEvent::AdminReports(result));
        });
    }

    pub fn admin_moderate(&self, token: String, item_id: String, action: String) {
        self.spawn(move |client, sender| {
            let result = client.admin_moderate(&token, &item_id, &action);
            let _ = sender.send(CloudEvent::AdminModerated {
                item_id,
                action,
                result,
            });
        });
    }

    pub fn admin_dismiss(&self, token: String, report_id: String) {
        self.spawn(move |client, sender| {
            let result = client.admin_dismiss(&token, &report_id);
            let _ = sender.send(CloudEvent::AdminDismissed { report_id, result });
        });
    }

    /// Loads the signed-in user's Discord avatar: decoded from
    /// the on-disk cache when present (relaunch shows it with
    /// no download), otherwise fetched from the CDN, validated
    /// by decoding, then cached. Every failure reports `None`
    /// so the UI settles on the initial circle instead of
    /// retrying every frame. Spawned under the current account
    /// epoch, so sign-out/account switch drops a late result.
    pub fn fetch_avatar(&self, user: User, data_dir: Option<PathBuf>) {
        let (Some(key), Some(url)) = (avatar::avatar_key(&user), avatar::avatar_url(&user)) else {
            return;
        };
        self.spawn(move |client, sender| {
            let cache = data_dir.as_deref().map(|dir| avatar::cache_path(dir, &key));
            let image = cache.as_deref().and_then(avatar::load_cached).or_else(|| {
                let bytes = client.download_avatar(&url).ok()?;
                let image = avatar::decode_png(&bytes).ok()?;
                if let Some(path) = &cache {
                    avatar::store_cached(path, &bytes);
                }
                Some(image)
            });
            let _ = sender.send(CloudEvent::Avatar { key, image });
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_is_https_and_client_id_is_public_shape() {
        assert!(BASE_URL.starts_with("https://"));
        assert!(!BASE_URL.ends_with('/'));
        assert!(DISCORD_CLIENT_ID.chars().all(|c| c.is_ascii_digit()));
        assert_eq!(url_for("/api/me"), format!("{BASE_URL}/api/me"));
        assert!(is_https_url("https://discord.com/oauth2/authorize?x=1"));
        assert!(!is_https_url("http://discord.com/"));
        assert!(!is_https_url("javascript:alert(1)"));
    }

    #[test]
    fn project_path_encodes_id_as_one_segment() {
        assert_eq!(project_path("abc-123_X.y~z"), "/api/projects/abc-123_X.y~z");
        assert_eq!(project_path("a/b?c=d e"), "/api/projects/a%2Fb%3Fc%3Dd%20e");
        assert_eq!(project_path("../me"), "/api/projects/..%2Fme");
    }

    #[test]
    fn login_code_parses_and_rejects_bad_shapes() {
        let code = parse_login_code(
            r#"{"code":"c1","login_url":"https://discord.com/oauth2/authorize","expires_in":600}"#,
        )
        .unwrap();
        assert_eq!(code.code, "c1");
        assert_eq!(code.expires_in, 600);
        // Missing expiry falls back to a sane window.
        let code =
            parse_login_code(r#"{"code":"c1","login_url":"https://example.com/login"}"#).unwrap();
        assert_eq!(code.expires_in, 300);
        // Non-https login URLs are never opened.
        assert!(
            parse_login_code(r#"{"code":"c1","login_url":"http://x.test/","expires_in":5}"#)
                .is_err()
        );
        assert!(parse_login_code("{}").is_err());
        assert!(parse_login_code("not json").is_err());
    }

    #[test]
    fn poll_parses_pending_ok_and_expired() {
        assert_eq!(
            parse_poll(200, r#"{"status":"pending"}"#).unwrap(),
            PollOutcome::Pending
        );
        let done = parse_poll(
            200,
            r#"{"status":"ok","token":"tok","user":{"id":"42","username":"kaizen","avatar":null}}"#,
        )
        .unwrap();
        match done {
            PollOutcome::Done(session) => {
                assert_eq!(session.token, "tok");
                assert_eq!(session.user.username, "kaizen");
                assert_eq!(session.user.initial(), "K");
            }
            PollOutcome::Pending => panic!("expected Done"),
        }
        // Numeric Discord ids are accepted too.
        assert!(matches!(
            parse_poll(
                200,
                r#"{"status":"ok","token":"t","user":{"id":42,"username":"k"}}"#
            ),
            Ok(PollOutcome::Done(_))
        ));
        assert_eq!(
            parse_poll(410, r#"{"error":"expired"}"#),
            Err(CloudError::LoginExpired)
        );
        assert!(parse_poll(200, r#"{"status":"ok"}"#).is_err());
        assert!(parse_poll(200, r#"{"status":"wat"}"#).is_err());
        assert_eq!(parse_poll(401, "{}"), Err(CloudError::Unauthorized));
    }

    #[test]
    fn me_and_project_shapes_parse() {
        let user = parse_me(r#"{"user":{"id":"1","username":"kaizen","avatar":"abc"}}"#).unwrap();
        assert_eq!(user.avatar.as_deref(), Some("abc"));
        let user = parse_me(r#"{"id":1,"username":"kaizen"}"#).unwrap();
        assert_eq!(user.id, "1");
        assert_eq!(user.avatar, None);

        let list = parse_project_list(
            r#"[{"id":"a","name":"Cube","size":123,"updated_at":"2026-12-26T00:00:00Z"},
                {"id":7,"name":"House","size":0,"updated_at":1766707200}]"#,
        )
        .unwrap();
        assert_eq!(list.len(), 2);
        assert_eq!(list[1].id, "7");
        assert_eq!(list[1].updated_at, "1766707200");
        assert!(parse_project_list(r#"{"projects":[]}"#).unwrap().is_empty());
        assert!(parse_project_list("{}").is_err());

        let project = parse_project(
            r#"{"id":"a","name":"Cube","data":"{\"format\":\"aforge\"}","updated_at":"x"}"#,
        )
        .unwrap();
        assert_eq!(project.data, r#"{"format":"aforge"}"#);
        // Object-shaped data re-serializes to loadable text.
        let project =
            parse_project(r#"{"id":"a","name":"Cube","data":{"format":"aforge"}}"#).unwrap();
        assert_eq!(project.data, r#"{"format":"aforge"}"#);

        assert_eq!(parse_created_id(r#"{"id":"new-1"}"#).unwrap(), "new-1");
        assert_eq!(parse_created_id(r#"{"id":9}"#).unwrap(), "9");
        assert!(parse_created_id("{}").is_err());
    }

    #[test]
    fn versions_parse() {
        let versions = parse_versions(
            r#"[{"version":3,"size":10,"updated_at":1766707200},
                {"version":2,"size":9,"updated_at":"2026-12-25"}]"#,
        )
        .unwrap();
        assert_eq!(versions.len(), 2);
        assert_eq!(versions[0].version, 3);
        assert_eq!(versions[0].updated_at, "1766707200");
        assert!(parse_versions(r#"{"versions":[]}"#).unwrap().is_empty());
        assert!(parse_versions("{}").is_err());
    }

    #[test]
    fn http_errors_map_to_plain_messages() {
        assert_eq!(map_http_error(401, "{}"), CloudError::Unauthorized);
        assert_eq!(map_http_error(410, "{}"), CloudError::LoginExpired);

        let quota = map_http_error(403, r#"{"error":"project limit"}"#).to_string();
        assert!(quota.contains("50 projects"), "{quota}");
        assert!(quota.contains("1 MiB"), "{quota}");

        let too_big = map_http_error(413, "{}").to_string();
        assert!(too_big.contains("too large"), "{too_big}");
        assert!(too_big.contains("1 MiB"), "{too_big}");

        // Server wording wins for ordinary errors; status-only
        // fallbacks stay plain.
        assert_eq!(
            map_http_error(400, r#"{"error":"Name is required"}"#).to_string(),
            "Name is required"
        );
        assert!(map_http_error(404, "{}").is_not_found());
        assert!(map_http_error(500, "<html>oops</html>")
            .to_string()
            .contains("server had a problem"));
        assert!(map_http_error(418, "{}").to_string().contains("418"));
    }

    #[test]
    fn gallery_shapes_parse_and_thumbnail_decodes() {
        // 2x2 RGBA PNG (same fixture as avatar tests).
        let png = "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAYAAABytg0kAAAAE0lEQVR4nGP4z8DwHwyBNAg0AABJSQl4KKDbdwAAAABJRU5ErkJggg==";
        let page = parse_gallery_page(&format!(
            r#"{{"items":[{{"id":"m1","title":"Cube","description":"hi",
                "thumbnail_png_base64":"{png}","thumbnail_size":68,
                "format":"aforge","payload_size":123,"status":"visible",
                "creator":{{"id":"42","username":"kaizen","avatar":null}},
                "like_count":3,"liked_by_me":true,"following_creator":false,
                "created_at":1766707200}}],"total":1,"limit":20,"offset":0}}"#
        ))
        .unwrap();
        assert_eq!(page.total, 1);
        let item = &page.items[0];
        assert_eq!(item.creator.username, "kaizen");
        assert_eq!(item.like_count, 3);
        assert!(item.liked_by_me);
        assert_eq!(item.created_at, "1766707200");
        let thumb = item.thumbnail.as_ref().expect("thumbnail decoded");
        assert_eq!((thumb.width, thumb.height), (2, 2));

        // Damaged thumbnail: item survives, placeholder shows.
        let item = parse_gallery_item(
            r#"{"id":"m2","title":"Bad","thumbnail_png_base64":"!!!","format":"glb",
                "creator":{"id":7,"username":"x"}}"#,
        )
        .unwrap();
        assert!(item.thumbnail.is_none());
        assert_eq!(item.creator.id, "7");
        assert!(parse_gallery_page("{}").is_err());
    }

    #[test]
    fn gallery_download_parses_aforge_and_glb() {
        use base64::Engine as _;
        let download = parse_gallery_download(
            r#"{"id":"m1","format":"aforge","payload":"{\"format\":\"ainforge/1\"}",
                "payload_base64":"e30=","payload_size":22}"#,
        )
        .unwrap();
        assert_eq!(
            download.payload.as_deref(),
            Some(r#"{"format":"ainforge/1"}"#)
        );
        assert!(download.glb_bytes.is_none());

        let glb = base64::engine::general_purpose::STANDARD.encode(b"glTF\x02\x00\x00\x00");
        let download = parse_gallery_download(&format!(
            r#"{{"id":"m2","format":"glb","payload_base64":"{glb}","payload_size":8}}"#
        ))
        .unwrap();
        assert_eq!(
            download.glb_bytes.as_deref(),
            Some(&b"glTF\x02\x00\x00\x00"[..])
        );
        assert!(parse_gallery_download(r#"{"id":"m3","format":"obj"}"#).is_err());
        assert!(parse_gallery_download(r#"{"id":"m3","format":"aforge"}"#).is_err());
    }

    #[test]
    fn admin_reports_parse() {
        let reports = parse_admin_reports(
            r#"{"reports":[{"id":"r1","item_id":"m1","item_title":"Cube",
                "item_status":"visible",
                "creator":{"id":"42","username":"kaizen"},
                "reporter":{"id":"43","username":"other"},
                "reason":"spam","status":"open","created_at":1766707200}],
                "total":1,"limit":50,"offset":0}"#,
        )
        .unwrap();
        assert_eq!(reports.len(), 1);
        assert_eq!(reports[0].reason, "spam");
        assert_eq!(reports[0].creator.username, "kaizen");
    }

    #[test]
    fn gallery_errors_are_plain_and_show_server_text() {
        let quota = map_gallery_error(403, r#"{"error":"quota_exceeded"}"#, "publish").to_string();
        assert!(quota.contains("20 published"), "{quota}");
        let daily = map_gallery_error(429, r#"{"error":"rate_limited"}"#, "publish").to_string();
        assert!(daily.contains("5 per day"), "{daily}");
        let reports = map_gallery_error(429, r#"{"error":"rate_limited"}"#, "report").to_string();
        assert!(reports.contains("10 per day"), "{reports}");
        let big = map_gallery_error(413, r#"{"error":"payload_too_large"}"#, "publish").to_string();
        assert!(big.contains("512 KiB"), "{big}");
        // 404 shows the server code and only suggests the
        // not-deployed possibility.
        let missing = map_gallery_error(404, r#"{"error":"not_found"}"#, "").to_string();
        assert!(missing.contains("server said: not_found"), "{missing}");
        assert!(missing.contains("not deployed yet"), "{missing}");
        let unknown = map_gallery_error(400, r#"{"error":"weird_code"}"#, "").to_string();
        assert!(unknown.contains("weird_code"), "{unknown}");
        assert_eq!(map_gallery_error(401, "{}", ""), CloudError::Unauthorized);
        assert_eq!(gallery_path("a/b"), "/api/gallery/a%2Fb");
        assert_eq!(user_action_path("42", "follow"), "/api/users/42/follow");
    }

    #[test]
    fn session_file_round_trips_and_clears() {
        let dir = std::env::temp_dir().join(format!("ainforge-cloud-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = session_path(&dir);
        assert!(!matches!(
            load_session_detailed(&path),
            SessionLoad::Loaded(_)
        ));

        let session = Session {
            token: "secret-token".to_string(),
            user: User {
                id: "42".to_string(),
                username: "kaizen".to_string(),
                // The avatar hash persists with the session, so
                // a relaunch can show the avatar (from cache)
                // before any network check finishes.
                avatar: Some("abc123".to_string()),
            },
            expires_at: Some(now_epoch_seconds() + SESSION_TTL_SECONDS),
        };
        save_session(&path, &session).unwrap();
        assert_eq!(
            load_session_detailed(&path),
            SessionLoad::Loaded(session.clone())
        );
        // No temp file left behind, token never in Debug output.
        assert!(!dir.join("session.json.tmp").exists());
        assert!(!format!("{session:?}").contains("secret-token"));

        // Damaged file reads as signed out, never a panic.
        std::fs::write(&path, "{oops").unwrap();
        assert!(!matches!(
            load_session_detailed(&path),
            SessionLoad::Loaded(_)
        ));

        save_session(&path, &session).unwrap();
        clear_session(&path);
        assert!(!matches!(
            load_session_detailed(&path),
            SessionLoad::Loaded(_)
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn test_session(expires_at: Option<i64>) -> Session {
        Session {
            token: "secret-token".to_string(),
            user: User {
                id: "42".to_string(),
                username: "kaizen".to_string(),
                avatar: None,
            },
            expires_at,
        }
    }

    #[test]
    fn session_load_distinguishes_missing_corrupt_and_expired() {
        let dir =
            std::env::temp_dir().join(format!("ainforge-cloud-load-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = session_path(&dir);
        let now = 1_800_000_000;

        // Missing: no file (first launch / wiped app data).
        assert_eq!(load_session_detailed_at(&path, now), SessionLoad::Missing);
        assert!(SessionLoad::Missing
            .status_message()
            .unwrap()
            .contains("No saved session"));

        // Corrupt: bad JSON, and well-formed JSON with no
        // usable token. Neither hands a token out.
        std::fs::write(&path, "{oops").unwrap();
        assert_eq!(load_session_detailed_at(&path, now), SessionLoad::Corrupt);
        std::fs::write(
            &path,
            r#"{"token":"","user":{"id":"42","username":"kaizen"}}"#,
        )
        .unwrap();
        assert_eq!(load_session_detailed_at(&path, now), SessionLoad::Corrupt);
        assert!(SessionLoad::Corrupt
            .status_message()
            .unwrap()
            .contains("damaged"));

        // Unreadable: the path is a directory, contents unseen.
        assert_eq!(load_session_detailed_at(&dir, now), SessionLoad::Unreadable);

        // Expired: known expiry at/before now. The dead token
        // is not returned; the username is, for the message.
        save_session(&path, &test_session(Some(now - 1))).unwrap();
        assert_eq!(
            load_session_detailed_at(&path, now),
            SessionLoad::Expired {
                username: "kaizen".to_string()
            }
        );
        assert!(SessionLoad::Expired {
            username: "kaizen".to_string()
        }
        .status_message()
        .unwrap()
        .contains("Session expired for kaizen"));

        // Not yet expired loads, with no status message.
        let live = test_session(Some(now + 60));
        save_session(&path, &live).unwrap();
        assert_eq!(
            load_session_detailed_at(&path, now),
            SessionLoad::Loaded(live.clone())
        );
        assert_eq!(SessionLoad::Loaded(live).status_message(), None);

        // Legacy file without expires_at loads at any `now`:
        // expiry is unknown, /api/me decides, never a guess.
        std::fs::write(
            &path,
            r#"{"token":"tok","user":{"id":"42","username":"kaizen","avatar":null}}"#,
        )
        .unwrap();
        match load_session_detailed_at(&path, now + 10 * SESSION_TTL_SECONDS) {
            SessionLoad::Loaded(session) => assert_eq!(session.expires_at, None),
            other => panic!("legacy session should load, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn session_save_is_owner_only_and_replaces_stale_tmp() {
        let dir =
            std::env::temp_dir().join(format!("ainforge-cloud-save-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = session_path(&dir);
        // A stale temp from a crashed save must not block or
        // leak into the next save.
        std::fs::write(dir.join("session.json.tmp"), "stale").unwrap();
        save_session(&path, &test_session(None)).unwrap();
        assert!(!dir.join("session.json.tmp").exists());
        assert!(matches!(
            load_session_detailed(&path),
            SessionLoad::Loaded(_)
        ));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600, "session file mode {mode:o}");
        }
        // An empty token is never persisted.
        let mut empty = test_session(None);
        empty.token = "  ".to_string();
        assert!(save_session(&path, &empty).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn poll_stamps_session_expiry() {
        let now = 1_800_000_000;
        let done = |body: &str| match parse_poll_at(200, body, now).unwrap() {
            PollOutcome::Done(session) => session,
            PollOutcome::Pending => panic!("expected Done"),
        };
        // Current server shape (no expiry fields): local
        // 30-day mirror stamp.
        let session =
            done(r#"{"status":"ok","token":"tok","user":{"id":"42","username":"kaizen"}}"#);
        assert_eq!(session.expires_at, Some(now + SESSION_TTL_SECONDS));
        // Server-sent expiry wins when it exists.
        let session = done(
            r#"{"status":"ok","token":"tok","expires_at":1900000000,"user":{"id":"42","username":"kaizen"}}"#,
        );
        assert_eq!(session.expires_at, Some(1_900_000_000));
        let session = done(
            r#"{"status":"ok","token":"tok","expires_in":3600,"user":{"id":"42","username":"kaizen"}}"#,
        );
        assert_eq!(session.expires_at, Some(now + 3600));
    }
}
