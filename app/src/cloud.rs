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
}

impl std::fmt::Debug for Session {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Session")
            .field("token", &"<redacted>")
            .field("user", &self.user)
            .finish()
    }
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
    login_url: String,
    expires_in: u64,
}

fn parse_login_code(body: &str) -> Result<LoginCode, CloudError> {
    #[derive(Deserialize)]
    struct Raw {
        code: String,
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
    }
    let raw: Raw = serde_json::from_str(body)
        .map_err(|_| bad_response("The server sent an unexpected sign-in reply."))?;
    match raw.status.as_str() {
        "pending" => Ok(PollOutcome::Pending),
        "ok" => match (raw.token, raw.user) {
            (Some(token), Some(user)) if !token.is_empty() => {
                Ok(PollOutcome::Done(Session { token, user }))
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

fn bad_response(message: &str) -> CloudError {
    CloudError::BadResponse(message.to_string())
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

    fn create_project(&self, token: &str, name: &str, data: &str) -> Result<String, CloudError> {
        let body = self.request_ok(
            "POST",
            "/api/projects",
            Some(token),
            Some(serde_json::json!({ "name": name, "data": data })),
        )?;
        parse_created_id(&body)
    }

    fn update_project(
        &self,
        token: &str,
        id: &str,
        name: &str,
        data: &str,
    ) -> Result<(), CloudError> {
        self.request_ok(
            "PUT",
            &project_path(id),
            Some(token),
            Some(serde_json::json!({ "name": name, "data": data })),
        )?;
        Ok(())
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

pub fn load_session(path: &Path) -> Option<Session> {
    let text = std::fs::read_to_string(path).ok()?;
    let session: Session = serde_json::from_str(&text).ok()?;
    if session.token.is_empty() {
        return None;
    }
    Some(session)
}

/// Atomic write (temp file + rename, same pattern as project
/// saves) so a crash mid-write cannot leave a half token. On
/// Unix/Android the file is owner-only (0600).
pub fn save_session(path: &Path, session: &Session) -> Result<(), String> {
    use std::io::Write;
    let text = serde_json::to_string(session)
        .map_err(|_| "Could not save the sign-in session.".to_string())?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("Could not save the sign-in session: {error}"))?;
    }
    let tmp = path.with_file_name(format!(
        "{}.tmp",
        path.file_name().unwrap_or_default().to_string_lossy()
    ));
    let result = (|| -> std::io::Result<()> {
        let mut file = std::fs::File::create(&tmp)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = file.set_permissions(std::fs::Permissions::from_mode(0o600));
        }
        file.write_all(text.as_bytes())?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&tmp, path)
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
    pub fn save_project(&self, token: String, id: Option<String>, name: String, data: String) {
        self.spawn(move |client, sender| {
            let size = data.len() as u64;
            let result = match &id {
                Some(id) => {
                    client
                        .update_project(&token, id, &name, &data)
                        .map(|()| SavedProject {
                            id: id.clone(),
                            name: name.clone(),
                            size,
                            created: false,
                        })
                }
                None => client
                    .create_project(&token, &name, &data)
                    .map(|id| SavedProject {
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
    fn session_file_round_trips_and_clears() {
        let dir = std::env::temp_dir().join(format!("ainforge-cloud-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = session_path(&dir);
        assert_eq!(load_session(&path), None);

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
        };
        save_session(&path, &session).unwrap();
        assert_eq!(load_session(&path), Some(session.clone()));
        // No temp file left behind, token never in Debug output.
        assert!(!dir.join("session.json.tmp").exists());
        assert!(!format!("{session:?}").contains("secret-token"));

        // Damaged file reads as signed out, never a panic.
        std::fs::write(&path, "{oops").unwrap();
        assert_eq!(load_session(&path), None);

        save_session(&path, &session).unwrap();
        clear_session(&path);
        assert_eq!(load_session(&path), None);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
