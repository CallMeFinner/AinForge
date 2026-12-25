//! Opening a URL in the system browser (Discord sign-in).
//!
//! Android: an `ACTION_VIEW` intent through JNI, following the
//! same pattern as `downloads.rs` (pointers handed over once
//! from `android_main`, exceptions cleared before returning).
//! The login page must run in the real browser, not a webview,
//! so Discord sees the user's existing browser session and the
//! app never touches their password.
//!
//! Desktop (development): `xdg-open` / `open` / `start`. The
//! caller also shows the URL in the account panel, so a failed
//! opener is an inconvenience, not a dead end.
//!
//! Only https URLs are opened, whatever the caller passes.

/// Hand the Android VM/activity pointers over once, from
/// `android_main`. No-op on desktop, so the caller needs no
/// `cfg`. (Same pointers `downloads::init_android` receives;
/// each module keeps its own copy so neither depends on the
/// other.)
#[cfg_attr(not(target_os = "android"), allow(dead_code))]
pub fn init_android(vm: usize, activity: usize) {
    #[cfg(target_os = "android")]
    android::init(vm, activity);
    #[cfg(not(target_os = "android"))]
    let _ = (vm, activity);
}

/// Opens `url` in the system browser. Errors are readable
/// strings for the account panel; this never panics.
pub fn open_url(url: &str) -> Result<(), String> {
    if !crate::cloud::is_https_url(url) {
        log::warn!("browser open refused: non-https sign-in link");
        return Err("Refused to open a non-https sign-in link.".to_string());
    }
    log::info!("browser open requested for sign-in link");
    #[cfg(target_os = "android")]
    {
        android::open(url)
    }
    #[cfg(not(target_os = "android"))]
    {
        open_desktop(url)
    }
}

#[cfg(not(target_os = "android"))]
fn open_desktop(url: &str) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    let mut command = {
        let mut command = std::process::Command::new("open");
        command.arg(url);
        command
    };
    #[cfg(target_os = "windows")]
    let mut command = {
        let mut command = std::process::Command::new("cmd");
        command.args(["/C", "start", "", url]);
        command
    };
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    let mut command = {
        let mut command = std::process::Command::new("xdg-open");
        command.arg(url);
        command
    };
    command
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .map(|_| ())
        .map_err(|error| {
            format!("Could not open a browser automatically ({error}). Open this link yourself:")
        })
}

#[cfg(target_os = "android")]
mod android {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use jni::objects::{JObject, JValue};
    use jni::{jni_sig, jni_str, Env, JavaVM};

    static VM: AtomicUsize = AtomicUsize::new(0);
    static ACTIVITY: AtomicUsize = AtomicUsize::new(0);

    pub fn init(vm: usize, activity: usize) {
        VM.store(vm, Ordering::SeqCst);
        ACTIVITY.store(activity, Ordering::SeqCst);
    }

    pub fn open(url: &str) -> Result<(), String> {
        let (vm, activity) = (VM.load(Ordering::SeqCst), ACTIVITY.load(Ordering::SeqCst));
        if vm == 0 || activity == 0 {
            return Err(
                "Android is not ready yet. Open this link in your browser yourself:".into(),
            );
        }
        // SAFETY: both pointers come from android-activity in
        // `android_main` and stay valid for the activity's life,
        // which covers every sign-in the UI can trigger.
        let vm = unsafe { JavaVM::from_raw(vm as *mut _) };
        vm.attach_current_thread(|env| -> Result<(), jni::errors::Error> {
            let activity = unsafe { JObject::from_raw(env, activity as _) };
            let result = open_with_activity(env, &activity, url);
            if result.is_err() {
                // Never hand a pending Java exception (e.g.
                // ActivityNotFoundException when no browser is
                // installed) back to the event loop.
                env.exception_clear();
            }
            result
        })
        .map_err(|error| {
            // A caught Java exception's Display includes a stack
            // trace; the first line is the useful part.
            let text = error.to_string();
            let first = text.lines().next().unwrap_or("unknown error");
            format!("Could not open the browser ({first}). Open this link yourself:")
        })
    }

    /// `startActivity` an `ACTION_VIEW` intent for the URL.
    ///
    /// FLAG_ACTIVITY_NEW_TASK + CATEGORY_BROWSABLE are
    /// required in practice: on kaizen's OPPO A3x (2026-12-26)
    /// a plain ACTION_VIEW startActivity from the
    /// NativeActivity thread returned success but no browser
    /// appeared — Android's background-activity-launch
    /// restrictions can silently drop launches that are not
    /// in a new task. BROWSABLE also keeps the intent
    /// resolvable to a real browser. (A runOnUiThread route
    /// would need a Java Runnable helper class, which this
    /// app deliberately does not ship.)
    fn open_with_activity(
        env: &mut Env,
        activity: &JObject,
        url: &str,
    ) -> Result<(), jni::errors::Error> {
        // Intent.ACTION_VIEW's value.
        let action = env.new_string("android.intent.action.VIEW")?;
        let url = env.new_string(url)?;
        let uri = env
            .call_static_method(
                jni_str!("android/net/Uri"),
                jni_str!("parse"),
                jni_sig!("(Ljava/lang/String;)Landroid/net/Uri;"),
                &[JValue::Object(&url)],
            )?
            .l()?;
        let intent = env.new_object(
            jni_str!("android/content/Intent"),
            jni_sig!("(Ljava/lang/String;Landroid/net/Uri;)V"),
            &[JValue::Object(&action), JValue::Object(&uri)],
        )?;
        // Intent.FLAG_ACTIVITY_NEW_TASK.
        env.call_method(
            &intent,
            jni_str!("addFlags"),
            jni_sig!("(I)Landroid/content/Intent;"),
            &[JValue::Int(0x1000_0000)],
        )?;
        // Intent.CATEGORY_BROWSABLE's value.
        let browsable = env.new_string("android.intent.category.BROWSABLE")?;
        env.call_method(
            &intent,
            jni_str!("addCategory"),
            jni_sig!("(Ljava/lang/String;)Landroid/content/Intent;"),
            &[JValue::Object(&browsable)],
        )?;
        env.call_method(
            activity,
            jni_str!("startActivity"),
            jni_sig!("(Landroid/content/Intent;)V"),
            &[JValue::Object(&intent)],
        )?;
        log::info!("browser intent started (NEW_TASK + BROWSABLE)");
        Ok(())
    }
}
