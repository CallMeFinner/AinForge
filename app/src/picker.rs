//! System file picker for import (Storage Access Framework).
//!
//! Android scoped storage denies reading a user file from a
//! typed path (`/storage/emulated/0/Download/...`), so import
//! goes through `ACTION_OPEN_DOCUMENT`: the user taps one file
//! in the system picker and Android grants read access to that
//! file only — no storage permission. The result callback
//! lives in the one Java class, `MainActivity` (a
//! `NativeActivity` subclass); it streams the picked URI into
//! the app cache (64 MiB cap, matching the import cap) and
//! queues a result string this module polls over JNI.
//!
//! Desktop has no system picker here; the import panel keeps
//! its folder list and typed path, which work there.

use std::path::PathBuf;

/// What the picker is choosing; decides the MIME filter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PickerKind {
    /// GLB/OBJ/.aforge. Shown unfiltered (their MIME types are
    /// unreliable across file managers); the extension is
    /// validated when the result lands.
    Model,
    /// PNG/JPEG texture image.
    Texture,
}

impl PickerKind {
    #[cfg_attr(not(target_os = "android"), allow(dead_code))]
    fn java_name(self) -> &'static str {
        match self {
            Self::Model => "model",
            Self::Texture => "texture",
        }
    }
}

/// A picked file, already copied into app cache by Java.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PickedFile {
    pub path: PathBuf,
    pub display_name: String,
}

/// One poll outcome: still waiting, cancelled, a file, or an
/// error worth showing on the status line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PickerOutcome {
    Waiting,
    Cancelled,
    Picked(PickedFile),
    Failed(String),
}

/// Parse the Java result string (see MainActivity). Pure, so
/// the format is unit-tested without a phone.
#[cfg_attr(not(target_os = "android"), allow(dead_code))]
fn parse_result(raw: &str) -> PickerOutcome {
    let mut lines = raw.lines();
    match lines.next() {
        None | Some("") => PickerOutcome::Waiting,
        Some("cancelled") => PickerOutcome::Cancelled,
        Some("ok") => {
            let path = lines.next().unwrap_or_default();
            let name = lines.next().unwrap_or_default();
            if path.is_empty() {
                PickerOutcome::Failed("Picker returned no file".into())
            } else {
                PickerOutcome::Picked(PickedFile {
                    path: PathBuf::from(path),
                    display_name: if name.is_empty() {
                        "picked file".into()
                    } else {
                        name.to_string()
                    },
                })
            }
        }
        Some("error") => {
            let message = lines.next().unwrap_or("Picker failed");
            PickerOutcome::Failed(message.to_string())
        }
        Some(_) => PickerOutcome::Failed("Picker returned an unknown result".into()),
    }
}

/// Hand the Android VM/activity pointers over once, from
/// `android_main`. No-op on desktop.
#[cfg_attr(not(target_os = "android"), allow(dead_code))]
pub fn init_android(vm: usize, activity: usize) {
    #[cfg(target_os = "android")]
    android::init(vm, activity);
    #[cfg(not(target_os = "android"))]
    let _ = (vm, activity);
}

/// Open the system picker. Errors are readable status strings.
pub fn open_picker(kind: PickerKind) -> Result<(), String> {
    #[cfg(target_os = "android")]
    {
        android::open(kind)
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = kind;
        Err("System picker is Android-only — use the file list or typed path".into())
    }
}

/// Poll for the picker result; call once per frame while
/// waiting. Desktop never has a result.
pub fn poll_picker() -> PickerOutcome {
    #[cfg(target_os = "android")]
    {
        android::poll()
    }
    #[cfg(not(target_os = "android"))]
    {
        PickerOutcome::Waiting
    }
}

#[cfg(target_os = "android")]
mod android {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use jni::objects::{JObject, JString, JValue};
    use jni::{jni_sig, jni_str, Env, JavaVM};

    use super::{parse_result, PickerKind, PickerOutcome};

    static VM: AtomicUsize = AtomicUsize::new(0);
    static ACTIVITY: AtomicUsize = AtomicUsize::new(0);

    pub fn init(vm: usize, activity: usize) {
        VM.store(vm, Ordering::SeqCst);
        ACTIVITY.store(activity, Ordering::SeqCst);
    }

    fn with_activity<T>(
        what: &str,
        run: impl FnOnce(&mut Env, &JObject) -> Result<T, jni::errors::Error>,
    ) -> Result<T, String> {
        let (vm, activity) = (VM.load(Ordering::SeqCst), ACTIVITY.load(Ordering::SeqCst));
        if vm == 0 || activity == 0 {
            return Err("Android is not ready yet; try again".into());
        }
        // SAFETY: both pointers come from android-activity in
        // `android_main` and stay valid for the activity's life.
        let vm = unsafe { JavaVM::from_raw(vm as *mut _) };
        vm.attach_current_thread(|env| -> Result<T, jni::errors::Error> {
            let activity = unsafe { JObject::from_raw(env, activity as _) };
            let result = run(env, &activity);
            if result.is_err() {
                // Never hand a pending Java exception back to
                // the event loop.
                env.exception_clear();
            }
            result
        })
        .map_err(|error| {
            let text = error.to_string();
            let first = text.lines().next().unwrap_or("unknown error");
            format!("{what} failed: {first}")
        })
    }

    pub fn open(kind: PickerKind) -> Result<(), String> {
        with_activity("Opening the file picker", |env, activity| {
            let kind = env.new_string(kind.java_name())?;
            env.call_method(
                activity,
                jni_str!("ainforgeOpenDocumentPicker"),
                jni_sig!("(Ljava/lang/String;)V"),
                &[JValue::Object(&kind)],
            )?;
            Ok(())
        })
    }

    pub fn poll() -> PickerOutcome {
        // A JNI failure here must not spin forever: report it
        // as the outcome so the UI stops waiting.
        match with_activity("Checking the file picker", |env, activity| {
            // Resolve the class from the activity instance:
            // FindClass from a native thread uses the system
            // class loader and cannot see app classes.
            let class = env.get_object_class(activity)?;
            let value = env
                .call_static_method(
                    &class,
                    jni_str!("ainforgeTakePickerResult"),
                    jni_sig!("()Ljava/lang/String;"),
                    &[],
                )?
                .l()?;
            if value.is_null() {
                return Ok(String::new());
            }
            env.cast_local::<JString>(value)?.try_to_string(env)
        }) {
            Ok(raw) => parse_result(&raw),
            Err(error) => PickerOutcome::Failed(error),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_result_is_waiting() {
        assert_eq!(parse_result(""), PickerOutcome::Waiting);
    }

    #[test]
    fn cancelled_result() {
        assert_eq!(parse_result("cancelled"), PickerOutcome::Cancelled);
    }

    #[test]
    fn ok_result_carries_path_and_name() {
        let outcome =
            parse_result("ok\n/data/cache/picked-imports/crimson_fox.glb\ncrimson_fox.glb");
        assert_eq!(
            outcome,
            PickerOutcome::Picked(PickedFile {
                path: PathBuf::from("/data/cache/picked-imports/crimson_fox.glb"),
                display_name: "crimson_fox.glb".into(),
            })
        );
    }

    #[test]
    fn error_result_carries_message() {
        assert_eq!(
            parse_result("error\nFile is over the 64 MiB import cap"),
            PickerOutcome::Failed("File is over the 64 MiB import cap".into())
        );
    }

    #[test]
    fn malformed_results_fail_honestly() {
        assert!(matches!(parse_result("ok\n"), PickerOutcome::Failed(_)));
        assert!(matches!(parse_result("wat"), PickerOutcome::Failed(_)));
    }
}
