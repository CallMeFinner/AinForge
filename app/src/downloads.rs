//! Exporting a model file where the user can reach it.
//!
//! Android 10+ (API 29+): MediaStore Downloads collection under
//! `Download/AinForge`. Scoped storage lets an app insert its own
//! downloads with no permission at all, so the manifest stays
//! permission-free.
//!
//! Android 9 (API 28, our minSdk): public Downloads would need the
//! broad `WRITE_EXTERNAL_STORAGE` permission and a runtime prompt,
//! just for one old version. Instead the file goes to the
//! app-specific external Downloads folder
//! (`Android/data/<package>/files/Download`, also permission-free)
//! and the returned location string says so plainly, so the status
//! line never claims public Downloads when it is not.
//!
//! Desktop (development): `./exports/<name>` under the working
//! directory, matching where projects already live.
//!
//! One destination only — no hidden internal copy. The returned
//! string is the truth about where the bytes went. Existing files
//! are never overwritten: MediaStore uniquifies the display name
//! itself (and we read the final name back), while the filesystem
//! paths pick `name (1).ext`, `name (2).ext`, …

/// Hand the Android VM/activity pointers over once, from
/// `android_main` (`app.vm_as_ptr() as usize`,
/// `app.activity_as_ptr() as usize`). No-op on desktop, so the
/// caller needs no `cfg`.
#[cfg_attr(not(target_os = "android"), allow(dead_code))]
pub fn init_android(vm: usize, activity: usize) {
    #[cfg(target_os = "android")]
    android::init(vm, activity);
    #[cfg(not(target_os = "android"))]
    let _ = (vm, activity);
}

/// Save `bytes` as `file_name` (e.g. `cube.glb`) and return a
/// human-readable location such as `Downloads/AinForge/cube.glb`.
/// `mime` is the MediaStore MIME type; pass e.g.
/// `model/gltf-binary`, `text/plain` (OBJ), or
/// `application/octet-stream` (RBXMX). Errors are readable
/// strings for the status line; this never panics on a JNI or
/// filesystem failure.
pub fn save_export(file_name: &str, bytes: &[u8], mime: &str) -> Result<String, String> {
    let name = sanitize_file_name(file_name)?;
    let mime = if mime.trim().is_empty() {
        "application/octet-stream"
    } else {
        mime.trim()
    };
    #[cfg(target_os = "android")]
    {
        android::save(&name, bytes, mime)
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = mime; // MIME only matters to MediaStore.
        save_desktop(&name, bytes)
    }
}

/// Strip anything that could escape the target folder: path
/// separators and control characters become `_`, leading dots and
/// spaces go (no hidden files, no `..`). What is left must still
/// have a real stem before the extension.
fn sanitize_file_name(file_name: &str) -> Result<String, String> {
    let cleaned: String = file_name
        .chars()
        .map(|c| {
            if c == '/' || c == '\\' || c.is_control() {
                '_'
            } else {
                c
            }
        })
        .collect();
    let name = cleaned.trim().trim_start_matches(['.', ' ']).trim_end();
    let stem = name.rsplit_once('.').map_or(name, |(stem, _)| stem);
    if stem.trim().is_empty() {
        return Err(format!("\"{file_name}\" is not a usable file name"));
    }
    Ok(name.to_string())
}

/// `dir/name`, or `dir/name (1).ext` etc. when taken. Used by the
/// filesystem destinations; MediaStore does its own uniquifying.
#[cfg(not(target_os = "android"))]
fn unique_path(dir: &std::path::Path, name: &str) -> std::path::PathBuf {
    let first = dir.join(name);
    if !first.exists() {
        return first;
    }
    let (stem, ext) = match name.rsplit_once('.') {
        Some((stem, ext)) if !stem.is_empty() => (stem, Some(ext)),
        _ => (name, None),
    };
    for n in 1.. {
        let candidate = match ext {
            Some(ext) => dir.join(format!("{stem} ({n}).{ext}")),
            None => dir.join(format!("{stem} ({n})")),
        };
        if !candidate.exists() {
            return candidate;
        }
    }
    unreachable!("the counter above always finds a free name")
}

#[cfg(not(target_os = "android"))]
fn save_desktop(name: &str, bytes: &[u8]) -> Result<String, String> {
    let dir = std::path::Path::new("exports");
    std::fs::create_dir_all(dir)
        .map_err(|e| format!("Could not create the exports folder: {e}"))?;
    let path = unique_path(dir, name);
    std::fs::write(&path, bytes).map_err(|e| format!("Could not write {}: {e}", path.display()))?;
    Ok(path.display().to_string())
}

#[cfg(target_os = "android")]
mod android {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use jni::objects::{JObject, JString, JValue};
    use jni::{jni_sig, jni_str, Env, JavaVM};

    static VM: AtomicUsize = AtomicUsize::new(0);
    static ACTIVITY: AtomicUsize = AtomicUsize::new(0);

    pub fn init(vm: usize, activity: usize) {
        VM.store(vm, Ordering::SeqCst);
        ACTIVITY.store(activity, Ordering::SeqCst);
    }

    /// One error type for the JNI closure: Java/JNI failures keep
    /// their message, our own checks carry a plain sentence.
    enum SaveError {
        Jni(jni::errors::Error),
        Message(String),
    }

    impl From<jni::errors::Error> for SaveError {
        fn from(error: jni::errors::Error) -> Self {
            SaveError::Jni(error)
        }
    }

    impl SaveError {
        fn into_string(self) -> String {
            match self {
                // A caught Java exception's Display includes a
                // stack trace; the first line is the useful part
                // for a status line.
                SaveError::Jni(error) => {
                    let text = error.to_string();
                    let first = text.lines().next().unwrap_or("unknown error");
                    format!("Android export failed: {first}")
                }
                SaveError::Message(message) => message,
            }
        }
    }

    type SaveResult<T> = Result<T, SaveError>;

    pub fn save(name: &str, bytes: &[u8], mime: &str) -> Result<String, String> {
        let (vm, activity) = (VM.load(Ordering::SeqCst), ACTIVITY.load(Ordering::SeqCst));
        if vm == 0 || activity == 0 {
            return Err("Android is not ready yet; try the export again".into());
        }
        // SAFETY: both pointers come from android-activity in
        // `android_main` and stay valid for the activity's life,
        // which covers every export the UI can trigger.
        let vm = unsafe { JavaVM::from_raw(vm as *mut _) };
        vm.attach_current_thread(|env| -> SaveResult<String> {
            let activity = unsafe { JObject::from_raw(env, activity as _) };
            let result = save_with_activity(env, &activity, name, bytes, mime);
            if result.is_err() {
                // Never hand a pending Java exception back to the
                // event loop.
                env.exception_clear();
            }
            result
        })
        .map_err(SaveError::into_string)
    }

    fn save_with_activity(
        env: &mut Env,
        activity: &JObject,
        name: &str,
        bytes: &[u8],
        mime: &str,
    ) -> SaveResult<String> {
        let sdk = env
            .get_static_field(
                jni_str!("android/os/Build$VERSION"),
                jni_str!("SDK_INT"),
                jni_sig!("I"),
            )?
            .i()?;
        if sdk >= 29 {
            save_to_downloads(env, activity, name, bytes, mime)
        } else {
            save_to_app_downloads(env, activity, name, bytes)
        }
    }

    /// API 29+: insert into the MediaStore Downloads collection.
    /// `IS_PENDING` keeps the half-written file invisible to other
    /// apps until the bytes are in; any failure deletes the entry
    /// again so Downloads never shows a broken export.
    fn save_to_downloads(
        env: &mut Env,
        activity: &JObject,
        name: &str,
        bytes: &[u8],
        mime: &str,
    ) -> SaveResult<String> {
        let resolver = env
            .call_method(
                activity,
                jni_str!("getContentResolver"),
                jni_sig!("()Landroid/content/ContentResolver;"),
                &[],
            )?
            .l()?;
        let values = new_content_values(env)?;
        // Column names are the MediaStore constants' values:
        // DISPLAY_NAME, MIME_TYPE, RELATIVE_PATH, IS_PENDING.
        put_string(env, &values, "_display_name", name)?;
        put_string(env, &values, "mime_type", mime)?;
        put_string(env, &values, "relative_path", "Download/AinForge")?;
        put_int(env, &values, "is_pending", 1)?;

        let collection = env
            .get_static_field(
                jni_str!("android/provider/MediaStore$Downloads"),
                jni_str!("EXTERNAL_CONTENT_URI"),
                jni_sig!("Landroid/net/Uri;"),
            )?
            .l()?;
        let uri = env
            .call_method(
                &resolver,
                jni_str!("insert"),
                jni_sig!("(Landroid/net/Uri;Landroid/content/ContentValues;)Landroid/net/Uri;"),
                &[JValue::Object(&collection), JValue::Object(&values)],
            )?
            .l()?;
        if uri.is_null() {
            return Err(SaveError::Message(
                "Android would not create the file in Downloads/AinForge".into(),
            ));
        }

        if let Err(error) = write_entry(env, &resolver, &uri, bytes) {
            delete_entry(env, &resolver, &uri);
            return Err(error);
        }

        // MediaStore may have uniquified the name ("cube (1).glb")
        // when one already existed; report the real one. Best
        // effort: a failed query still leaves a saved file.
        let shown_name = query_display_name(env, &resolver, &uri)
            .unwrap_or_else(|_| {
                env.exception_clear();
                None
            })
            .unwrap_or_else(|| name.to_string());
        Ok(format!("Downloads/AinForge/{shown_name}"))
    }

    /// Open the pending entry, write the bytes in chunks (a big
    /// GLB should not become one giant Java byte array), close,
    /// then clear `IS_PENDING` to publish the file.
    fn write_entry(
        env: &mut Env,
        resolver: &JObject,
        uri: &JObject,
        bytes: &[u8],
    ) -> SaveResult<()> {
        let mode = env.new_string("w")?;
        let stream = env
            .call_method(
                resolver,
                jni_str!("openOutputStream"),
                jni_sig!("(Landroid/net/Uri;Ljava/lang/String;)Ljava/io/OutputStream;"),
                &[JValue::Object(uri), JValue::Object(&mode)],
            )?
            .l()?;
        if stream.is_null() {
            return Err(SaveError::Message(
                "Android would not open the new Downloads file for writing".into(),
            ));
        }
        let written = write_chunks(env, &stream, bytes);
        // Close either way; a close failure only matters when the
        // write itself succeeded.
        let closed = env.call_method(&stream, jni_str!("close"), jni_sig!("()V"), &[]);
        written?;
        closed?;

        let values = new_content_values(env)?;
        put_int(env, &values, "is_pending", 0)?;
        env.call_method(
            resolver,
            jni_str!("update"),
            jni_sig!(
                "(Landroid/net/Uri;Landroid/content/ContentValues;\
                 Ljava/lang/String;[Ljava/lang/String;)I"
            ),
            &[
                JValue::Object(uri),
                JValue::Object(&values),
                JValue::Object(&JObject::null()),
                JValue::Object(&JObject::null()),
            ],
        )?;
        Ok(())
    }

    fn write_chunks(env: &mut Env, stream: &JObject, bytes: &[u8]) -> SaveResult<()> {
        const CHUNK: usize = 256 * 1024;
        for chunk in bytes.chunks(CHUNK) {
            let array = env.byte_array_from_slice(chunk)?;
            env.call_method(
                stream,
                jni_str!("write"),
                jni_sig!("([B)V"),
                &[JValue::Object(array.as_ref())],
            )?;
        }
        Ok(())
    }

    /// Best-effort cleanup of a failed entry; the original error
    /// is the one worth reporting.
    fn delete_entry(env: &mut Env, resolver: &JObject, uri: &JObject) {
        env.exception_clear();
        let _ = env.call_method(
            resolver,
            jni_str!("delete"),
            jni_sig!("(Landroid/net/Uri;Ljava/lang/String;[Ljava/lang/String;)I"),
            &[
                JValue::Object(uri),
                JValue::Object(&JObject::null()),
                JValue::Object(&JObject::null()),
            ],
        );
        env.exception_clear();
    }

    /// The entry's final `_display_name`, after any uniquifying.
    fn query_display_name(
        env: &mut Env,
        resolver: &JObject,
        uri: &JObject,
    ) -> SaveResult<Option<String>> {
        let column = env.new_string("_display_name")?;
        // A one-element String[] holding the column name.
        let projection = env.new_object_array(1, jni_str!("java/lang/String"), &column)?;
        let cursor = env
            .call_method(
                resolver,
                jni_str!("query"),
                jni_sig!(
                    "(Landroid/net/Uri;[Ljava/lang/String;Ljava/lang/String;\
                     [Ljava/lang/String;Ljava/lang/String;)Landroid/database/Cursor;"
                ),
                &[
                    JValue::Object(uri),
                    JValue::Object(AsRef::<JObject>::as_ref(&projection)),
                    JValue::Object(&JObject::null()),
                    JValue::Object(&JObject::null()),
                    JValue::Object(&JObject::null()),
                ],
            )?
            .l()?;
        if cursor.is_null() {
            return Ok(None);
        }
        let found = (|| -> SaveResult<Option<String>> {
            let has_row = env
                .call_method(&cursor, jni_str!("moveToFirst"), jni_sig!("()Z"), &[])?
                .z()?;
            if !has_row {
                return Ok(None);
            }
            let value = env
                .call_method(
                    &cursor,
                    jni_str!("getString"),
                    jni_sig!("(I)Ljava/lang/String;"),
                    &[JValue::Int(0)],
                )?
                .l()?;
            if value.is_null() {
                return Ok(None);
            }
            let text = env.cast_local::<JString>(value)?.try_to_string(env)?;
            Ok(Some(text))
        })();
        let _ = env.call_method(&cursor, jni_str!("close"), jni_sig!("()V"), &[]);
        found
    }

    /// API 28 fallback: the app-specific external Downloads
    /// folder. No permission, but only reachable through a file
    /// manager (Android/data/…), so the returned string names the
    /// real path instead of pretending it is public Downloads.
    fn save_to_app_downloads(
        env: &mut Env,
        activity: &JObject,
        name: &str,
        bytes: &[u8],
    ) -> SaveResult<String> {
        // Environment.DIRECTORY_DOWNLOADS is the string "Download".
        let kind = env.new_string("Download")?;
        let dir = env
            .call_method(
                activity,
                jni_str!("getExternalFilesDir"),
                jni_sig!("(Ljava/lang/String;)Ljava/io/File;"),
                &[JValue::Object(&kind)],
            )?
            .l()?;
        if dir.is_null() {
            return Err(SaveError::Message(
                "No external storage is available for the export".into(),
            ));
        }
        let path = env
            .call_method(
                &dir,
                jni_str!("getAbsolutePath"),
                jni_sig!("()Ljava/lang/String;"),
                &[],
            )?
            .l()?;
        let dir = env.cast_local::<JString>(path)?.try_to_string(env)?;
        let dir = std::path::PathBuf::from(dir);
        std::fs::create_dir_all(&dir)
            .map_err(|e| SaveError::Message(format!("Could not create {}: {e}", dir.display())))?;
        let path = unique_path(&dir, name);
        std::fs::write(&path, bytes)
            .map_err(|e| SaveError::Message(format!("Could not write {}: {e}", path.display())))?;
        Ok(format!(
            "{} (app folder — Android 9 needs a permission for public Downloads)",
            path.display()
        ))
    }

    /// Same `name (1).ext` uniquifying as the desktop path.
    fn unique_path(dir: &std::path::Path, name: &str) -> std::path::PathBuf {
        let first = dir.join(name);
        if !first.exists() {
            return first;
        }
        let (stem, ext) = match name.rsplit_once('.') {
            Some((stem, ext)) if !stem.is_empty() => (stem, Some(ext)),
            _ => (name, None),
        };
        for n in 1.. {
            let candidate = match ext {
                Some(ext) => dir.join(format!("{stem} ({n}).{ext}")),
                None => dir.join(format!("{stem} ({n})")),
            };
            if !candidate.exists() {
                return candidate;
            }
        }
        unreachable!("the counter above always finds a free name")
    }

    fn new_content_values<'local>(env: &mut Env<'local>) -> SaveResult<JObject<'local>> {
        Ok(env.new_object(
            jni_str!("android/content/ContentValues"),
            jni_sig!("()V"),
            &[],
        )?)
    }

    fn put_string(env: &mut Env, values: &JObject, key: &str, value: &str) -> SaveResult<()> {
        let key = env.new_string(key)?;
        let value = env.new_string(value)?;
        env.call_method(
            values,
            jni_str!("put"),
            jni_sig!("(Ljava/lang/String;Ljava/lang/String;)V"),
            &[JValue::Object(&key), JValue::Object(&value)],
        )?;
        Ok(())
    }

    fn put_int(env: &mut Env, values: &JObject, key: &str, value: i32) -> SaveResult<()> {
        let key = env.new_string(key)?;
        let boxed = env.new_object(
            jni_str!("java/lang/Integer"),
            jni_sig!("(I)V"),
            &[JValue::Int(value)],
        )?;
        env.call_method(
            values,
            jni_str!("put"),
            jni_sig!("(Ljava/lang/String;Ljava/lang/Integer;)V"),
            &[JValue::Object(&key), JValue::Object(&boxed)],
        )?;
        Ok(())
    }
}
