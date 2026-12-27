package com.ainsoft.forge;

import android.app.NativeActivity;
import android.content.ActivityNotFoundException;
import android.content.ClipData;
import android.content.Intent;
import android.database.Cursor;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.provider.OpenableColumns;
import android.view.Display;
import android.view.WindowManager;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.List;
import java.util.Locale;

/**
 * The one Java class in AinForge. Everything else is Rust.
 *
 * Why it exists: scoped storage (Android 10+) does not let the
 * app read a user file from a typed path such as
 * /storage/emulated/0/Download/AinForge/model.glb -- that is a
 * permission denial, and the folder listing comes back empty.
 * The supported route is the Storage Access Framework: fire
 * ACTION_OPEN_DOCUMENT, the system picker grants read access to
 * the files the user taps, and the result URIs arrive in
 * onActivityResult. A plain android.app.NativeActivity has no
 * Java code to override that callback, so this subclass adds
 * exactly that and nothing else. No storage permission is
 * requested; the grant covers only the picked file.
 *
 * Flow: Rust calls ainforgeOpenDocumentPicker(kind) over JNI.
 * The picker launches on the UI thread. On a pick, a worker
 * thread streams the URI into cacheDir/picked-imports (capped,
 * never whole-file in memory) and queues a result string.
 * Rust polls ainforgeTakePickerResult() once per frame while
 * waiting. Result format, newline-separated:
 *   "ok\n<cache path>\n<display name>"
 *   "cancelled"
 *   "error\n<readable message>"
 * An empty string means still waiting.
 */
public class MainActivity extends NativeActivity {

    private static final int REQUEST_PICK_DOCUMENT = 4107;

    /** Matches the Rust import cap (MAX_IMPORT_FILE_BYTES). */
    private static final long MAX_PICKED_BYTES = 64L * 1024L * 1024L;

    /** Matches MAX_MTL_BYTES in import_ui.rs. */
    private static final long MAX_LIBRARY_BYTES = 16L * 1024L * 1024L;

    private static final Deque<String> RESULTS = new ArrayDeque<>();

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        preferHighRefreshRate();
    }

    @Override
    protected void onResume() {
        super.onResume();
        // The system may have reset the mode while another app
        // was in front; asking again is one attribute write.
        preferHighRefreshRate();
    }

    /**
     * Many phones keep an app at 60 Hz unless it asks for more.
     * Picks the fastest mode up to the renderer's 144 FPS cap
     * at the current resolution (90 Hz on the A3x test phone,
     * 120/144 Hz where the panel offers it). A panel faster
     * than the cap steps down to the fastest mode under it so
     * pacing lands on even refreshes; if that would mean
     * dropping under 90 Hz, the current mode stays.
     */
    private void preferHighRefreshRate() {
        Display display = (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R)
                ? getDisplay()
                : getWindowManager().getDefaultDisplay();
        if (display == null) {
            return;
        }
        Display.Mode current = display.getMode();
        Display.Mode best = null;
        for (Display.Mode mode : display.getSupportedModes()) {
            if (mode.getPhysicalWidth() == current.getPhysicalWidth()
                    && mode.getPhysicalHeight() == current.getPhysicalHeight()
                    && mode.getRefreshRate() < 145f
                    && (best == null || mode.getRefreshRate() > best.getRefreshRate())) {
                best = mode;
            }
        }
        if (best == null
                || (current.getRefreshRate() > 145f && best.getRefreshRate() < 89f)) {
            return;
        }
        WindowManager.LayoutParams params = getWindow().getAttributes();
        if (params.preferredDisplayModeId != best.getModeId()) {
            params.preferredDisplayModeId = best.getModeId();
            getWindow().setAttributes(params);
        }
    }

    /**
     * Called from Rust (JNI) on the native thread; the intent
     * itself is launched on the UI thread, where
     * startActivityForResult belongs.
     *
     * kind is "model" (GLB/OBJ/.aforge -- MIME types for these
     * are unreliable across file managers, so the picker shows
     * everything and Rust validates the extension) or
     * "texture" (PNG/JPEG only).
     */
    public void ainforgeOpenDocumentPicker(final String kind) {
        runOnUiThread(new Runnable() {
            @Override
            public void run() {
                Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
                intent.addCategory(Intent.CATEGORY_OPENABLE);
                if ("texture".equals(kind)) {
                    intent.setType("image/*");
                    intent.putExtra(Intent.EXTRA_MIME_TYPES,
                            new String[]{"image/png", "image/jpeg"});
                } else {
                    intent.setType("*/*");
                    // An OBJ keeps its colors in a second .mtl
                    // file, so both must be pickable at once.
                    intent.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true);
                }
                intent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
                try {
                    startActivityForResult(intent, REQUEST_PICK_DOCUMENT);
                } catch (ActivityNotFoundException e) {
                    queueResult("error\nNo file picker app found on this phone");
                }
            }
        });
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode != REQUEST_PICK_DOCUMENT) {
            return;
        }
        final List<Uri> picked = pickedUris(data);
        if (resultCode != RESULT_OK || picked.isEmpty()) {
            queueResult("cancelled");
            return;
        }
        // Copy off the UI thread: a 15 MB character GLB through a
        // document provider can take a moment, and the grant is
        // only guaranteed while this activity lives, so the bytes
        // land in our own cache before Rust touches them.
        new Thread(new Runnable() {
            @Override
            public void run() {
                copyPickedFiles(picked);
            }
        }, "ainforge-picker-copy").start();
    }

    private static List<Uri> pickedUris(Intent data) {
        List<Uri> uris = new ArrayList<>();
        if (data == null) {
            return uris;
        }
        ClipData clip = data.getClipData();
        if (clip != null) {
            for (int i = 0; i < clip.getItemCount(); i++) {
                Uri uri = clip.getItemAt(i).getUri();
                if (uri != null) {
                    uris.add(uri);
                }
            }
        }
        if (uris.isEmpty() && data.getData() != null) {
            uris.add(data.getData());
        }
        return uris;
    }

    /** Rust polls this; empty string means no result yet. */
    public static String ainforgeTakePickerResult() {
        synchronized (RESULTS) {
            String result = RESULTS.pollFirst();
            return (result != null) ? result : "";
        }
    }

    private static void queueResult(String result) {
        synchronized (RESULTS) {
            RESULTS.addLast(result);
        }
    }

    /**
     * One model, optionally with the .mtl that goes with an OBJ.
     * The .mtl is stored as "<cached obj stem>.mtl", which is
     * where the Rust loader looks for it.
     */
    private void copyPickedFiles(List<Uri> uris) {
        Uri model = null;
        String modelName = null;
        List<Uri> libraries = new ArrayList<>();
        List<String> libraryNames = new ArrayList<>();
        for (Uri uri : uris) {
            String name = queryDisplayName(uri);
            if (name.toLowerCase(Locale.ROOT).endsWith(".mtl")) {
                libraries.add(uri);
                libraryNames.add(name);
            } else if (model == null) {
                model = uri;
                modelName = name;
            } else {
                queueResult("error\nPick one model at a time");
                return;
            }
        }
        if (model == null) {
            queueResult("error\nPick the .obj together with its .mtl");
            return;
        }
        Uri library = null;
        if (!libraries.isEmpty()) {
            if (!modelName.toLowerCase(Locale.ROOT).endsWith(".obj")) {
                queueResult("error\nA .mtl file only goes with an .obj");
                return;
            }
            // Several libraries: take the one named like the model.
            int match = (libraries.size() == 1) ? 0 : -1;
            for (int i = 0; i < libraryNames.size(); i++) {
                if (stemOf(libraryNames.get(i)).equalsIgnoreCase(stemOf(modelName))) {
                    match = i;
                }
            }
            if (match < 0) {
                queueResult("error\nPick only the .mtl that belongs to the model");
                return;
            }
            library = libraries.get(match);
        }
        File dir = new File(getCacheDir(), "picked-imports");
        if (!dir.isDirectory() && !dir.mkdirs()) {
            queueResult("error\nCould not create the import cache folder");
            return;
        }
        File out = uniqueFile(dir, sanitizeName(modelName));
        String error = copyTo(model, out, MAX_PICKED_BYTES,
                "File is over the 64 MiB import cap");
        if (error == null && out.getName().toLowerCase(Locale.ROOT).endsWith(".obj")) {
            File sidecar = new File(dir, stemOf(out.getName()) + ".mtl");
            // A leftover from an earlier pick must not color this one.
            //noinspection ResultOfMethodCallIgnored
            sidecar.delete();
            if (library != null) {
                error = copyTo(library, sidecar, MAX_LIBRARY_BYTES,
                        "The .mtl file is over the 16 MiB cap");
                if (error != null) {
                    //noinspection ResultOfMethodCallIgnored
                    out.delete();
                }
            }
        }
        if (error != null) {
            queueResult("error\n" + error);
            return;
        }
        queueResult("ok\n" + out.getAbsolutePath() + "\n" + modelName);
    }

    /** Streams uri into out; returns null, or why it failed. */
    private String copyTo(Uri uri, File out, long cap, String overCap) {
        if (querySize(uri) > cap) {
            return overCap;
        }
        long total = 0;
        try (InputStream in = getContentResolver().openInputStream(uri);
             OutputStream stream = new FileOutputStream(out)) {
            if (in == null) {
                throw new IOException("provider returned no stream");
            }
            byte[] buffer = new byte[256 * 1024];
            int read;
            while ((read = in.read(buffer)) != -1) {
                total += read;
                if (total > cap) {
                    stream.close();
                    //noinspection ResultOfMethodCallIgnored
                    out.delete();
                    return overCap;
                }
                stream.write(buffer, 0, read);
            }
        } catch (IOException | SecurityException e) {
            //noinspection ResultOfMethodCallIgnored
            out.delete();
            return "Could not read the picked file: " + e.getMessage();
        }
        return null;
    }

    private static String stemOf(String name) {
        int dot = name.lastIndexOf('.');
        return (dot > 0) ? name.substring(0, dot) : name;
    }

    private String queryDisplayName(Uri uri) {
        try (Cursor cursor = getContentResolver().query(
                uri, new String[]{OpenableColumns.DISPLAY_NAME}, null, null, null)) {
            if (cursor != null && cursor.moveToFirst()) {
                String name = cursor.getString(0);
                if (name != null && !name.trim().isEmpty()) {
                    return name.trim();
                }
            }
        } catch (RuntimeException ignored) {
            // Fall through to the generic name below.
        }
        return "picked-file";
    }

    private long querySize(Uri uri) {
        try (Cursor cursor = getContentResolver().query(
                uri, new String[]{OpenableColumns.SIZE}, null, null, null)) {
            if (cursor != null && cursor.moveToFirst() && !cursor.isNull(0)) {
                return cursor.getLong(0);
            }
        } catch (RuntimeException ignored) {
            // Unknown size; the streaming cap still applies.
        }
        return -1;
    }

    /**
     * Keep the extension (Rust routes on it), drop anything that
     * could escape the cache folder or break the result format.
     */
    private static String sanitizeName(String name) {
        String cleaned = name.replaceAll("[/\\\\\\p{Cntrl}]", "_").trim();
        while (cleaned.startsWith(".")) {
            cleaned = cleaned.substring(1);
        }
        if (cleaned.isEmpty()) {
            cleaned = "picked-file";
        }
        if (cleaned.length() > 120) {
            int dot = cleaned.lastIndexOf('.');
            String ext = (dot > 0) ? cleaned.substring(dot) : "";
            cleaned = cleaned.substring(0, 120 - ext.length()) + ext;
        }
        return cleaned;
    }

    private static File uniqueFile(File dir, String name) {
        File first = new File(dir, name);
        if (!first.exists()) {
            return first;
        }
        int dot = name.lastIndexOf('.');
        String stem = (dot > 0) ? name.substring(0, dot) : name;
        String ext = (dot > 0) ? name.substring(dot) : "";
        for (int n = 1; ; n++) {
            File candidate = new File(dir, stem + " (" + n + ")" + ext);
            if (!candidate.exists()) {
                return candidate;
            }
        }
    }
}
