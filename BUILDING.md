# Building AinForge

AinForge is a Rust app. Android loads the Rust library through
`MainActivity`, a thin `NativeActivity` subclass (the one Java
class, for the system file picker); Gradle packages both into
an APK.

## Requirements

- Rust 1.100.1 (pinned in `rust-toolchain.toml`), with the
  `aarch64-linux-android` and `armv7-linux-androideabi` targets.
- cargo-ndk 4.1.2 (`cargo install cargo-ndk --version 4.1.2 --locked`).
- Android SDK platform 35, build-tools 35.0.0, NDK 27.2.12479018.
- JDK 17 and Gradle 8.11.1 for the APK step.

## Checks (no phone needed)

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
```

## Desktop run (development)

```sh
cargo run -p ainforge
```

Opens the editor window on Linux/Windows/macOS. Mouse: drag to
orbit, right-drag to pan, wheel to zoom, click the cube to select.

## Android APK

One command: the Gradle build compiles the Rust library itself
(`buildRustLibs` is hooked into `preBuild`), so the APK can never
be packaged without the `.so`. The Rust build pins the native
platform level to minSdk with `-P 28`, so the library never
references newer Android APIs.

```sh
cd android
gradle assembleDebug --no-daemon
```

The APK lands at
`android/app/build/outputs/apk/debug/app-debug.apk`.
Add `-Pabi=arm64` or `-Pabi=armv7` to the Gradle command for a
single-ABI APK; the default is universal (both ABIs).

## CI

GitHub Actions runs the checks above, then builds universal, arm64,
and armv7 debug APKs and uploads them as artifacts. In CI the Rust
library is built in its own step per variant, and Gradle is called
with `-PskipRustBuild` so it is not compiled twice. The workflow
file is prepared outside the repository and takes effect once it is
placed at `.github/workflows/android.yml`.
