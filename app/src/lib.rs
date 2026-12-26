//! AinForge editor: a 3D viewport with the Thumb Forge egui shell
//! over it. `app` owns state and the frame loop, `ui` owns the
//! layout, `gpu` owns the wgpu surface, `quality` the viewport
//! resolution tiers, `cloud` owns the optional
//! account/project sync, `avatar` the Discord avatar image
//! (guest local editing needs none of it).

mod app;
mod avatar;
mod browser;
mod cloud;
mod downloads;
mod gpu;
mod picker;
mod quality;
mod ui;
mod zoom;

use std::path::PathBuf;

use winit::event_loop::{ControlFlow, EventLoop};

use app::App;

/// Minimal logger: stderr reaches logcat on Android and the
/// terminal on desktop, so crashes leave a trace either way.
struct StderrLogger;

impl log::Log for StderrLogger {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        metadata.level() <= log::Level::Info
    }

    fn log(&self, record: &log::Record) {
        if self.enabled(record.metadata()) {
            eprintln!("[AinForge {}] {}", record.level(), record.args());
        }
    }

    fn flush(&self) {}
}

fn init_logging() {
    let _ = log::set_logger(&StderrLogger);
    log::set_max_level(log::LevelFilter::Info);
}

fn run_with_event_loop(event_loop: EventLoop<()>, data_dir: Option<PathBuf>) {
    let mut app = App::new(data_dir);
    // Redraw requests drive the frame loop. Poll would spin a CPU
    // core while the app is in the background.
    event_loop.set_control_flow(ControlFlow::Wait);
    if let Err(error) = event_loop.run_app(&mut app) {
        log::error!("event loop error: {error}");
    }
}

/// Desktop entry (development). Android uses `android_main` below.
/// Projects go in a subfolder of the working directory; exports
/// go to ./exports (see downloads.rs).
pub fn run() {
    init_logging();
    match EventLoop::new() {
        Ok(event_loop) => run_with_event_loop(event_loop, std::env::current_dir().ok()),
        Err(error) => log::error!("event loop creation failed: {error}"),
    }
}

/// Android entry point, called by NativeActivity. The AndroidApp
/// handle must be handed to winit so it can drive lifecycle/input.
#[cfg(target_os = "android")]
#[unsafe(no_mangle)]
fn android_main(app: winit::platform::android::activity::AndroidApp) {
    use winit::platform::android::EventLoopBuilderExtAndroid;

    init_logging();
    // Full screen: hide status/navigation bars, draw edge to edge.
    app.set_window_flags(
        winit::platform::android::activity::WindowManagerFlags::FULLSCREEN
            | winit::platform::android::activity::WindowManagerFlags::LAYOUT_IN_SCREEN,
        winit::platform::android::activity::WindowManagerFlags::empty(),
    );
    // Exports go to public Downloads/AinForge through MediaStore;
    // the saver needs the VM and activity pointers before the
    // handle moves into the event loop builder.
    downloads::init_android(app.vm_as_ptr() as usize, app.activity_as_ptr() as usize);
    // Same pointers for the ACTION_VIEW browser intent used by
    // Discord sign-in (see browser.rs).
    browser::init_android(app.vm_as_ptr() as usize, app.activity_as_ptr() as usize);
    // Same pointers for the system file picker (see picker.rs).
    picker::init_android(app.vm_as_ptr() as usize, app.activity_as_ptr() as usize);
    // Private app storage: projects/ lives here, no storage
    // permission needed.
    let data_dir = app.internal_data_path();
    match EventLoop::builder().with_android_app(app).build() {
        Ok(event_loop) => run_with_event_loop(event_loop, data_dir),
        Err(error) => log::error!("event loop creation failed: {error}"),
    }
}
