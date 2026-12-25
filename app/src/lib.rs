//! AinForge editor: a 3D viewport with the Thumb Forge egui shell
//! over it. `app` owns state and the frame loop, `ui` owns the
//! layout, `gpu` owns the wgpu surface.

mod app;
mod gpu;
mod ui;
mod zoom;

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

fn run_with_event_loop(event_loop: EventLoop<()>) {
    let mut app = App::default();
    // Redraw requests drive the frame loop. Poll would spin a CPU
    // core while the app is in the background.
    event_loop.set_control_flow(ControlFlow::Wait);
    if let Err(error) = event_loop.run_app(&mut app) {
        log::error!("event loop error: {error}");
    }
}

/// Desktop entry (development). Android uses `android_main` below.
pub fn run() {
    init_logging();
    match EventLoop::new() {
        Ok(event_loop) => run_with_event_loop(event_loop),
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
    match EventLoop::builder().with_android_app(app).build() {
        Ok(event_loop) => run_with_event_loop(event_loop),
        Err(error) => log::error!("event loop creation failed: {error}"),
    }
}
