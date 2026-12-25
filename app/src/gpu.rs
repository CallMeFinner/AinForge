//! GPU surface for the editor window.
//!
//! Owns the wgpu device, queue, and surface configuration. The
//! surface is dropped on Android suspend and recreated on resume,
//! because Android can take the window away at any time.

use std::sync::Arc;

use forge_core::OrbitCamera;
use forge_render::{FrameScene, Renderer, CLEAR_COLOR, DEPTH_FORMAT};
use winit::window::Window;

pub struct Gpu {
    instance: wgpu::Instance,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    egui_renderer: egui_wgpu::Renderer,
    renderer: Renderer,
    depth_view: wgpu::TextureView,
}

impl Gpu {
    pub fn new(window: Arc<Window>) -> Option<Self> {
        // Vulkan and GLES both enabled; wgpu picks the healthy one.
        // Adreno drivers vary, so the fallback matters.
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = wgpu::Backends::VULKAN | wgpu::Backends::GL;
        let instance = wgpu::Instance::new(descriptor);
        let surface = instance.create_surface(window.clone()).ok()?;
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .ok()?;
        let info = adapter.get_info();
        log::info!("GPU: {} ({:?})", info.name, info.backend);
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()?;

        let size = window.inner_size();
        let mut config =
            surface.get_default_config(&adapter, size.width.max(1), size.height.max(1))?;
        // Fifo is vsync: FPS follows the display refresh (90 Hz on
        // the test phone), never capped below it.
        config.present_mode = wgpu::PresentMode::Fifo;
        surface.configure(&device, &config);

        let renderer = Renderer::new(&device, config.format);
        let depth_view = create_depth_view(&device, config.width, config.height);
        // The frame pass carries a depth attachment, so egui's
        // pipeline must declare the same depth format or wgpu
        // rejects the draw.
        let egui_renderer = egui_wgpu::Renderer::new(
            &device,
            config.format,
            egui_wgpu::RendererOptions {
                depth_stencil_format: Some(DEPTH_FORMAT),
                ..Default::default()
            },
        );

        Some(Self {
            instance,
            surface,
            device,
            queue,
            config,
            egui_renderer,
            renderer,
            depth_view,
        })
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
        self.depth_view = create_depth_view(&self.device, width, height);
    }

    /// Draws the viewport into `viewport_px` (x, y, w, h in physical
    /// pixels), egui over the whole surface, then presents.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &mut self,
        window: &Arc<Window>,
        egui_ctx: &egui::Context,
        shapes: Vec<egui::epaint::ClippedShape>,
        mut textures: egui::TexturesDelta,
        pixels_per_point: f32,
        viewport_px: (f32, f32, f32, f32),
        camera: &OrbitCamera,
        scene: FrameScene,
    ) {
        let size = window.inner_size();
        if size.width > 0
            && size.height > 0
            && (size.width != self.config.width || size.height != self.config.height)
        {
            self.resize(size.width, size.height);
        }
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame)
            | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
            wgpu::CurrentSurfaceTexture::Outdated => {
                self.resize(size.width, size.height);
                return;
            }
            wgpu::CurrentSurfaceTexture::Lost => {
                self.recreate_surface(window.clone());
                return;
            }
            // Timeout, occluded, or validation: skip this frame.
            _ => return,
        };

        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let paint_jobs = egui_ctx.tessellate(shapes, pixels_per_point);
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.config.width, self.config.height],
            pixels_per_point,
        };
        for (id, deltas) in &textures.set {
            for delta in deltas {
                self.egui_renderer
                    .update_texture(&self.device, &self.queue, *id, delta);
            }
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ainforge frame"),
            });
        let user_buffers = self.egui_renderer.update_buffers(
            &self.device,
            &self.queue,
            &mut encoder,
            &paint_jobs,
            &screen,
        );
        {
            let mut pass = encoder
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("ainforge viewport + ui"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(CLEAR_COLOR),
                            store: wgpu::StoreOp::Store,
                        },
                        depth_slice: None,
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.depth_view,
                        // Depth is not read after the pass; discard
                        // lets tile-based phone GPUs skip writing it
                        // back to memory.
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Discard,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                })
                .forget_lifetime();

            // 3D only inside the center rect: never under panels.
            let (vx, vy, vw, vh) = viewport_px;
            let (sw, sh) = (self.config.width as f32, self.config.height as f32);
            let vx = vx.clamp(0.0, (sw - 1.0).max(0.0));
            let vy = vy.clamp(0.0, (sh - 1.0).max(0.0));
            let vw = vw.clamp(1.0, (sw - vx).max(1.0));
            let vh = vh.clamp(1.0, (sh - vy).max(1.0));
            pass.set_viewport(vx, vy, vw, vh, 0.0, 1.0);
            pass.set_scissor_rect(vx as u32, vy as u32, vw as u32, vh as u32);
            self.renderer
                .draw(&self.queue, &mut pass, camera, vw / vh, &scene);

            // egui over the full surface again.
            pass.set_viewport(0.0, 0.0, sw, sh, 0.0, 1.0);
            pass.set_scissor_rect(0, 0, self.config.width, self.config.height);
            self.egui_renderer.render(&mut pass, &paint_jobs, &screen);
        }
        self.queue.submit(
            user_buffers
                .into_iter()
                .chain(std::iter::once(encoder.finish())),
        );
        self.queue.present(frame);

        for id in &textures.free {
            self.egui_renderer.free_texture(id);
        }
        // Debug builds of egui panic on a delta dropped uncleared.
        textures.clear();
    }

    fn recreate_surface(&mut self, window: Arc<Window>) {
        if let Ok(surface) = self.instance.create_surface(window) {
            self.surface = surface;
            self.surface.configure(&self.device, &self.config);
        }
    }
}

fn create_depth_view(device: &wgpu::Device, width: u32, height: u32) -> wgpu::TextureView {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("ainforge depth"),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    texture.create_view(&wgpu::TextureViewDescriptor::default())
}
