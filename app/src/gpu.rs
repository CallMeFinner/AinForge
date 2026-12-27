//! GPU surface for the editor window.
//!
//! Owns the wgpu device, queue, and surface configuration. The
//! surface is dropped on Android suspend and recreated on resume,
//! because Android can take the window away at any time.
//!
//! Frame pacing: Mailbox present mode when the surface offers it,
//! Fifo otherwise. On the 90 Hz test phone Fifo quantizes frame
//! times to refresh multiples — a 12-16 ms frame presents every
//! other refresh, which is the ~45 FPS kaizen measured, never 60.
//! Mailbox presents the newest finished frame at each refresh, so
//! the frame rate actually displays at panel rate. It does not tear
//! (that is Immediate); its cost is rendering frames that may be
//! replaced before display, which the app's pacing caps (144 FPS cap
//! while active, 60 FPS idle) and
//! the reduced viewport resolution keep in check. Where Mailbox
//! is unavailable (some GLES drivers), Fifo is the honest
//! fallback and the quality tiers still cut frame time.
//!
//! Quality tiers render the 3D viewport into an offscreen target
//! at reduced resolution and blit it up into the viewport rect;
//! the egui shell always draws at native resolution on top. High
//! (scale 1.0) draws straight to the surface with no extra pass.

use std::sync::Arc;

use forge_core::ViewCamera;
use forge_render::{FrameScene, Renderer, CLEAR_COLOR, DEPTH_FORMAT};
use winit::window::Window;

use crate::quality::scaled_size;

/// Offscreen viewport target for quality scales below 1.0.
/// Recreated only when the scaled size changes.
struct ViewportTarget {
    view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    bind_group: wgpu::BindGroup,
    width: u32,
    height: u32,
}

pub struct Gpu {
    instance: wgpu::Instance,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    egui_renderer: egui_wgpu::Renderer,
    renderer: Renderer,
    depth_view: wgpu::TextureView,
    blit_pipeline: wgpu::RenderPipeline,
    blit_bind_layout: wgpu::BindGroupLayout,
    blit_sampler: wgpu::Sampler,
    viewport_target: Option<ViewportTarget>,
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
        // The default buffer limit is 256 MiB even on GPUs that
        // allow more; heavy imports need what the device offers.
        let mut required_limits = wgpu::Limits::default();
        required_limits.max_buffer_size = required_limits
            .max_buffer_size
            .max(adapter.limits().max_buffer_size);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits,
            ..Default::default()
        }))
        .ok()?;
        // wgpu's default handler panics, which aborts the app.
        // Log instead, so one rejected allocation is not fatal.
        device.on_uncaptured_error(Arc::new(|error| log::error!("GPU error: {error}")));
        device.set_device_lost_callback(|reason, message| {
            log::error!("GPU device lost ({reason:?}): {message}");
        });

        let size = window.inner_size();
        let mut config =
            surface.get_default_config(&adapter, size.width.max(1), size.height.max(1))?;
        // Mailbox if offered (see module docs): on a 90 Hz panel
        // Fifo quantizes a late frame to a later refresh.
        let present_modes = surface.get_capabilities(&adapter).present_modes;
        config.present_mode = if present_modes.contains(&wgpu::PresentMode::Mailbox) {
            wgpu::PresentMode::Mailbox
        } else {
            wgpu::PresentMode::Fifo
        };
        log::info!("Present mode: {:?}", config.present_mode);
        surface.configure(&device, &config);

        let renderer = Renderer::new(&device, &queue, config.format);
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

        let (blit_pipeline, blit_bind_layout, blit_sampler) = create_blit(&device, config.format);

        Some(Self {
            instance,
            surface,
            device,
            queue,
            config,
            egui_renderer,
            renderer,
            depth_view,
            blit_pipeline,
            blit_bind_layout,
            blit_sampler,
            viewport_target: None,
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
        // Scaled viewport size derives from the layout each frame;
        // dropping the target forces a correctly sized recreate.
        self.viewport_target = None;
    }

    /// Draws the viewport into `viewport_px` (x, y, w, h in physical
    /// pixels) at `render_scale` (1.0 = native, straight to the
    /// surface; below that, offscreen + upscale blit), egui over
    /// the whole surface at native resolution, then presents.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &mut self,
        window: &Arc<Window>,
        egui_ctx: &egui::Context,
        shapes: Vec<egui::epaint::ClippedShape>,
        mut textures: egui::TexturesDelta,
        pixels_per_point: f32,
        viewport_px: (f32, f32, f32, f32),
        render_scale: f32,
        camera: &ViewCamera,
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

        // 3D only inside the center rect: never under panels.
        let (vx, vy, vw, vh) = viewport_px;
        let (sw, sh) = (self.config.width as f32, self.config.height as f32);
        let vx = vx.clamp(0.0, (sw - 1.0).max(0.0));
        let vy = vy.clamp(0.0, (sh - 1.0).max(0.0));
        let vw = vw.clamp(1.0, (sw - vx).max(1.0));
        let vh = vh.clamp(1.0, (sh - vy).max(1.0));

        let scaled = render_scale < 0.999;
        if scaled {
            self.ensure_viewport_target(vw, vh, render_scale);
        } else {
            // High draws straight to the surface; free the
            // offscreen target instead of holding its memory.
            self.viewport_target = None;
        }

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

        // Shadow maps render into the same encoder before the
        // main pass; prepare also stages every uniform. Point
        // size uses the actual render height (scaled or native).
        let render_height = if scaled {
            self.viewport_target
                .as_ref()
                .map(|target| target.height as f32)
                .unwrap_or(vh)
        } else {
            vh
        };
        self.renderer.prepare(
            &self.queue,
            &mut encoder,
            camera,
            vw / vh,
            render_height,
            &scene,
        );

        if scaled {
            // Pass 1: 3D viewport into the offscreen target at
            // reduced resolution. Same format as the surface, so
            // the renderer's pipelines work unchanged.
            let target = self.viewport_target.as_ref().expect("ensured above");
            let (target_view, target_depth) = (target.view.clone(), target.depth_view.clone());
            let (tw, th) = (target.width as f32, target.height as f32);
            {
                let mut pass = encoder
                    .begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("ainforge viewport offscreen"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &target_view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(CLEAR_COLOR),
                                store: wgpu::StoreOp::Store,
                            },
                            depth_slice: None,
                        })],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &target_depth,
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
                pass.set_viewport(0.0, 0.0, tw, th, 0.0, 1.0);
                pass.set_scissor_rect(0, 0, target.width, target.height);
                self.renderer.draw(&mut pass, &scene);
            }
        }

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

            pass.set_viewport(vx, vy, vw, vh, 0.0, 1.0);
            pass.set_scissor_rect(vx as u32, vy as u32, vw as u32, vh as u32);
            if scaled {
                // Upscale the offscreen viewport into the rect.
                let bind_group = self
                    .viewport_target
                    .as_ref()
                    .expect("ensured above")
                    .bind_group
                    .clone();
                pass.set_pipeline(&self.blit_pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.draw(0..3, 0..1);
            } else {
                self.renderer.draw(&mut pass, &scene);
            }

            // egui over the full surface again, native resolution.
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

    /// Drain a node-graph compile problem for the status
    /// line (material drew flat instead).
    pub fn take_node_error(&mut self) -> Option<String> {
        self.renderer.take_node_error()
    }

    /// Offscreen render PNG (Render button). Blocks until the
    /// GPU readback finishes; the editor sets status around it.
    pub fn render_png(
        &mut self,
        camera: &ViewCamera,
        scene: &FrameScene,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, String> {
        self.renderer
            .render_png(&self.queue, camera, scene, width, height)
    }

    /// 512x512 thumbnail PNG for gallery publish (Phase 3B).
    pub fn render_thumbnail_png(
        &mut self,
        camera: &ViewCamera,
        scene: &FrameScene,
    ) -> Result<Vec<u8>, String> {
        self.renderer
            .render_thumbnail_png(&self.queue, camera, scene)
    }

    /// Creates or resizes the offscreen viewport target to the
    /// scaled viewport size. A no-op when the size already fits,
    /// so steady-state frames allocate nothing.
    fn ensure_viewport_target(&mut self, vw: f32, vh: f32, render_scale: f32) {
        let (width, height) = scaled_size(vw, vh, render_scale);
        if let Some(target) = &self.viewport_target {
            if target.width == width && target.height == height {
                return;
            }
        }
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ainforge viewport target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.config.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ainforge viewport blit bind group"),
            layout: &self.blit_bind_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.blit_sampler),
                },
            ],
        });
        self.viewport_target = Some(ViewportTarget {
            depth_view: create_depth_view(&self.device, width, height),
            view,
            bind_group,
            width,
            height,
        });
    }

    fn recreate_surface(&mut self, window: Arc<Window>) {
        if let Ok(surface) = self.instance.create_surface(window) {
            self.surface = surface;
            self.surface.configure(&self.device, &self.config);
        }
    }
}

/// Blit pipeline for the upscale pass. Depth state matches the
/// surface pass attachment (write off, always pass) so the blit
/// and egui share one pass instead of paying for two.
fn create_blit(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
) -> (wgpu::RenderPipeline, wgpu::BindGroupLayout, wgpu::Sampler) {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ainforge viewport blit shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("blit.wgsl").into()),
    });
    let bind_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("ainforge viewport blit layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    });
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("ainforge viewport blit sampler"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("ainforge viewport blit pipeline layout"),
        bind_group_layouts: &[Some(&bind_layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("ainforge viewport blit"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });
    (pipeline, bind_layout, sampler)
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
