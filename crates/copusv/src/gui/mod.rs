//! CoPuSV desktop chrome built with egui: menu bar, toolbar, side control
//! panel, status bar and progress/help overlays composited over the 3D view.

mod icons;
mod menus;
mod nav_cube;
mod overlays;
mod panels;

use std::sync::{Arc, Mutex};
use std::time::Duration;

use rc3d_editor::RenderFeaturePanelState;
use rc3d_editor::ui::theme::{apply_theme, chrome_panel_frame, UiTheme};
use rc3d_engine_api::Engine;

use crate::loader::LoadProgress;
use crate::viewer::ViewerState;

/// Translucent rounded card used by the floating toolbar and side panel so
/// the 3D viewport remains visible underneath the controls.
fn floating_translucent_frame(inner: egui::Margin) -> egui::Frame {
    egui::Frame::NONE
        .fill(egui::Color32::from_rgba_unmultiplied(20, 23, 28, 184))
        .inner_margin(inner)
        .stroke(egui::Stroke::new(
            1.0_f32,
            egui::Color32::from_rgba_unmultiplied(255, 255, 255, 38),
        ))
        .corner_radius(egui::CornerRadius::same(10))
        .shadow(egui::Shadow {
            offset: [0, 3],
            blur: 18,
            spread: 0,
            color: egui::Color32::from_black_alpha(96),
        })
}

/// Shared viewer state handles the egui chrome reads and mutates.
#[derive(Clone)]
pub(crate) struct GuiShared {
    pub panel: Arc<Mutex<RenderFeaturePanelState>>,
    pub viewer: Arc<Mutex<ViewerState>>,
    pub progress: Arc<Mutex<LoadProgress>>,
    pub file_label: Arc<Mutex<String>>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct GuiFlags {
    pub show_side_panel: bool,
    pub show_help: bool,
    pub exit_requested: bool,
}

impl Default for GuiFlags {
    fn default() -> Self {
        Self {
            show_side_panel: true,
            show_help: false,
            exit_requested: false,
        }
    }
}

pub(crate) struct CopusvGui {
    egui_ctx: egui::Context,
    winit_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
    screen_descriptor: egui_wgpu::ScreenDescriptor,
    pixels_per_point: f32,
    clipped_primitives: Vec<egui::ClippedPrimitive>,
    textures_to_free: Vec<egui::TextureId>,
    shared: GuiShared,
    visible: bool,
    flags: GuiFlags,
}

impl CopusvGui {
    pub(crate) fn new(
        window: &winit::window::Window,
        engine: &Engine,
        shared: GuiShared,
        visible: bool,
    ) -> Self {
        let egui_ctx = egui::Context::default();
        apply_theme(&egui_ctx, UiTheme::Dark, true);
        let max_texture_side = engine.wgpu_device().limits().max_texture_dimension_2d as usize;
        let winit_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            window,
            Some(window.scale_factor() as f32),
            window.theme(),
            Some(max_texture_side),
        );
        let format = engine.surface_format();
        let egui_renderer = egui_wgpu::Renderer::new(
            engine.wgpu_device(),
            format,
            egui_wgpu::RendererOptions {
                msaa_samples: 1,
                depth_stencil_format: None,
                dithering: false,
                predictable_texture_filtering: false,
            },
        );
        let size = window.inner_size();
        let screen_descriptor = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [size.width.max(1), size.height.max(1)],
            pixels_per_point: window.scale_factor() as f32,
        };
        if let Ok(mut viewer) = shared.viewer.lock() {
            viewer.pixels_per_point = window.scale_factor() as f32;
        }
        Self {
            egui_ctx,
            winit_state,
            egui_renderer,
            screen_descriptor,
            pixels_per_point: window.scale_factor() as f32,
            clipped_primitives: Vec::new(),
            textures_to_free: Vec::new(),
            shared,
            visible,
            flags: GuiFlags::default(),
        }
    }

    pub(crate) fn on_window_event(
        &mut self,
        window: &winit::window::Window,
        event: &winit::event::WindowEvent,
    ) -> bool {
        if !self.visible {
            return false;
        }
        self.winit_state.on_window_event(window, event).consumed
    }

    pub(crate) fn resize(&mut self, width: u32, height: u32, scale_factor: f32) {
        self.screen_descriptor.size_in_pixels = [width.max(1), height.max(1)];
        self.screen_descriptor.pixels_per_point = scale_factor;
        self.pixels_per_point = scale_factor;
    }

    pub(crate) fn take_exit_requested(&mut self) -> bool {
        std::mem::take(&mut self.flags.exit_requested)
    }

    /// Build the egui UI for this frame. Returns `true` when egui wants an
    /// immediate repaint (open menus, popups, settle frames).
    pub(crate) fn render(&mut self, window: &winit::window::Window, engine: &Engine) -> bool {
        if !self.visible {
            return false;
        }
        let raw_input = self.winit_state.take_egui_input(window);
        let shared = &self.shared;
        let flags = &mut self.flags;
        let mut full_output = self.egui_ctx.run_ui(raw_input, |ui| {
            let palette = UiTheme::Dark.palette();
            let bar_inner = egui::Margin::symmetric(8, 3);

            egui::Panel::top("copusv_menu")
                .show_separator_line(false)
                .frame(chrome_panel_frame(&palette, bar_inner))
                .show(ui, |ui| menus::menu_bar(ui, shared, flags));

            egui::Panel::bottom("copusv_status")
                .show_separator_line(false)
                .frame(chrome_panel_frame(&palette, bar_inner))
                .show(ui, |ui| {
                    let label = shared
                        .file_label
                        .lock()
                        .map(|l| l.clone())
                        .unwrap_or_default();
                    let viewer = shared.viewer.lock().expect("viewer state lock");
                    panels::status_bar(ui, &viewer, &label);
                });

            let workspace = ui.available_rect_before_wrap();
            let edge = 8.0_f32;
            let panel_w = 300.0_f32.min((workspace.width() * 0.45).max(220.0));
            let panel_open = shared
                .viewer
                .lock()
                .map(|v| v.panel_open)
                .unwrap_or(false);

            if flags.show_side_panel {
                let content = ui.ctx().content_rect();
                let below = (content.bottom() - workspace.bottom()).max(0.0);
                let offset = egui::vec2(
                    workspace.left() - content.left() + edge,
                    -(below + edge),
                );
                if panel_open {
                    let frame = floating_translucent_frame(egui::Margin::same(8));
                    let max_scroll_h = (workspace.height() * 0.62).clamp(120.0, 600.0);
                    egui::Area::new(egui::Id::new("copusv_side_area_open"))
                        .anchor(egui::Align2::LEFT_BOTTOM, offset)
                        .default_size(egui::vec2(panel_w, max_scroll_h + 48.0))
                        .order(egui::Order::Middle)
                        .show(ui.ctx(), |ui| {
                            frame.show(ui, |ui| {
                                ui.set_width(panel_w - 16.0);
                                panels::dock_header(ui, shared, true);
                                ui.add_space(4.0);
                                ui.separator();
                                egui::ScrollArea::vertical()
                                    .id_salt("copusv_side_scroll")
                                    .auto_shrink([false, false])
                                    .max_height(max_scroll_h)
                                    .show(ui, |ui| panels::side_panel(ui, shared));
                            });
                        });
                } else {
                    let frame = floating_translucent_frame(egui::Margin::symmetric(8, 4));
                    egui::Area::new(egui::Id::new("copusv_side_area_bar"))
                        .anchor(egui::Align2::LEFT_BOTTOM, offset)
                        .default_size(egui::vec2(panel_w, 32.0))
                        .order(egui::Order::Middle)
                        .show(ui.ctx(), |ui| {
                            frame.show(ui, |ui| {
                                ui.set_width(panel_w - 16.0);
                                panels::dock_header(ui, shared, false);
                            });
                        });
                }
            }

            let side_reserved = 0.0_f32;
            let toolbar_w = (workspace.width() - side_reserved - edge * 2.0).max(260.0);
            let toolbar_pos =
                egui::pos2(workspace.left() + edge, workspace.top() + edge);
            let toolbar_frame =
                floating_translucent_frame(egui::Margin::symmetric(8, 4));
            egui::Area::new(egui::Id::new("copusv_toolbar_area"))
                .fixed_pos(toolbar_pos)
                .order(egui::Order::Middle)
                .show(ui.ctx(), |ui| {
                    toolbar_frame.show(ui, |ui| {
                        ui.set_max_width(toolbar_w);
                        menus::toolbar(ui, shared);
                    });
                });

            nav_cube::interactive_area(ui.ctx(), shared, workspace, side_reserved, edge);
            overlays::draw(ui.ctx(), shared, flags);
        });

        let wants_immediate = full_output
            .viewport_output
            .values()
            .any(|v| v.repaint_delay == Duration::ZERO);
        self.winit_state
            .handle_platform_output(window, full_output.platform_output);

        let device = engine.wgpu_device();
        let queue = engine.wgpu_queue();
        for (id, image_deltas) in &full_output.textures_delta.set {
            for image_delta in image_deltas {
                self.egui_renderer
                    .update_texture(device, queue, *id, image_delta);
            }
        }
        self.textures_to_free
            .extend(full_output.textures_delta.free.iter().copied());
        full_output.textures_delta.clear();

        self.pixels_per_point = full_output.pixels_per_point;
        self.clipped_primitives = self
            .egui_ctx
            .tessellate(full_output.shapes, full_output.pixels_per_point);
        wants_immediate
    }

    pub(crate) fn paint(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
    ) {
        if !self.visible {
            return;
        }
        for id in self.textures_to_free.drain(..) {
            self.egui_renderer.free_texture(&id);
        }
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: self.screen_descriptor.size_in_pixels,
            pixels_per_point: self.pixels_per_point,
        };
        let user_cmd_bufs = self.egui_renderer.update_buffers(
            device,
            queue,
            encoder,
            &self.clipped_primitives,
            &screen,
        );
        if !user_cmd_bufs.is_empty() {
            queue.submit(user_cmd_bufs);
        }
        let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("copusv_egui_overlay"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        self.egui_renderer.render(
            &mut pass.forget_lifetime(),
            &self.clipped_primitives,
            &screen,
        );
    }
}
