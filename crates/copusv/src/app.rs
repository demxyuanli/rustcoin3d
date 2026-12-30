//! CoPuSV desktop application shell.
//!
//! Wraps the winit event loop with desktop-tool behavior: egui menu bar /
//! toolbar / control panel compositing, drag-and-drop model opening, Ctrl+O
//! file dialog, F11 fullscreen toggle, window title updates and offscreen
//! `--screenshot` capture.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use rc3d_engine_api::{Engine, EventRouteOpts};
use winit::application::ApplicationHandler;
use winit::event::{ElementState, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Fullscreen, WindowId};

use crate::gui::{CopusvGui, GuiShared};
use crate::viewer::{StatusMsg, ViewerState};

pub(crate) struct AppShared {
    pub pending_open: Arc<Mutex<Option<PathBuf>>>,
    pub window_title: Arc<Mutex<String>>,
    pub viewer_state: Arc<Mutex<ViewerState>>,
    pub gui: GuiShared,
}

struct CopusvApp<F> {
    title: String,
    setup: Option<F>,
    tick: Box<dyn FnMut(&mut Engine) -> bool>,
    engine: Option<Engine>,
    gui: Option<CopusvGui>,
    window: Option<winit::window::Window>,
    pending_screenshot: bool,
    ctrl_pressed: bool,
    fullscreen: bool,
    applied_title: String,
    shared: AppShared,
}

impl<F: FnOnce(&mut Engine)> ApplicationHandler for CopusvApp<F> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let window = event_loop
            .create_window(
                winit::window::WindowAttributes::default()
                    .with_title(&self.title)
                    .with_inner_size(winit::dpi::LogicalSize::new(1280.0, 820.0))
                    .with_min_inner_size(winit::dpi::LogicalSize::new(880.0, 560.0)),
            )
            .expect("failed to create window");
        let mut engine = Engine::new(&window);
        if let Some(setup) = self.setup.take() {
            setup(&mut engine);
        }
        let gui_visible = !std::env::args().any(|a| a == "--no-panel");
        let gui = CopusvGui::new(&window, &engine, self.shared.gui.clone(), gui_visible);
        self.pending_screenshot = std::env::args().any(|a| a == "--screenshot");
        self.applied_title = self.title.clone();
        self.engine = Some(engine);
        self.gui = Some(gui);
        self.window = Some(window);
        if let Some(window) = self.window.as_ref() {
            window.request_redraw();
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        if let WindowEvent::ModifiersChanged(mods) = &event {
            self.ctrl_pressed = mods.state().control_key();
        }
        if let WindowEvent::KeyboardInput {
            event: key_event, ..
        } = &event
        {
            if key_event.state == ElementState::Pressed {
                let key = key_event.physical_key;
                if self.ctrl_pressed && key == PhysicalKey::Code(KeyCode::KeyO) {
                    let loc = self
                        .shared
                        .viewer_state
                        .lock()
                        .map(|v| v.locale)
                        .unwrap_or_default();
                    if let Some(path) = pick_model_file_dialog(loc) {
                        self.handle_dropped_file(path);
                    }
                    if let Some(window) = self.window.as_ref() {
                        window.request_redraw();
                    }
                    return;
                }
                if key == PhysicalKey::Code(KeyCode::F11) {
                    self.toggle_fullscreen();
                    return;
                }
            }
        }

        let egui_consumed = match (self.gui.as_mut(), self.window.as_ref()) {
            (Some(gui), Some(window)) => gui.on_window_event(window, &event),
            _ => false,
        };
        let keep_forwarding = self.engine.as_ref().is_some_and(|engine| {
            engine.controller.left_orbit_held
                || engine.controller.middle_orbit_held
                || engine.controller.panning
        });
        // Keyboard accelerators stay active after clicking egui widgets, so
        // only egui-owned pointer events are withheld from the engine.
        let is_keyboard = matches!(
            event,
            WindowEvent::KeyboardInput { .. } | WindowEvent::Ime(_)
        );
        let ui_owned = egui_consumed && !keep_forwarding && !is_keyboard;

        match event {
            WindowEvent::RedrawRequested => {
                let mut exit_requested = false;
                if let Some(engine) = self.engine.as_mut() {
                    let ready = (self.tick)(engine);
                    if ready && self.pending_screenshot {
                        self.pending_screenshot = false;
                        maybe_screenshot(engine);
                    } else if let (Some(gui), Some(window)) =
                        (self.gui.as_mut(), self.window.as_ref())
                    {
                        let device = engine.wgpu_device().clone();
                        let queue = engine.wgpu_queue().clone();
                        let _wants_repaint = gui.render(window, engine);
                        engine.render_with_overlay(Some(&mut |enc, view| {
                            gui.paint(&device, &queue, enc, view);
                        }));
                        exit_requested = gui.take_exit_requested();
                    } else {
                        engine.render();
                    }
                }
                if exit_requested {
                    event_loop.exit();
                    return;
                }
                self.sync_window_title();
                if let Some(window) = self.window.as_ref() {
                    window.request_redraw();
                }
            }
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let Some(engine) = self.engine.as_mut() {
                    engine.resize(size.width, size.height);
                }
                if let (Some(gui), Some(window)) = (self.gui.as_mut(), self.window.as_ref()) {
                    let scale = window.scale_factor() as f32;
                    gui.resize(size.width, size.height, scale);
                }
            }
            WindowEvent::ScaleFactorChanged { .. } => {
                if let Some(window) = self.window.as_ref() {
                    let size = window.inner_size();
                    if let Some(engine) = self.engine.as_mut() {
                        engine.resize(size.width, size.height);
                    }
                    if let Some(gui) = self.gui.as_mut() {
                        gui.resize(size.width, size.height, window.scale_factor() as f32);
                    }
                }
            }
            WindowEvent::DroppedFile(path) => {
                self.handle_dropped_file(path);
                if let Some(window) = self.window.as_ref() {
                    window.request_redraw();
                }
            }
            WindowEvent::HoveredFile(path) => {
                let name = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("model")
                    .to_string();
                if let Ok(mut state) = self.shared.viewer_state.lock() {
                    state.status = StatusMsg::DropOpen(name);
                }
                if let Some(window) = self.window.as_ref() {
                    window.request_redraw();
                }
            }
            WindowEvent::HoveredFileCancelled => {
                if let Ok(mut state) = self.shared.viewer_state.lock() {
                    if matches!(state.status, StatusMsg::DropOpen(_)) {
                        state.status = StatusMsg::DropCancelled;
                    }
                }
                if let Some(window) = self.window.as_ref() {
                    window.request_redraw();
                }
            }
            _ => {
                if !ui_owned {
                    self.forward_event(&event);
                }
                if egui_consumed {
                    if let Some(window) = self.window.as_ref() {
                        window.request_redraw();
                    }
                }
            }
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        let should_redraw = self
            .engine
            .as_ref()
            .is_some_and(|engine| engine.continuous_redraw);
        if should_redraw {
            if let Some(window) = self.window.as_ref() {
                window.request_redraw();
            }
        }
    }
}

impl<F: FnOnce(&mut Engine)> CopusvApp<F> {
    fn forward_event(&mut self, event: &WindowEvent) {
        if let Some(engine) = self.engine.as_mut() {
            let opts = EventRouteOpts {
                pick_on_click: engine.on_pick.is_some() || engine.on_pick_hit.is_some(),
                pick_on_move: false,
                ..EventRouteOpts::default()
            };
            let routed = engine.handle_window_event(event, opts);
            if routed.redraw {
                if let Some(window) = self.window.as_ref() {
                    window.request_redraw();
                }
            }
        }
    }

    fn handle_dropped_file(&mut self, path: PathBuf) {
        if let Ok(mut slot) = self.shared.pending_open.lock() {
            *slot = Some(path);
        }
    }

    fn toggle_fullscreen(&mut self) {
        self.fullscreen = !self.fullscreen;
        if let Some(window) = self.window.as_ref() {
            if self.fullscreen {
                window.set_fullscreen(Some(Fullscreen::Borderless(None)));
            } else {
                window.set_fullscreen(None);
            }
        }
    }

    fn sync_window_title(&mut self) {
        let title = self
            .shared
            .window_title
            .lock()
            .map(|t| t.clone())
            .unwrap_or_else(|_| self.title.clone());
        if title != self.applied_title {
            if let Some(window) = self.window.as_ref() {
                window.set_title(&title);
            }
            self.applied_title = title;
        }
    }
}

pub(crate) fn pick_model_file_dialog(loc: crate::i18n::Locale) -> Option<PathBuf> {
    use crate::i18n::t;
    rfd::FileDialog::new()
        .set_title(t(loc, "dialog.open_title"))
        .add_filter(
            t(loc, "dialog.filter_models"),
            &["stl", "obj", "gltf", "glb", "fbx", "step", "stp"],
        )
        .add_filter("STEP", &["step", "stp"])
        .add_filter("STL", &["stl"])
        .add_filter("OBJ", &["obj"])
        .add_filter("glTF", &["gltf", "glb"])
        .add_filter("FBX", &["fbx"])
        .add_filter(t(loc, "dialog.filter_all"), &["*"])
        .pick_file()
}

pub(crate) fn run_copusv_app(
    title: &str,
    setup: impl FnOnce(&mut Engine),
    tick: impl FnMut(&mut Engine) -> bool + 'static,
    shared: AppShared,
) {
    let _ = env_logger::try_init();
    let event_loop = EventLoop::new().expect("failed to create event loop");
    let mut app = CopusvApp {
        title: title.to_string(),
        setup: Some(setup),
        tick: Box::new(tick),
        engine: None,
        gui: None,
        window: None,
        pending_screenshot: false,
        ctrl_pressed: false,
        fullscreen: false,
        applied_title: title.to_string(),
        shared,
    };
    event_loop.run_app(&mut app).expect("event loop failed");
}

fn arg_value(flag: &str) -> Option<String> {
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        if a == flag {
            return args.next();
        }
        if let Some(rest) = a.strip_prefix(flag).and_then(|r| r.strip_prefix('=')) {
            if !rest.is_empty() {
                return Some(rest.to_string());
            }
        }
    }
    None
}

fn maybe_screenshot(engine: &mut Engine) {
    if !std::env::args().any(|a| a == "--screenshot") {
        return;
    }
    engine.render();
    let dcs = engine.world.cached_draw_calls.clone();
    let Some(renderer) = engine.renderer.as_mut() else {
        return;
    };
    let width = arg_value("--screenshot-width")
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(800)
        .max(1);
    let height = arg_value("--screenshot-height")
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(600)
        .max(1);
    let (w, h, pixels) = renderer.render_to_image(&dcs, &engine.world.graph, width, height);
    let path = arg_value("--screenshot-path").unwrap_or_else(|| "target/copusv.png".to_string());
    if let Err(err) = image::save_buffer(&path, &pixels, w, h, image::ExtendedColorType::Rgba8) {
        eprintln!("screenshot failed: {err}");
        return;
    }
    eprintln!("wrote {path}");
    if std::env::args().any(|a| a == "--screenshot-exit") {
        std::process::exit(0);
    }
}
