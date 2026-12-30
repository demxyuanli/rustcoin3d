//! Shared event-loop wrapper for all examples.
//!
//! Every example calls [`run_example`] with a title and a setup closure.
//! Window input goes through [`Engine::handle_window_event`] (`HandleEventAction`
//! + camera + click pick).

use rc3d_engine_api::{Engine, EventRouteOpts};
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::WindowAttributes;

struct ExampleApp<F> {
    title: String,
    setup: Option<F>,
    with_hooks: bool,
    tick: Option<Box<dyn FnMut(&mut Engine) -> bool>>,
    pending_screenshot: bool,
    engine: Option<Engine>,
    window: Option<winit::window::Window>,
}

impl<F: FnOnce(&mut Engine)> ExampleApp<F> {
    fn new(title: impl Into<String>, setup: F, with_hooks: bool) -> Self {
        Self {
            title: title.into(),
            setup: Some(setup),
            with_hooks,
            tick: None,
            pending_screenshot: false,
            engine: None,
            window: None,
        }
    }

    fn new_with_tick(
        title: impl Into<String>,
        setup: F,
        with_hooks: bool,
        tick: Box<dyn FnMut(&mut Engine) -> bool>,
    ) -> Self {
        Self {
            title: title.into(),
            setup: Some(setup),
            with_hooks,
            tick: Some(tick),
            pending_screenshot: false,
            engine: None,
            window: None,
        }
    }
}

impl<F: FnOnce(&mut Engine)> ApplicationHandler for ExampleApp<F> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }

        let window = event_loop
            .create_window(WindowAttributes::default().with_title(&self.title))
            .expect("failed to create window");
        let mut engine = Engine::new(&window);
        if let Some(setup) = self.setup.take() {
            setup(&mut engine);
        }
        if self.tick.is_some() {
            self.pending_screenshot = std::env::args().any(|a| a == "--screenshot");
        } else {
            maybe_screenshot(&mut engine, &self.title);
        }

        self.engine = Some(engine);
        self.window = Some(window);
        if let Some(window) = self.window.as_ref() {
            window.request_redraw();
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: winit::window::WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::RedrawRequested => {
                if let Some(engine) = self.engine.as_mut() {
                    let ready = match self.tick.as_mut() {
                        Some(tick) => tick(engine),
                        None => true,
                    };
                    if ready && self.pending_screenshot {
                        self.pending_screenshot = false;
                        maybe_screenshot(engine, &self.title);
                    } else {
                        engine.render();
                    }
                }
                if let Some(window) = self.window.as_ref() {
                    window.request_redraw();
                }
            }
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let Some(engine) = self.engine.as_mut() {
                    engine.resize(size.width, size.height);
                }
            }
            _ => {
                if let Some(engine) = self.engine.as_mut() {
                    let opts = EventRouteOpts {
                        pick_on_click: engine.on_pick.is_some()
                            || engine.on_pick_hit.is_some(),
                        pick_on_move: false,
                        ..EventRouteOpts::default()
                    };
                    let routed = engine.handle_window_event(&event, opts);
                    if routed.redraw {
                        if let Some(window) = self.window.as_ref() {
                            window.request_redraw();
                        }
                    }
                }
            }
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        let should_redraw = if self.with_hooks {
            self.engine
                .as_ref()
                .is_some_and(|engine| engine.continuous_redraw)
        } else {
            true
        };
        if should_redraw {
            if let Some(window) = self.window.as_ref() {
                window.request_redraw();
            }
        }
    }
}

/// Run a custom winit application (ApplicationHandler + run_app).
pub fn run_app<A: ApplicationHandler>(mut app: A) {
    let _ = env_logger::try_init();
    let event_loop = EventLoop::new().expect("failed to create event loop");
    event_loop.run_app(&mut app).expect("event loop failed");
}

/// Run a rustcoin3d example with a winit event loop.
pub fn run_example(title: &str, setup: impl FnOnce(&mut Engine)) {
    let _ = env_logger::try_init();
    let event_loop = EventLoop::new().expect("failed to create event loop");
    let mut app = ExampleApp::new(title, setup, false);
    event_loop.run_app(&mut app).expect("event loop failed");
}

/// Run a rustcoin3d example with overlay-hook / idle-redraw support.
pub fn run_example_with_hooks(title: &str, setup: impl FnOnce(&mut Engine)) {
    let _ = env_logger::try_init();
    let event_loop = EventLoop::new().expect("failed to create event loop");
    let mut app = ExampleApp::new(title, setup, true);
    event_loop.run_app(&mut app).expect("event loop failed");
}

/// Run an example with a per-frame update callback invoked before rendering.
///
/// The callback returns `true` once deferred setup work is complete. When
/// `--screenshot` is requested, the capture is deferred until that point.
pub fn run_example_with_hooks_and_tick(
    title: &str,
    setup: impl FnOnce(&mut Engine),
    tick: impl FnMut(&mut Engine) -> bool + 'static,
) {
    let _ = env_logger::try_init();
    let event_loop = EventLoop::new().expect("failed to create event loop");
    let mut app = ExampleApp::new_with_tick(title, setup, true, Box::new(tick));
    event_loop.run_app(&mut app).expect("event loop failed");
}

fn arg_value(flag: &str) -> Option<String> {
    let mut args = std::env::args();
    while let Some(a) = args.next() {
        if a == flag {
            return args.next();
        }
    }
    None
}

fn screenshot_default_path(title: &str) -> String {
    let slug: String = title
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    format!("target/{slug}.png")
}

/// `--screenshot` writes an offscreen PNG; `--screenshot-path` overrides the
/// file; `--screenshot-width`/`--screenshot-height` override the capture size
/// (default 800x600); `--screenshot-exit` quits after the write.
fn maybe_screenshot(engine: &mut Engine, title: &str) {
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
    let (w, h, pixels) =
        renderer.render_to_image(&dcs, &engine.world.graph, width, height);
    let path = arg_value("--screenshot-path").unwrap_or_else(|| screenshot_default_path(title));
    if let Err(err) = image::save_buffer(&path, &pixels, w, h, image::ExtendedColorType::Rgba8) {
        eprintln!("screenshot failed: {err}");
        return;
    }
    if std::env::var_os("RC3D_DC_DBG").is_some() {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        let mut content = std::collections::hash_map::DefaultHasher::new();
        let mut seen_v: std::collections::HashSet<usize> = std::collections::HashSet::new();
        let mut seen_e: std::collections::HashSet<usize> = std::collections::HashSet::new();
        for dc in &dcs {
            dc.base_color.x.to_bits().hash(&mut h);
            dc.base_color.y.to_bits().hash(&mut h);
            dc.base_color.z.to_bits().hash(&mut h);
            dc.opacity.to_bits().hash(&mut h);
            dc.metallic.to_bits().hash(&mut h);
            dc.roughness.to_bits().hash(&mut h);
            dc.index_first.hash(&mut h);
            dc.index_draw_count.hash(&mut h);
            dc.vertices.len().hash(&mut h);
            dc.indices.as_ref().map(|i| i.len()).hash(&mut h);
            dc.edge_positions.len().hash(&mut h);
            for f in dc.mvp.to_cols_array() {
                f.to_bits().hash(&mut h);
            }
            for f in dc.model_matrix.to_cols_array() {
                f.to_bits().hash(&mut h);
            }
            dc.camera_pos.x.to_bits().hash(&mut h);
            dc.camera_pos.y.to_bits().hash(&mut h);
            dc.camera_pos.z.to_bits().hash(&mut h);
            dc.display_mode.hash(&mut h);
            dc.fill_style.hash(&mut h);
            dc.edge_style.hash(&mut h);
            dc.diffuse_color.x.to_bits().hash(&mut h);
            dc.diffuse_color.y.to_bits().hash(&mut h);
            dc.diffuse_color.z.to_bits().hash(&mut h);
            dc.ambient_color.x.to_bits().hash(&mut h);
            dc.ambient_color.y.to_bits().hash(&mut h);
            dc.ambient_color.z.to_bits().hash(&mut h);
            dc.specular_color.x.to_bits().hash(&mut h);
            dc.specular_color.y.to_bits().hash(&mut h);
            dc.specular_color.z.to_bits().hash(&mut h);
            dc.shininess.to_bits().hash(&mut h);
            dc.double_sided.hash(&mut h);
            let vp = std::sync::Arc::as_ptr(&dc.vertices) as usize;
            if seen_v.insert(vp) {
                for v in dc.vertices.iter() {
                    for f in v.position {
                        f.to_bits().hash(&mut content);
                    }
                    for f in v.normal {
                        f.to_bits().hash(&mut content);
                    }
                }
            }
            let ep = std::sync::Arc::as_ptr(&dc.edge_positions) as usize;
            if seen_e.insert(ep) {
                for e in dc.edge_positions.iter() {
                    for f in *e {
                        f.to_bits().hash(&mut content);
                    }
                }
            }
        }
        let mut key_counts: std::collections::HashMap<u64, usize> =
            std::collections::HashMap::new();
        for dc in &dcs {
            let p = std::sync::Arc::as_ptr(&dc.vertices) as u64;
            let i = dc.indices.as_ref().map_or(0u64, |a| std::sync::Arc::as_ptr(a) as u64);
            *key_counts.entry(p ^ i).or_insert(0) += 1;
        }
        let mut dup_keys: Vec<(u64, usize)> =
            key_counts.iter().filter(|(_, &c)| c > 1).map(|(&k, &c)| (k, c)).collect();
        dup_keys.sort_unstable();
        eprintln!(
            "[DCDBG] count={} digest={:x} content={:x} uniq_v={} uniq_e={} uniq_keys={} dup_keys={:?}",
            dcs.len(),
            h.finish(),
            content.finish(),
            seen_v.len(),
            seen_e.len(),
            key_counts.len(),
            dup_keys
        );
    }
    let n_sel = dcs.iter().filter(|dc| dc.selected).count();
    let n_blend = dcs
        .iter()
        .filter(|dc| dc.alpha_mode == rc3d_scene::AlphaMode::Blend)
        .count();
    eprintln!("wrote {path}  selected={n_sel} blend={n_blend}");
    if std::env::args().any(|a| a == "--screenshot-exit") {
        std::process::exit(0);
    }
}
