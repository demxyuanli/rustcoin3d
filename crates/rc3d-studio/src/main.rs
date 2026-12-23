//! Product editor host: egui chrome + central 3D region.

mod app;
mod cad_matrix;
mod cases;
mod host;
mod host_cmds;
mod prefs;
mod present;
mod redraw;
mod scene;
mod ui_ctx;
mod win_shell;

use app::StudioApp;
use winit::event_loop::EventLoop;

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn,rc3d=info"))
        .init();

    let mut cad_matrix = false;
    let mut open_path: Option<std::path::PathBuf> = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--cad-matrix" => cad_matrix = true,
            "--open" => open_path = args.next().map(std::path::PathBuf::from),
            other if !other.starts_with("--") && open_path.is_none() => {
                open_path = Some(std::path::PathBuf::from(other));
            }
            _ => {}
        }
    }
    let event_loop = EventLoop::new().expect("event loop");
    event_loop.set_control_flow(winit::event_loop::ControlFlow::Wait);
    let mut app = StudioApp::new(scene::build_demo_scene(), cad_matrix, open_path);
    event_loop.run_app(&mut app).expect("run");
}
