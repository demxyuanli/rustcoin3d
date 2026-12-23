//! Host-owned mutable state shared by the event loop and frame presenter.

use rc3d_editor::{EditorInteractionState, EditorSession};
use rc3d_scene::SceneGraph;
use winit::dpi::PhysicalPosition;
use winit::window::CursorIcon;

use crate::cases::ActiveCase;

use crate::redraw::RedrawKind;

/// Mutable host state. Grouped so the frame presenter can take one `&mut`
/// bundle instead of a dozen loose parameters.
pub(crate) struct HostState {
    pub(crate) interaction: EditorInteractionState,
    pub(crate) session: EditorSession,
    /// Demo / restored scene held until the splash's `Ready` frame uploads it.
    pub(crate) pending_graph: Option<SceneGraph>,
    /// Model file passed on the command line (`--open`); imported into the
    /// pending scene on the first frame and framed by the camera.
    pub(crate) pending_import: Option<std::path::PathBuf>,
    pub(crate) cursor_pos: Option<PhysicalPosition<f64>>,
    pub(crate) recent: Vec<std::path::PathBuf>,
    pub(crate) last_autosave: std::time::Instant,
    pub(crate) last_prefs_save: std::time::Instant,
    pub(crate) pending_redraw: RedrawKind,
    pub(crate) scene_presented: bool,
    pub(crate) last_ui_pointer_redraw: std::time::Instant,
    pub(crate) active_case: Option<ActiveCase>,
    /// True while a dock resize handle is dragged (egui chrome reported it last frame).
    pub(crate) docks_resizing: bool,
    /// True while a viewport splitter is being dragged.
    pub(crate) viewport_split_resizing: bool,
    /// When the splash screen became visible (startup pacing).
    pub(crate) splash_start: std::time::Instant,
    /// Last cursor icon explicitly applied by the host (avoids a Win32
    /// `SetCursor` round-trip on every high-rate pointer move).
    pub(crate) last_cursor: Option<CursorIcon>,
}
