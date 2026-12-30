//! Windows console visibility setup.
//!
//! CoPuSV is built as a GUI-subsystem executable so a plain double-click
//! launch does not spawn a console window. When launched from an existing
//! terminal it attaches to the parent console, and when launched with
//! command-line arguments without a parent console it allocates one so
//! stdout/stderr diagnostics remain visible.

#[cfg(windows)]
mod imp {
    use std::ffi::c_void;
    use std::ptr;

    type Handle = *mut c_void;

    const ATTACH_PARENT_PROCESS: u32 = 0xFFFF_FFFF;
    const STD_INPUT_HANDLE: u32 = (-10i32) as u32;
    const STD_OUTPUT_HANDLE: u32 = (-11i32) as u32;
    const STD_ERROR_HANDLE: u32 = (-12i32) as u32;
    const CP_UTF8: u32 = 65001;
    const GENERIC_READ: u32 = 0x8000_0000;
    const GENERIC_WRITE: u32 = 0x4000_0000;
    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const FILE_SHARE_WRITE: u32 = 0x0000_0002;
    const OPEN_EXISTING: u32 = 3;
    const INVALID_HANDLE_VALUE: Handle = -1isize as Handle;

    const CONOUT: [u16; 8] = [
        b'C' as u16,
        b'O' as u16,
        b'N' as u16,
        b'O' as u16,
        b'U' as u16,
        b'T' as u16,
        b'$' as u16,
        0,
    ];
    const CONIN: [u16; 7] = [
        b'C' as u16,
        b'O' as u16,
        b'N' as u16,
        b'I' as u16,
        b'N' as u16,
        b'$' as u16,
        0,
    ];

    #[link(name = "kernel32")]
    extern "system" {
        fn AttachConsole(process_id: u32) -> i32;
        fn AllocConsole() -> i32;
        fn GetStdHandle(std_handle: u32) -> Handle;
        fn SetStdHandle(std_handle: u32, handle: Handle) -> i32;
        fn CreateFileW(
            file_name: *const u16,
            desired_access: u32,
            share_mode: u32,
            security_attributes: *mut c_void,
            creation_disposition: u32,
            flags_and_attributes: u32,
            template_file: Handle,
        ) -> Handle;
        fn SetConsoleOutputCP(code_page: u32) -> i32;
        fn SetConsoleCP(code_page: u32) -> i32;
    }

    fn valid(handle: Handle) -> bool {
        !handle.is_null() && handle != INVALID_HANDLE_VALUE
    }

    fn open_device(name: &[u16]) -> Handle {
        unsafe {
            CreateFileW(
                name.as_ptr(),
                GENERIC_READ | GENERIC_WRITE,
                FILE_SHARE_READ | FILE_SHARE_WRITE,
                ptr::null_mut(),
                OPEN_EXISTING,
                0,
                ptr::null_mut(),
            )
        }
    }

    fn bind_streams() {
        unsafe {
            if !valid(GetStdHandle(STD_INPUT_HANDLE)) {
                let handle = open_device(&CONIN);
                if valid(handle) {
                    SetStdHandle(STD_INPUT_HANDLE, handle);
                }
            }
            if !valid(GetStdHandle(STD_OUTPUT_HANDLE)) {
                let handle = open_device(&CONOUT);
                if valid(handle) {
                    SetStdHandle(STD_OUTPUT_HANDLE, handle);
                }
            }
            if !valid(GetStdHandle(STD_ERROR_HANDLE)) {
                let handle = open_device(&CONOUT);
                if valid(handle) {
                    SetStdHandle(STD_ERROR_HANDLE, handle);
                }
            }
            SetConsoleOutputCP(CP_UTF8);
            SetConsoleCP(CP_UTF8);
        }
    }

    pub(super) fn setup(args_present: bool) {
        unsafe {
            let attached = AttachConsole(ATTACH_PARENT_PROCESS) != 0;
            if !attached && !args_present {
                return;
            }
            if !attached && AllocConsole() == 0 {
                return;
            }
        }
        bind_streams();
    }
}

#[cfg(windows)]
pub(crate) fn setup(args_present: bool) {
    imp::setup(args_present);
}

#[cfg(not(windows))]
pub(crate) fn setup(_args_present: bool) {}
