//! Raw bindings to the CUDA driver API and NVRTC, loaded at runtime with
//! `dlopen` — and the **only** module in Ferron that contains `unsafe`.
//!
//! Everything exported from here is a safe function. The invariants that
//! make that sound are local to this file:
//!
//! * Function pointers are resolved by exact symbol name and transmuted to
//!   the C signatures documented in `cuda.h` / `nvrtc.h`.
//! * Host pointers passed to the driver always come from Rust slices whose
//!   lengths bound the byte counts given to the driver.
//! * Kernel launches go through [`Api::launch`], which checks the argument
//!   list against the kernel's declared signature before handing the driver
//!   pointers to argument storage that outlives the call.
//!
//! Device pointers are opaque `u64`s. A wrong device pointer can at worst
//! fault on the GPU, which the driver reports as an error; it cannot touch
//! host memory.

use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::sync::OnceLock;

use crate::CudaError;

type CuResult = c_int;
type RawHandle = *mut c_void;
pub(crate) type CuDevice = c_int;
/// An address in GPU memory.
pub(crate) type DevicePtr = u64;

/// `CU_DEVICE_ATTRIBUTE_*` values used by Ferron.
pub(crate) mod attribute {
    pub const MULTIPROCESSOR_COUNT: i32 = 16;
    pub const COMPUTE_CAPABILITY_MAJOR: i32 = 75;
    pub const COMPUTE_CAPABILITY_MINOR: i32 = 76;
}

// ---------------------------------------------------------------------------
// Dynamic loading
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
mod dl {
    use std::ffi::{c_char, c_int, c_void};

    pub const RTLD_NOW: c_int = 2;

    unsafe extern "C" {
        pub fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        pub fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
}

/// A loaded shared library. Never unloaded: the driver must outlive every
/// handle created from it, and libraries are loaded once per process.
struct Library(*mut c_void);

impl Library {
    #[cfg(target_os = "linux")]
    fn open(candidates: &[String]) -> Result<Library, CudaError> {
        for name in candidates {
            let Ok(c) = CString::new(name.as_str()) else {
                continue;
            };
            // SAFETY: `c` is a valid NUL-terminated string.
            let handle = unsafe { dl::dlopen(c.as_ptr(), dl::RTLD_NOW) };
            if !handle.is_null() {
                return Ok(Library(handle));
            }
        }
        Err(CudaError::Unavailable(format!(
            "could not load any of {candidates:?}"
        )))
    }

    #[cfg(not(target_os = "linux"))]
    fn open(_candidates: &[String]) -> Result<Library, CudaError> {
        Err(CudaError::Unavailable(
            "ferron-cuda currently supports Linux only".into(),
        ))
    }

    #[cfg(target_os = "linux")]
    fn symbol(&self, name: &str) -> Result<*mut c_void, CudaError> {
        let c = CString::new(name).expect("symbol names contain no NUL");
        // SAFETY: the handle came from a successful dlopen; `c` is valid.
        let p = unsafe { dl::dlsym(self.0, c.as_ptr()) };
        if p.is_null() {
            Err(CudaError::Unavailable(format!("symbol {name} not found")))
        } else {
            Ok(p)
        }
    }

    #[cfg(not(target_os = "linux"))]
    fn symbol(&self, name: &str) -> Result<*mut c_void, CudaError> {
        Err(CudaError::Unavailable(format!("symbol {name} not found")))
    }
}

/// Declares a table of C function pointers and a loader that resolves each
/// by symbol name.
macro_rules! function_table {
    ($table:ident { $( $field:ident = $sym:literal : fn($($arg:ty),*) -> $ret:ty; )* }) => {
        struct $table {
            $( $field: unsafe extern "C" fn($($arg),*) -> $ret, )*
        }

        impl $table {
            fn load(lib: &Library) -> Result<Self, CudaError> {
                Ok(Self {
                    $( $field: {
                        let p = lib.symbol($sym)?;
                        // SAFETY: `p` is the address of `$sym`, whose C
                        // prototype is the signature declared here.
                        unsafe {
                            std::mem::transmute::<*mut c_void, unsafe extern "C" fn($($arg),*) -> $ret>(p)
                        }
                    }, )*
                })
            }
        }
    };
}

function_table!(Driver {
    init = "cuInit": fn(c_uint) -> CuResult;
    driver_get_version = "cuDriverGetVersion": fn(*mut c_int) -> CuResult;
    get_error_string = "cuGetErrorString": fn(CuResult, *mut *const c_char) -> CuResult;
    device_get_count = "cuDeviceGetCount": fn(*mut c_int) -> CuResult;
    device_get = "cuDeviceGet": fn(*mut CuDevice, c_int) -> CuResult;
    device_get_name = "cuDeviceGetName": fn(*mut c_char, c_int, CuDevice) -> CuResult;
    device_total_mem = "cuDeviceTotalMem_v2": fn(*mut usize, CuDevice) -> CuResult;
    device_get_attribute = "cuDeviceGetAttribute": fn(*mut c_int, c_int, CuDevice) -> CuResult;
    primary_ctx_retain = "cuDevicePrimaryCtxRetain": fn(*mut RawHandle, CuDevice) -> CuResult;
    primary_ctx_release = "cuDevicePrimaryCtxRelease_v2": fn(CuDevice) -> CuResult;
    primary_ctx_set_flags = "cuDevicePrimaryCtxSetFlags_v2": fn(CuDevice, c_uint) -> CuResult;
    ctx_set_current = "cuCtxSetCurrent": fn(RawHandle) -> CuResult;
    ctx_synchronize = "cuCtxSynchronize": fn() -> CuResult;
    mem_alloc = "cuMemAlloc_v2": fn(*mut DevicePtr, usize) -> CuResult;
    mem_free = "cuMemFree_v2": fn(DevicePtr) -> CuResult;
    memcpy_htod = "cuMemcpyHtoD_v2": fn(DevicePtr, *const c_void, usize) -> CuResult;
    memcpy_dtoh = "cuMemcpyDtoH_v2": fn(*mut c_void, DevicePtr, usize) -> CuResult;
    memcpy_dtod = "cuMemcpyDtoD_v2": fn(DevicePtr, DevicePtr, usize) -> CuResult;
    memset_d32 = "cuMemsetD32_v2": fn(DevicePtr, c_uint, usize) -> CuResult;
    module_load_data = "cuModuleLoadData": fn(*mut RawHandle, *const c_void) -> CuResult;
    module_get_function = "cuModuleGetFunction": fn(*mut RawHandle, RawHandle, *const c_char) -> CuResult;
    module_unload = "cuModuleUnload": fn(RawHandle) -> CuResult;
    launch_kernel = "cuLaunchKernel": fn(
        RawHandle, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint,
        RawHandle, *mut *mut c_void, *mut *mut c_void
    ) -> CuResult;
});

function_table!(Nvrtc {
    version = "nvrtcVersion": fn(*mut c_int, *mut c_int) -> c_int;
    create_program = "nvrtcCreateProgram": fn(
        *mut RawHandle, *const c_char, *const c_char, c_int,
        *const *const c_char, *const *const c_char
    ) -> c_int;
    compile_program = "nvrtcCompileProgram": fn(RawHandle, c_int, *const *const c_char) -> c_int;
    get_program_log_size = "nvrtcGetProgramLogSize": fn(RawHandle, *mut usize) -> c_int;
    get_program_log = "nvrtcGetProgramLog": fn(RawHandle, *mut c_char) -> c_int;
    get_ptx_size = "nvrtcGetPTXSize": fn(RawHandle, *mut usize) -> c_int;
    get_ptx = "nvrtcGetPTX": fn(RawHandle, *mut c_char) -> c_int;
    get_cubin_size = "nvrtcGetCUBINSize": fn(RawHandle, *mut usize) -> c_int;
    get_cubin = "nvrtcGetCUBIN": fn(RawHandle, *mut c_char) -> c_int;
    destroy_program = "nvrtcDestroyProgram": fn(*mut RawHandle) -> c_int;
    get_error_string = "nvrtcGetErrorString": fn(c_int) -> *const c_char;
});

// ---------------------------------------------------------------------------
// Opaque handles
// ---------------------------------------------------------------------------

/// A CUDA context.
pub(crate) struct Context(RawHandle);
/// A loaded code module.
pub(crate) struct Module(RawHandle);
/// A kernel entry point inside a [`Module`].
#[derive(Clone, Copy)]
pub(crate) struct Function(RawHandle);

// SAFETY: CUDA driver handles may be used from any thread; the driver
// API is thread-safe and Ferron makes the context current on the calling
// thread before every call that needs it.
unsafe impl Send for Context {}
unsafe impl Sync for Context {}
unsafe impl Send for Module {}
unsafe impl Sync for Module {}
unsafe impl Send for Function {}
unsafe impl Sync for Function {}

/// The type of one kernel parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ArgKind {
    Ptr,
    I32,
    F32,
}

/// One kernel argument value.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Arg {
    Ptr(DevicePtr),
    I32(i32),
    F32(f32),
}

impl Arg {
    fn kind(&self) -> ArgKind {
        match self {
            Arg::Ptr(_) => ArgKind::Ptr,
            Arg::I32(_) => ArgKind::I32,
            Arg::F32(_) => ArgKind::F32,
        }
    }
}

/// What NVRTC should produce.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CodeKind {
    /// Machine code for one GPU architecture.
    Cubin,
    /// Portable PTX assembly, JIT-compiled by the driver.
    Ptx,
}

/// Compiled device code (PTX or cubin), ready for [`Api::load_module`].
pub(crate) struct Image {
    bytes: Vec<u8>,
}

// ---------------------------------------------------------------------------
// Safe API
// ---------------------------------------------------------------------------

/// The loaded driver and compiler.
pub(crate) struct Api {
    cu: Driver,
    rtc: Nvrtc,
    _libs: (Library, Library),
}

// SAFETY: the tables hold plain function pointers into libraries that stay
// loaded for the life of the process; the raw library handles are only read.
unsafe impl Send for Api {}
unsafe impl Sync for Api {}

fn library_candidates() -> (Vec<String>, Vec<String>) {
    let driver = vec!["libcuda.so.1".into(), "libcuda.so".into()];
    let mut nvrtc = Vec::new();
    for var in ["CUDA_PATH", "CUDA_HOME"] {
        if let Ok(root) = std::env::var(var) {
            nvrtc.push(format!("{root}/lib64/libnvrtc.so"));
        }
    }
    nvrtc.extend(
        [
            "libnvrtc.so",
            "libnvrtc.so.13",
            "libnvrtc.so.12",
            "/opt/cuda/lib64/libnvrtc.so",
            "/usr/local/cuda/lib64/libnvrtc.so",
        ]
        .map(String::from),
    );
    (driver, nvrtc)
}

/// Loads (once per process) and returns the CUDA API.
pub(crate) fn api() -> Result<&'static Api, CudaError> {
    static API: OnceLock<Result<Api, CudaError>> = OnceLock::new();
    API.get_or_init(|| {
        let (driver_names, nvrtc_names) = library_candidates();
        let driver_lib = Library::open(&driver_names)?;
        let nvrtc_lib = Library::open(&nvrtc_names)?;
        let api = Api {
            cu: Driver::load(&driver_lib)?,
            rtc: Nvrtc::load(&nvrtc_lib)?,
            _libs: (driver_lib, nvrtc_lib),
        };
        // SAFETY: cuInit has no pointer arguments.
        api.check("cuInit", unsafe { (api.cu.init)(0) })?;
        Ok(api)
    })
    .as_ref()
    .map_err(Clone::clone)
}

impl Api {
    fn check(&self, call: &'static str, code: CuResult) -> Result<(), CudaError> {
        if code == 0 {
            return Ok(());
        }
        let mut msg: *const c_char = std::ptr::null();
        // SAFETY: `msg` is a valid out-pointer; on success the driver
        // stores a pointer to a static NUL-terminated string.
        let found = unsafe { (self.cu.get_error_string)(code, &mut msg) } == 0;
        let message = if found && !msg.is_null() {
            // SAFETY: see above.
            unsafe { CStr::from_ptr(msg) }
                .to_string_lossy()
                .into_owned()
        } else {
            "unknown error".into()
        };
        Err(CudaError::Driver {
            call,
            code,
            message,
        })
    }

    fn check_rtc(&self, call: &'static str, code: c_int) -> Result<(), CudaError> {
        if code == 0 {
            return Ok(());
        }
        // SAFETY: returns a pointer to a static NUL-terminated string.
        let msg = unsafe { CStr::from_ptr((self.rtc.get_error_string)(code)) };
        Err(CudaError::Compile(format!(
            "{call} failed: {}",
            msg.to_string_lossy()
        )))
    }

    /// `(major, minor)` driver API version, e.g. `(13, 0)`.
    pub(crate) fn driver_version(&self) -> Result<(i32, i32), CudaError> {
        let mut v = 0;
        // SAFETY: valid out-pointer.
        self.check("cuDriverGetVersion", unsafe {
            (self.cu.driver_get_version)(&mut v)
        })?;
        Ok((v / 1000, (v % 1000) / 10))
    }

    /// `(major, minor)` NVRTC version.
    pub(crate) fn nvrtc_version(&self) -> Result<(i32, i32), CudaError> {
        let (mut major, mut minor) = (0, 0);
        // SAFETY: valid out-pointers.
        self.check_rtc("nvrtcVersion", unsafe {
            (self.rtc.version)(&mut major, &mut minor)
        })?;
        Ok((major, minor))
    }

    pub(crate) fn device_count(&self) -> Result<usize, CudaError> {
        let mut n = 0;
        // SAFETY: valid out-pointer.
        self.check("cuDeviceGetCount", unsafe {
            (self.cu.device_get_count)(&mut n)
        })?;
        Ok(n.max(0) as usize)
    }

    pub(crate) fn device(&self, ordinal: usize) -> Result<CuDevice, CudaError> {
        let mut dev = 0;
        let ordinal = c_int::try_from(ordinal).unwrap_or(c_int::MAX);
        // SAFETY: valid out-pointer.
        self.check("cuDeviceGet", unsafe {
            (self.cu.device_get)(&mut dev, ordinal)
        })?;
        Ok(dev)
    }

    pub(crate) fn device_name(&self, dev: CuDevice) -> Result<String, CudaError> {
        let mut buf = [0 as c_char; 256];
        // SAFETY: the driver writes at most `buf.len()` bytes, NUL included.
        self.check("cuDeviceGetName", unsafe {
            (self.cu.device_get_name)(buf.as_mut_ptr(), buf.len() as c_int, dev)
        })?;
        // SAFETY: the driver NUL-terminated the buffer.
        Ok(unsafe { CStr::from_ptr(buf.as_ptr()) }
            .to_string_lossy()
            .into_owned())
    }

    pub(crate) fn device_total_memory(&self, dev: CuDevice) -> Result<usize, CudaError> {
        let mut bytes = 0;
        // SAFETY: valid out-pointer.
        self.check("cuDeviceTotalMem", unsafe {
            (self.cu.device_total_mem)(&mut bytes, dev)
        })?;
        Ok(bytes)
    }

    pub(crate) fn device_attribute(&self, dev: CuDevice, attr: i32) -> Result<i32, CudaError> {
        let mut v = 0;
        // SAFETY: valid out-pointer.
        self.check("cuDeviceGetAttribute", unsafe {
            (self.cu.device_get_attribute)(&mut v, attr, dev)
        })?;
        Ok(v)
    }

    pub(crate) fn retain_primary_context(&self, dev: CuDevice) -> Result<Context, CudaError> {
        // How the CPU waits for the GPU. The driver's default spins when
        // there are more cores than contexts — one core at full clock for
        // as long as the GPU is busy, which on a laptop heats the CPU as
        // much as real work. Blocking sync sleeps until the GPU signals
        // instead (a few microseconds more per wait). FERRON_CUDA_SPIN=1
        // restores spinning.
        const SCHED_SPIN: c_uint = 0x01;
        const SCHED_BLOCKING_SYNC: c_uint = 0x04;
        let spin = std::env::var("FERRON_CUDA_SPIN").is_ok_and(|v| v == "1");
        let flags = if spin {
            SCHED_SPIN
        } else {
            SCHED_BLOCKING_SYNC
        };
        // SAFETY: no pointers. Fails harmlessly if another user of the
        // primary context already fixed different flags.
        let _ = unsafe { (self.cu.primary_ctx_set_flags)(dev, flags) };
        let mut ctx = std::ptr::null_mut();
        // SAFETY: valid out-pointer.
        self.check("cuDevicePrimaryCtxRetain", unsafe {
            (self.cu.primary_ctx_retain)(&mut ctx, dev)
        })?;
        Ok(Context(ctx))
    }

    pub(crate) fn release_primary_context(&self, dev: CuDevice) {
        // SAFETY: no pointers; releasing an unretained context only errors.
        let _ = unsafe { (self.cu.primary_ctx_release)(dev) };
    }

    pub(crate) fn set_current(&self, ctx: &Context) -> Result<(), CudaError> {
        // SAFETY: `ctx` was produced by the driver.
        self.check("cuCtxSetCurrent", unsafe {
            (self.cu.ctx_set_current)(ctx.0)
        })
    }

    pub(crate) fn synchronize(&self) -> Result<(), CudaError> {
        // SAFETY: no arguments.
        self.check("cuCtxSynchronize", unsafe { (self.cu.ctx_synchronize)() })
    }

    pub(crate) fn alloc(&self, bytes: usize) -> Result<DevicePtr, CudaError> {
        let mut ptr = 0;
        // SAFETY: valid out-pointer.
        self.check("cuMemAlloc", unsafe {
            (self.cu.mem_alloc)(&mut ptr, bytes)
        })?;
        Ok(ptr)
    }

    pub(crate) fn free(&self, ptr: DevicePtr) {
        // SAFETY: freeing a device address only affects device memory.
        let _ = unsafe { (self.cu.mem_free)(ptr) };
    }

    /// Copies `src` to device memory at `dst`.
    pub(crate) fn copy_to_device(&self, dst: DevicePtr, src: &[f32]) -> Result<(), CudaError> {
        // SAFETY: reads exactly `size_of_val(src)` bytes from a live slice.
        self.check("cuMemcpyHtoD", unsafe {
            (self.cu.memcpy_htod)(dst, src.as_ptr().cast(), size_of_val(src))
        })
    }

    /// Copies device memory at `src` into `dst`.
    pub(crate) fn copy_to_host(&self, dst: &mut [f32], src: DevicePtr) -> Result<(), CudaError> {
        // SAFETY: writes exactly `size_of_val(dst)` bytes into a live,
        // exclusively borrowed slice.
        self.check("cuMemcpyDtoH", unsafe {
            (self.cu.memcpy_dtoh)(dst.as_mut_ptr().cast(), src, size_of_val(dst))
        })
    }

    /// Copies `count` floats between device allocations.
    pub(crate) fn copy_device(
        &self,
        dst: DevicePtr,
        src: DevicePtr,
        count: usize,
    ) -> Result<(), CudaError> {
        // SAFETY: device-to-device; no host memory involved.
        self.check("cuMemcpyDtoD", unsafe {
            (self.cu.memcpy_dtod)(dst, src, count * 4)
        })
    }

    /// Sets `count` floats at `dst` to zero.
    pub(crate) fn zero(&self, dst: DevicePtr, count: usize) -> Result<(), CudaError> {
        // SAFETY: device memory only.
        self.check("cuMemsetD32", unsafe {
            (self.cu.memset_d32)(dst, 0, count)
        })
    }

    /// Compiles CUDA C source with NVRTC.
    ///
    /// With `--gpu-architecture=sm_XY` NVRTC emits a cubin (machine code
    /// for that GPU); with `compute_XY` or no architecture it emits PTX,
    /// which the driver JIT-compiles at load time.
    pub(crate) fn compile(
        &self,
        source: &str,
        name: &str,
        options: &[String],
        output: CodeKind,
    ) -> Result<Image, CudaError> {
        let src = CString::new(source).map_err(|_| CudaError::Compile("NUL in source".into()))?;
        let name = CString::new(name).map_err(|_| CudaError::Compile("NUL in name".into()))?;
        let opts: Vec<CString> = options
            .iter()
            .map(|o| CString::new(o.as_str()).expect("options contain no NUL"))
            .collect();
        let opt_ptrs: Vec<*const c_char> = opts.iter().map(|o| o.as_ptr()).collect();

        let mut prog = std::ptr::null_mut();
        // SAFETY: valid strings; zero headers with null arrays is allowed.
        self.check_rtc("nvrtcCreateProgram", unsafe {
            (self.rtc.create_program)(
                &mut prog,
                src.as_ptr(),
                name.as_ptr(),
                0,
                std::ptr::null(),
                std::ptr::null(),
            )
        })?;

        let result = (|| {
            // SAFETY: `prog` is live; `opt_ptrs` holds `len` valid strings.
            let status = unsafe {
                (self.rtc.compile_program)(prog, opt_ptrs.len() as c_int, opt_ptrs.as_ptr())
            };
            if status != 0 {
                let mut len = 0;
                // SAFETY: valid out-pointer.
                unsafe { (self.rtc.get_program_log_size)(prog, &mut len) };
                let mut log = vec![0u8; len.max(1)];
                // SAFETY: `log` has room for `len` bytes.
                unsafe { (self.rtc.get_program_log)(prog, log.as_mut_ptr().cast()) };
                let log = String::from_utf8_lossy(&log)
                    .trim_end_matches('\0')
                    .to_string();
                return Err(CudaError::Compile(log));
            }
            let (size_fn, get_fn, what) = match output {
                CodeKind::Cubin => (self.rtc.get_cubin_size, self.rtc.get_cubin, "nvrtcGetCUBIN"),
                CodeKind::Ptx => (self.rtc.get_ptx_size, self.rtc.get_ptx, "nvrtcGetPTX"),
            };
            let mut len = 0;
            // SAFETY: valid out-pointer.
            self.check_rtc(what, unsafe { size_fn(prog, &mut len) })?;
            if len == 0 {
                return Err(CudaError::Compile(format!("{what} returned no code")));
            }
            let mut bytes = vec![0u8; len];
            // SAFETY: `bytes` has room for the `len` bytes NVRTC reported.
            self.check_rtc(what, unsafe { get_fn(prog, bytes.as_mut_ptr().cast()) })?;
            if output == CodeKind::Ptx && bytes.last() != Some(&0) {
                bytes.push(0); // the driver reads PTX up to its NUL
            }
            Ok(Image { bytes })
        })();

        // SAFETY: `prog` is live and destroyed exactly once.
        unsafe { (self.rtc.destroy_program)(&mut prog) };
        result
    }

    pub(crate) fn load_module(&self, image: &Image) -> Result<Module, CudaError> {
        let mut module = std::ptr::null_mut();
        // SAFETY: `image` is exactly what NVRTC produced: a NUL-terminated
        // PTX string, or a cubin ELF image whose header gives its own size.
        self.check("cuModuleLoadData", unsafe {
            (self.cu.module_load_data)(&mut module, image.bytes.as_ptr().cast())
        })?;
        Ok(Module(module))
    }

    pub(crate) fn unload_module(&self, module: &Module) {
        // SAFETY: `module` was loaded by the driver.
        let _ = unsafe { (self.cu.module_unload)(module.0) };
    }

    pub(crate) fn function(&self, module: &Module, name: &str) -> Result<Function, CudaError> {
        let c = CString::new(name).expect("kernel names contain no NUL");
        let mut f = std::ptr::null_mut();
        // SAFETY: valid out-pointer, module and string.
        self.check("cuModuleGetFunction", unsafe {
            (self.cu.module_get_function)(&mut f, module.0, c.as_ptr())
        })?;
        Ok(Function(f))
    }

    /// Launches `f` with a grid of `grid` blocks of `block` threads.
    ///
    /// `signature` must be the kernel's parameter list as written in its
    /// CUDA source; `args` is checked against it, so the driver only ever
    /// reads argument storage of the size it expects.
    pub(crate) fn launch(
        &self,
        f: Function,
        signature: &[ArgKind],
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        args: &[Arg],
    ) -> Result<(), CudaError> {
        let kinds: Vec<ArgKind> = args.iter().map(Arg::kind).collect();
        assert_eq!(
            kinds, signature,
            "kernel arguments do not match its signature"
        );
        // Pointers into `args`, which outlives the launch call.
        let mut params: Vec<*mut c_void> = args
            .iter()
            .map(|a| match a {
                Arg::Ptr(p) => p as *const DevicePtr as *mut c_void,
                Arg::I32(v) => v as *const i32 as *mut c_void,
                Arg::F32(v) => v as *const f32 as *mut c_void,
            })
            .collect();
        // SAFETY: `f` is a live kernel; `params` has one correctly sized
        // entry per kernel parameter (checked above); null stream = default.
        self.check("cuLaunchKernel", unsafe {
            (self.cu.launch_kernel)(
                f.0,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                0,
                std::ptr::null_mut(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        })
    }
}
