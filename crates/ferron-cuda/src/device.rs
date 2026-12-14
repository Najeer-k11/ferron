use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use crate::CudaError;
use crate::kernels::{SIGNATURES, SOURCE};
use crate::sys::{
    self, Api, Arg, ArgKind, CodeKind, Context, CuDevice, DevicePtr, Function, Module, attribute,
};

/// A `(major, minor)` version or compute capability.
pub type Version = (i32, i32);

/// How matrix products are computed; see [`Device::set_matmul_precision`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MatmulPrecision {
    /// Full FP32 arithmetic (the default).
    #[default]
    Fp32,
    /// bfloat16 inputs on the tensor cores, FP32 accumulation.
    Bf16,
}

/// A CUDA GPU with Ferron's kernels compiled and loaded.
///
/// Cheap to clone (shared handle). Creating one compiles the kernels with
/// NVRTC for this GPU's exact architecture, which takes a moment, so create
/// it once and reuse it.
#[derive(Clone)]
pub struct Device {
    inner: Arc<Inner>,
}

/// A retained primary context, released on drop — so every exit path out
/// of [`Device::new`] balances the retain exactly once.
struct RetainedContext {
    api: &'static Api,
    dev: CuDevice,
    ctx: Context,
}

impl Drop for RetainedContext {
    fn drop(&mut self) {
        self.api.release_primary_context(self.dev);
    }
}

struct Inner {
    api: &'static Api,
    ordinal: usize,
    // Field order matters: `module` is unloaded in `Inner::drop`, before
    // `ctx` (dropped after it) releases the context.
    ctx: RetainedContext,
    module: Module,
    kernels: HashMap<&'static str, (Function, &'static [ArgKind])>,
    pool: Mutex<Pool>,
    name: String,
    total_memory: usize,
    compute_capability: Version,
    multiprocessors: i32,
    /// Matrix products use BF16 tensor cores (see `set_matmul_precision`).
    matmul_bf16: AtomicBool,
}

impl Drop for Inner {
    fn drop(&mut self) {
        if self.api.set_current(&self.ctx.ctx).is_ok() {
            self.pool
                .get_mut()
                .unwrap_or_else(|e| e.into_inner())
                .release(self.api);
            self.api.unload_module(&self.module);
        }
    }
}

/// Freed device allocations kept for reuse, keyed by (rounded) size.
///
/// `cuMemFree` synchronizes the whole device and `cuMemAlloc` is slow, so
/// freeing per operation would serialize the GPU. All work runs in order
/// on one stream, so a block released by the host can be handed to the
/// next operation immediately: any kernel still reading it was queued
/// earlier and finishes first.
#[derive(Default)]
struct Pool {
    free: HashMap<usize, Vec<DevicePtr>>,
    bytes: usize,
}

impl Pool {
    fn release(&mut self, api: &Api) {
        for ptr in self.free.drain().flat_map(|(_, v)| v) {
            api.free(ptr);
        }
        self.bytes = 0;
    }
}

/// Allocation sizes are rounded so freed blocks fit later requests: powers
/// of two up to 1 MiB, then whole MiBs.
fn rounded_bytes(len: usize) -> usize {
    const MIB: usize = 1 << 20;
    let bytes = (len * 4).max(256);
    if bytes <= MIB {
        bytes.next_power_of_two()
    } else {
        bytes.div_ceil(MIB) * MIB
    }
}

impl Device {
    /// Opens GPU number `ordinal` (0 for the first).
    ///
    /// Fails with [`CudaError::Unavailable`] when the driver, NVRTC or the
    /// device cannot be found, so callers can fall back to the CPU.
    pub fn new(ordinal: usize) -> Result<Device, CudaError> {
        let api = sys::api()?;
        let count = api.device_count()?;
        if ordinal >= count {
            return Err(CudaError::Unavailable(format!(
                "no CUDA device {ordinal} ({count} found)"
            )));
        }
        let dev = api.device(ordinal)?;
        let ctx = RetainedContext {
            api,
            dev,
            ctx: api.retain_primary_context(dev)?,
        };
        // Any early return below drops `ctx` (and, once built, `inner`),
        // undoing the retain and the module load.
        let build = || -> Result<Inner, CudaError> {
            api.set_current(&ctx.ctx)?;
            let compute_capability = (
                api.device_attribute(dev, attribute::COMPUTE_CAPABILITY_MAJOR)?,
                api.device_attribute(dev, attribute::COMPUTE_CAPABILITY_MINOR)?,
            );
            let name = api.device_name(dev)?;
            let total_memory = api.device_total_memory(dev)?;
            let multiprocessors = api.device_attribute(dev, attribute::MULTIPROCESSOR_COUNT)?;
            let module = Self::build_module(api, compute_capability)?;
            let mut inner = Inner {
                api,
                ordinal,
                ctx,
                module,
                kernels: HashMap::new(),
                pool: Mutex::new(Pool::default()),
                name,
                total_memory,
                compute_capability,
                multiprocessors,
                matmul_bf16: AtomicBool::new(false),
            };
            for &(kernel, signature) in SIGNATURES {
                let f = api.function(&inner.module, kernel)?;
                inner.kernels.insert(kernel, (f, signature));
            }
            Ok(inner)
        };
        build().map(|inner| Device {
            inner: Arc::new(inner),
        })
    }

    /// Compiles and loads the kernels, preferring machine code for this
    /// exact GPU (`sm_XY` cubin). Cubins load on any driver of the same
    /// major CUDA version, whereas PTX from an NVRTC newer than the driver
    /// is rejected, so PTX is only the fallback (e.g. for a GPU newer than
    /// this NVRTC knows).
    fn build_module(api: &'static Api, (major, minor): Version) -> Result<Module, CudaError> {
        let attempts = [
            (
                format!("--gpu-architecture=sm_{major}{minor}"),
                CodeKind::Cubin,
            ),
            (
                format!("--gpu-architecture=compute_{major}{minor}"),
                CodeKind::Ptx,
            ),
            (String::new(), CodeKind::Ptx), // NVRTC's default target
        ];
        let mut errors = Vec::new();
        for (arch, kind) in attempts {
            let options: Vec<String> = [arch.clone()]
                .into_iter()
                .filter(|o| !o.is_empty())
                .collect();
            match api
                .compile(SOURCE, "ferron_kernels.cu", &options, kind)
                .and_then(|image| api.load_module(&image))
            {
                Ok(module) => return Ok(module),
                Err(e) => errors.push(format!("[{arch}] {e}")),
            }
        }
        Err(CudaError::Compile(format!(
            "could not build kernels for sm_{major}{minor}:\n{}",
            errors.join("\n")
        )))
    }

    /// Number of CUDA GPUs (0 if CUDA is unavailable).
    pub fn count() -> usize {
        sys::api().and_then(|a| a.device_count()).unwrap_or(0)
    }

    /// `((driver major, minor), (nvrtc major, minor))`.
    pub fn versions() -> Result<(Version, Version), CudaError> {
        let api = sys::api()?;
        Ok((api.driver_version()?, api.nvrtc_version()?))
    }

    /// The GPU's marketing name.
    pub fn name(&self) -> &str {
        &self.inner.name
    }

    /// Device index.
    pub fn ordinal(&self) -> usize {
        self.inner.ordinal
    }

    /// Total device memory in bytes.
    pub fn total_memory(&self) -> usize {
        self.inner.total_memory
    }

    /// `(major, minor)` compute capability, e.g. `(8, 9)`.
    pub fn compute_capability(&self) -> Version {
        self.inner.compute_capability
    }

    /// Number of streaming multiprocessors.
    pub fn multiprocessors(&self) -> i32 {
        self.inner.multiprocessors
    }

    /// Chooses how matrix products of FP32 tensors on this device are
    /// computed (all handles to the device share the setting). With
    /// [`MatmulPrecision::Bf16`] the operands are rounded to bfloat16 and
    /// multiplied on the tensor cores with FP32 accumulation: several
    /// times faster, at about three significant digits per input — the
    /// usual trade in mixed-precision training (PyTorch's
    /// `set_float32_matmul_precision("medium")`). Returns `false`, leaving
    /// FP32, if the GPU has no BF16 tensor cores (compute capability < 8.0).
    pub fn set_matmul_precision(&self, precision: MatmulPrecision) -> bool {
        let bf16 = precision == MatmulPrecision::Bf16;
        if bf16 && self.inner.compute_capability.0 < 8 {
            return false;
        }
        self.inner.matmul_bf16.store(bf16, Ordering::Relaxed);
        true
    }

    /// The current [`set_matmul_precision`](Self::set_matmul_precision).
    pub fn matmul_precision(&self) -> MatmulPrecision {
        if self.inner.matmul_bf16.load(Ordering::Relaxed) {
            MatmulPrecision::Bf16
        } else {
            MatmulPrecision::Fp32
        }
    }

    /// Blocks until all queued GPU work has finished (and surfaces any
    /// asynchronous kernel error).
    pub fn synchronize(&self) -> Result<(), CudaError> {
        self.bind()?.synchronize()
    }

    /// A process-unique identity for this opened device.
    pub(crate) fn id(&self) -> usize {
        Arc::as_ptr(&self.inner) as usize
    }

    /// Whether two handles refer to the same opened device.
    pub fn same_as(&self, other: &Device) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// Makes this device's context current on the calling thread.
    pub(crate) fn bind(&self) -> Result<&'static Api, CudaError> {
        self.inner.api.set_current(&self.inner.ctx.ctx)?;
        Ok(self.inner.api)
    }

    /// Launches a kernel by name with an explicit grid.
    pub(crate) fn launch(
        &self,
        kernel: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        args: &[Arg],
    ) -> Result<(), CudaError> {
        let api = self.bind()?;
        let &(f, signature) = self
            .inner
            .kernels
            .get(kernel)
            .unwrap_or_else(|| panic!("unknown kernel {kernel}"));
        api.launch(f, signature, grid, block, args)
    }

    /// Launches one thread per element (blocks of 256).
    pub(crate) fn launch_1d(&self, kernel: &str, n: usize, args: &[Arg]) -> Result<(), CudaError> {
        let blocks = u32::try_from(n.div_ceil(256).max(1)).expect("too many elements");
        self.launch(kernel, (blocks, 1, 1), (256, 1, 1), args)
    }
}

impl fmt::Debug for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (major, minor) = self.compute_capability();
        write!(
            f,
            "Device({}: {}, sm_{major}{minor}, {} MiB)",
            self.ordinal(),
            self.name(),
            self.total_memory() >> 20
        )
    }
}

/// An owned allocation of `f32`s in device memory, returned to the
/// device's pool on drop.
pub(crate) struct Buffer {
    device: Device,
    ptr: DevicePtr,
    len: usize,
    bytes: usize,
}

impl Buffer {
    /// Uninitialized storage for `len` floats.
    pub(crate) fn alloc(device: &Device, len: usize) -> Result<Buffer, CudaError> {
        if len == 0 {
            return Ok(Buffer {
                device: device.clone(),
                ptr: 0,
                len,
                bytes: 0,
            });
        }
        let bytes = rounded_bytes(len);
        let reused = {
            let mut pool = device.inner.pool.lock().unwrap_or_else(|e| e.into_inner());
            let ptr = pool.free.get_mut(&bytes).and_then(Vec::pop);
            if ptr.is_some() {
                pool.bytes -= bytes;
            }
            ptr
        };
        let ptr = match reused {
            Some(ptr) => ptr,
            None => {
                let api = device.bind()?;
                api.alloc(bytes).or_else(|_| {
                    // Out of memory: give the cached blocks back and retry.
                    device
                        .inner
                        .pool
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .release(api);
                    api.alloc(bytes)
                })?
            }
        };
        Ok(Buffer {
            device: device.clone(),
            ptr,
            len,
            bytes,
        })
    }

    /// `len` zeros.
    pub(crate) fn zeros(device: &Device, len: usize) -> Result<Buffer, CudaError> {
        let b = Self::alloc(device, len)?;
        if len > 0 {
            device.bind()?.zero(b.ptr, len)?;
        }
        Ok(b)
    }

    /// A device copy of `data`.
    pub(crate) fn upload(device: &Device, data: &[f32]) -> Result<Buffer, CudaError> {
        let b = Self::alloc(device, data.len())?;
        if !data.is_empty() {
            device.bind()?.copy_to_device(b.ptr, data)?;
        }
        Ok(b)
    }

    /// Uploads integers (as 32-bit words, for kernels taking `const int*`).
    /// `None` if a value does not fit in an `i32`.
    pub(crate) fn upload_i32(
        device: &Device,
        values: impl IntoIterator<Item = usize>,
    ) -> Result<Option<Buffer>, CudaError> {
        let words: Option<Vec<f32>> = values
            .into_iter()
            .map(|v| i32::try_from(v).ok().map(|v| f32::from_bits(v as u32)))
            .collect();
        words.map(|w| Buffer::upload(device, &w)).transpose()
    }

    /// Copies the contents into `dst` (which must have the same length).
    pub(crate) fn download(&self, dst: &mut [f32]) -> Result<(), CudaError> {
        assert_eq!(dst.len(), self.len, "download length mismatch");
        if self.len > 0 {
            self.device.bind()?.copy_to_host(dst, self.ptr)?;
        }
        Ok(())
    }

    /// A device-side copy.
    pub(crate) fn duplicate(&self) -> Result<Buffer, CudaError> {
        let b = Self::alloc(&self.device, self.len)?;
        if self.len > 0 {
            self.device.bind()?.copy_device(b.ptr, self.ptr, self.len)?;
        }
        Ok(b)
    }

    pub(crate) fn device(&self) -> &Device {
        &self.device
    }

    pub(crate) fn arg(&self) -> Arg {
        Arg::Ptr(self.ptr)
    }

    /// The device address `offset` floats into the buffer.
    pub(crate) fn addr(&self, offset: usize) -> DevicePtr {
        debug_assert!(offset <= self.len);
        self.ptr + 4 * offset as u64
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if self.ptr == 0 {
            return;
        }
        let inner = &self.device.inner;
        let mut pool = inner.pool.lock().unwrap_or_else(|e| e.into_inner());
        // Cache up to half the device's memory; free beyond that.
        if pool.bytes + self.bytes <= inner.total_memory / 2 {
            pool.free.entry(self.bytes).or_default().push(self.ptr);
            pool.bytes += self.bytes;
        } else if let Ok(api) = self.device.bind() {
            api.free(self.ptr);
        }
    }
}
