//! Diagnostics: pictures of what the host top levels hold
//! (`VICTORY_RT_VIEW=<folder>`), to see whether a fault of the traced
//! picture lies in the structures or in what the tracing programs read of a
//! hit.
//!
//! Every [`EVERY`] frames each top level built gets panoramas (equirectangular,
//! x the direction around the up axis z, y from up to down) traced from one
//! point by a pass of ours, `<folder>\rtview.dxil` (the test kit's
//! `rtview\rtview.hlsl`, compiled by dxc as `cs_6_5`): mode 0 every triangle
//! (a colour an instance, shaded by the surface's slope and distance), mode 1
//! only what is opaque without a candidate's code. Saved as
//! `<folder>\tlas-<frame>-<address>-p<point>-m<mode>.png`, with the instances as
//! `<folder>\tlas-<frame>-<address>.csv`.
//!
//! The points: `VICTORY_RT_VIEW_AT=x,y,z;x,y,z..`; without it the origin
//! (`-p<n>` in a picture's name: the point's number).

use std::collections::HashSet;
use std::path::PathBuf;

use super::*;

const WIDTH: u32 = 1536;
const HEIGHT: u32 = 768;
/// Frames between pictures.
const EVERY: u64 = 600;
/// Frames a copy back is left before it is read.
const LANDED: u64 = 8;

fn folder() -> Option<&'static PathBuf> {
    static FOLDER: OnceLock<Option<PathBuf>> = OnceLock::new();
    FOLDER.get_or_init(|| std::env::var_os("VICTORY_RT_VIEW").map(PathBuf::from).filter(|p| p.is_dir())).as_ref()
}

fn pass() -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let code = std::fs::read(folder()?.join("rtview.dxil")).ok()?;
        let device = &ready()?.device;
        // SAFETY: the code lives through the calls; the root signature is
        // inside it.
        unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &code).ok()?;
            let pso: ID3D12PipelineState = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                    ..Default::default()
                })
                .ok()?;
            Some(Pass { root, pso })
        }
    })
    .as_ref()
}

/// A picture copied back, to save once its list has run.
struct Pending {
    buffer: ID3D12Resource,
    frame: u64,
    path: PathBuf,
}

// SAFETY: a D3D12 object (free-threaded) and plain data.
unsafe impl Send for Pending {}

static PENDING: Mutex<Vec<Pending>> = Mutex::new(Vec::new());

/// The window of frames pictures are being taken in, and the top levels
/// that have theirs.
static SHOT: Mutex<(u64, Vec<u64>)> = Mutex::new((0, Vec::new()));

fn save(frame: u64) {
    let due: Vec<Pending> = {
        let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        let (due, wait) = std::mem::take(&mut *pending).into_iter().partition(|p| p.frame + LANDED <= frame);
        *pending = wait;
        due
    };
    for p in due {
        let bytes = (WIDTH * HEIGHT * 4) as usize;
        let mut data: *mut std::ffi::c_void = std::ptr::null_mut();
        // SAFETY: a readback buffer of `bytes` bytes whose list ran frames ago.
        unsafe {
            if p.buffer.Map(0, None, Some(&mut data)).is_err() || data.is_null() {
                continue;
            }
            let rgba = std::slice::from_raw_parts(data.cast::<u8>(), bytes);
            let rgb: Vec<u8> = rgba.chunks_exact(4).flat_map(|c| [c[0], c[1], c[2]]).collect();
            p.buffer.Unmap(0, None);
            match std::fs::write(&p.path, crate::capture::png(WIDTH, HEIGHT, &rgb)) {
                Ok(()) => tracing::info!(path = %p.path.display(), "host ray tracing: a top level's panorama saved"),
                Err(e) => tracing::warn!(error = %e, "host ray tracing: a panorama not saved"),
            }
        }
    }
}

fn place(i: &[u32; 16]) -> [f32; 3] {
    [f32::from_bits(i[3]), f32::from_bits(i[7]), f32::from_bits(i[11])]
}

/// The points the panoramas are traced from: `VICTORY_RT_VIEW_AT=x,y,z;..`,
/// else the origin (the title's structures are in a space about the
/// camera: skinned meshes' instances have no transform and lie around 0).
fn origins() -> &'static [[f32; 3]] {
    static AT: OnceLock<Vec<[f32; 3]>> = OnceLock::new();
    AT.get_or_init(|| {
        let given: Vec<[f32; 3]> = std::env::var("VICTORY_RT_VIEW_AT")
            .ok()
            .map(|v| {
                v.split(';')
                    .filter_map(|p| {
                        let p: Vec<f32> = p.split(',').filter_map(|s| s.trim().parse().ok()).collect();
                        (p.len() == 3).then(|| [p[0], p[1], p[2]])
                    })
                    .collect()
            })
            .unwrap_or_default();
        if given.is_empty() { vec![[0.0; 3]] } else { given }
    })
}

/// After the builds of `jobs` on `l` (`built`: job, host address): the
/// panoramas of the top levels among them, when due. Whether the pass ran.
pub(super) fn record(l: &HostList, l4: &ID3D12GraphicsCommandList4, jobs: &[Job], built: &[(usize, u64)]) -> bool {
    let Some(folder) = folder() else { return false };
    let frame = crate::frame::current();
    save(frame);
    let tops: Vec<(usize, u64)> = built.iter().copied().filter(|&(k, _)| jobs[k].top && !jobs[k].instances.is_empty()).collect();
    if tops.is_empty() {
        return false;
    }
    let due: Vec<(usize, u64)> = {
        let mut shot = SHOT.lock().unwrap_or_else(|e| e.into_inner());
        if frame >= shot.0 + EVERY {
            *shot = (frame, Vec::new());
        }
        if frame > shot.0 + 2 {
            return false;
        }
        let due: Vec<_> = tops.into_iter().filter(|&(k, _)| !shot.1.contains(&jobs[k].dest)).collect();
        shot.1.extend(due.iter().map(|&(k, _)| jobs[k].dest));
        due
    };
    let (Some(pass), Some(ready)) = (pass(), ready()) else { return false };
    let mut ran = false;
    for (k, gpu) in due {
        let job = &jobs[k];
        let dynamic: HashSet<u64> = map().values().filter(|s| !s.top && s.updatable).map(|s| s.gpu).collect();
        let mut csv = String::from("index,x,y,z,id_mask,contribution_flags,bottom,updatable\n");
        for (n, i) in job.instances.iter().enumerate() {
            let p = place(i);
            let blas = u64::from(i[14]) | u64::from(i[15]) << 32;
            csv.push_str(&format!("{n},{},{},{},{:08x},{:08x},{blas:x},{}\n", p[0], p[1], p[2], i[12], i[13], u8::from(dynamic.contains(&blas))));
        }
        let _ = std::fs::write(folder.join(format!("tlas-{frame}-{:x}.csv", job.dest)), csv);
        tracing::info!(
            frame,
            top = format_args!("{:#x}", job.dest),
            instances = job.instances.len(),
            "host ray tracing: panoramas of a top level"
        );
        // (Mode, instance mask: `rtview.hlsl`. Everything; then under the
        // title's shadow rays' mask 0xA0: back faces culled; front faces
        // culled, which from a lit point is what a shadow ray coming toward
        // it with back faces culled meets, with and without what needs a
        // candidate's code.)
        for (n, mode, mask) in (0..origins().len()).flat_map(|n| [(n, 0u32, 0xFFu32), (n, 2, 0xDA), (n, 3, 0xDA), (n, 2, 0x58), (n, 2, 0x40), (n, 2, 0x20)]) {
            let at = origins()[n];
            let bytes = u64::from(WIDTH * HEIGHT * 4);
            let Some(out) = buffer(bytes, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "a panorama") else { continue };
            let mut back: Option<ID3D12Resource> = None;
            // SAFETY: plain resource creation; an open list and live objects,
            // which the list keeps.
            unsafe {
                let made = ready.device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: bytes,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut back,
                );
                let Some(back) = back.filter(|_| made.is_ok()) else { continue };
                l.list.SetComputeRootSignature(&pass.root);
                l.list.SetPipelineState(&pass.pso);
                let constants = [at[0].to_bits(), at[1].to_bits(), at[2].to_bits(), WIDTH, HEIGHT, mode, mask, 0];
                l.list.SetComputeRoot32BitConstants(0, 8, constants.as_ptr().cast(), 0);
                l.list.SetComputeRootShaderResourceView(1, gpu);
                l.list.SetComputeRootUnorderedAccessView(2, out.GetGPUVirtualAddress());
                l.list.Dispatch(WIDTH.div_ceil(8), HEIGHT.div_ceil(8), 1);
                l4.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                            pResource: std::mem::transmute_copy(&out),
                            Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                            StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                        }),
                    },
                }]);
                l.list.CopyBufferRegion(&back, 0, &out, 0, bytes);
                l.keep(&out);
                l.keep(&back);
                PENDING.lock().unwrap_or_else(|e| e.into_inner()).push(Pending {
                    buffer: back,
                    frame,
                    path: folder.join(format!("tlas-{frame}-{:x}-p{n}-m{mode}-k{mask:02x}.png", job.dest)),
                });
            }
            ran = true;
        }
    }
    ran
}
