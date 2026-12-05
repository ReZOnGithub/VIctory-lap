//! What a command allocator with its list costs the process on this card and
//! driver: private bytes before and after making 500 of them, after
//! recording into them, and after letting them go.
//! `cargo run --release -p victory-gpu --example allocators`
#[cfg(windows)]
fn main() -> windows::core::Result<()> {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let private = || {
        // SAFETY: a sized structure for our own process.
        unsafe {
            let mut c: PROCESS_MEMORY_COUNTERS_EX = std::mem::zeroed();
            c.cb = size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
            K32GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut c).cast(), c.cb);
            (c.PrivateUsage as f64 / 1048576.0, c.WorkingSetSize as f64 / 1048576.0)
        }
    };
    const N: usize = 500;
    // SAFETY: plain object creation and recording on lists of our own.
    unsafe {
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device)?;
        let device = device.unwrap();
        let start = private();
        let mut all = Vec::new();
        for _ in 0..N {
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
            all.push((allocator, list));
        }
        let made = private();
        println!("{N} allocators with a list each: private {:.0} -> {:.0} MB = {:.2} MB each; in memory {:.0} -> {:.0} MB = {:.2} MB each", start.0, made.0, (made.0 - start.0) / N as f64, start.1, made.1, (made.1 - start.1) / N as f64);
        // Where that memory lies: private allocations of 8 MiB and more, by size.
        {
            use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, VirtualQuery};
            let mut by: std::collections::BTreeMap<(usize, usize), (usize, usize)> = Default::default();
            let (mut at, mut run): (usize, Option<(usize, usize, usize)>) = (0x10000, None);
            loop {
                let mut info: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
                if VirtualQuery(at as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) == 0 {
                    break;
                }
                let base = info.AllocationBase as usize;
                let private = info.Type == MEM_PRIVATE;
                match &mut run {
                    Some(r) if private && r.0 == base => {
                        r.1 += info.RegionSize;
                        if info.State == MEM_COMMIT { r.2 += info.RegionSize }
                    }
                    _ => {
                        if let Some(r) = run.take() && r.1 >= 8 << 20 {
                            let e = by.entry((r.1 >> 20, 0)).or_default();
                            e.0 += 1;
                            e.1 += r.2 >> 20;
                        }
                        if private { run = Some((base, info.RegionSize, if info.State == MEM_COMMIT { info.RegionSize } else { 0 })) }
                    }
                }
                at = info.BaseAddress as usize + info.RegionSize;
            }
            for ((mb, _), (n, committed)) in by.iter().rev().take(8) {
                println!("   {n} private allocations of {mb} MB, {committed} MB of them committed");
            }
        }
        let viewport = D3D12_VIEWPORT { Width: 16.0, Height: 16.0, MaxDepth: 1.0, ..Default::default() };
        for (_, list) in &all {
            for _ in 0..2000 {
                list.RSSetViewports(&[viewport]);
                list.OMSetStencilRef(1);
            }
            list.Close()?;
        }
        let recorded = private();
        println!("after 4,000 small commands in each: private {:.0} MB = {:.2} MB each; in memory {:.0} MB = {:.2} MB each", recorded.0, (recorded.0 - start.0) / N as f64, recorded.1, (recorded.1 - start.1) / N as f64);
        for (allocator, list) in &all {
            allocator.Reset()?;
            list.Reset(allocator, None)?;
            list.Close()?;
        }
        let reset = private();
        println!("after resetting them: private {:.0} MB = {:.2} MB each", reset.0, (reset.0 - start.0) / N as f64);
        let lists: Vec<ID3D12GraphicsCommandList> = all.drain(..).map(|(_, list)| list).collect();
        let no_allocators = private();
        println!("allocators let go, lists kept: private {:.0} MB = {:.2} MB each", no_allocators.0, (no_allocators.0 - start.0) / N as f64);
        drop(lists);
        let gone = private();
        println!("all let go: private {:.0} MB", gone.0);
    }
    Ok(())
}

#[cfg(not(windows))]
fn main() {}
