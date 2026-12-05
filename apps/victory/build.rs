//! Exports the Agility SDK selectors (`src/agility.rs`) from the executable,
//! where `d3d12.dll` looks for them.

fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows")
        && std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc")
    {
        for symbol in ["D3D12SDKVersion", "D3D12SDKPath"] {
            println!("cargo:rustc-link-arg-bins=/EXPORT:{symbol},DATA");
        }
        // `/HIGHENTROPYVA:NO`: the address space is randomised from a low
        // start, not from one above 2^40. Mappings the driver places itself
        // (the card's memory mapped for the CPU) then land where the title's
        // addresses lie, below the by-address directory's 2^37: what placing
        // the title's write-combined memory in the card's needs. (From
        // SandBar-developer/VIctory-SandBar, `apps/victory/build.rs`,
        // GPL-3.0-or-later, as this; there with high entropy they were
        // always above 2^40.)
        println!("cargo:rustc-link-arg-bins=/HIGHENTROPYVA:NO");
    }
    println!("cargo:rerun-if-changed=build.rs");
}
