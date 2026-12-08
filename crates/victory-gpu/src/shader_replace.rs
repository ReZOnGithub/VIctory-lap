//! Our own compiled shaders in place of the translator's output, chosen by
//! the title program's hash: larp's replacement shaders (gamingwithhomie/larp,
//! GPL-3.0-or-later, `shaders/replace` and its `README.md`, the binding
//! contract), and this module after its `larp-gpu/src/shader_replace.rs`.
//!
//! The replacements are compiled HLSL that binds the interface of larp's
//! translation of the program, so a program with a replacement is translated
//! by larp's translator (`larp_shader`, taken as it is) for that interface,
//! the replacement's code put in its place ([`apply`]), and the interface
//! turned into ours ([`to_ours`]); the host then gives such a program what
//! larp's host gives it (`crate::draw`: the table lists `t252`, the shifts
//! `t253`, a table's constants as raw bytes).
//!
//! The folder ([`folder`]) is `VICTORY_SHADER_REPLACE=<folder>` when that is
//! set (`0`: none), else the first that exists of `shader-replace` in the
//! executable's folder, `..\..\shader-replace` from it, and the
//! repository's folder (`Get-RayTracing-Shaders.cmd` makes it there: the
//! files are larp's and this repository does not carry them,
//! `docs/asset-policy.md`). Without one no program is replaced. It holds `<hash>.<stage>.dxil`: the 16 hex digits
//! the layer prints for a program, and `vertex`, `pixel`, `compute` or
//! `mesh`; beside a container, `<hash>.<stage>.views` declares the structure
//! views the replacement traces with ray queries ([`View`]) and
//! `<hash>.<stage>.interface` the interface of a program that does not
//! translate ([`Interface`]).
//!
//! The folder is read once per process; every file is checked then and a
//! file that is not a usable container is refused with one line. A refused
//! file, or a replacement whose bindings the host does not declare, leaves
//! our own translation in place.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use larp_shader::emit::sites::{RTAS_VIEWS, SLOT_RT_COUNTS, SLOT_RTAS, USER_RTAS, is_rtas_slot};
use larp_shader::emit::{
    HostShader, ROOT_CBV_SPACE, SAMPLER_SPACE, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES, StaticSampler, USER_DATA_SPACE,
    USER_GROUP_BASE, UserData,
};
use larp_shader::{Container, DxilProgram, FourCC, HwStage, NativeProgram, ResourceType, RootType, ShaderKind};

/// The stages a replacement can be for, as the layer names them.
const STAGES: [(&str, ShaderKind); 4] = [
    ("vertex", ShaderKind::Vertex),
    ("pixel", ShaderKind::Pixel),
    ("compute", ShaderKind::Compute),
    ("mesh", ShaderKind::Mesh),
];

/// The layer's name of a translated program's stage.
pub fn stage_name(stage: HwStage) -> Option<&'static str> {
    match stage {
        HwStage::Vs => Some("vertex"),
        HwStage::Ps => Some("pixel"),
        HwStage::Cs => Some("compute"),
        HwStage::Ms => Some("mesh"),
        _ => None,
    }
}

/// A resource bound by register, as `PSV0` lists it.
#[derive(Debug, Clone, Copy)]
struct Binding {
    /// PSV resource type: 1 sampler, 2 CBV, 3 to 5 SRV (typed, raw,
    /// structured), 6 to 9 UAV (the same, and structured with a counter).
    kind: u32,
    space: u32,
    lower: u32,
    upper: u32,
    /// Whether the resource is a `RaytracingAccelerationStructure` (DXIL
    /// resource kind 16, in the records of `PSV0` version 1 and later; a raw
    /// SRV by its type).
    structure: bool,
}

/// DXIL's resource kind of a `RaytracingAccelerationStructure`.
const KIND_STRUCTURE: u32 = 16;

/// A structure view a replacement declares: the host top level bound at
/// `t<SLOT_RTAS + k> space1` is the one the title's view names that begins
/// at dword `dword` of the descriptor table at root parameter `slot`, as the
/// translation of a substituted walk declares it (`emit::sites`: root SRV
/// `SLOT_RTAS + k` and a user-data dword of kind `USER_RTAS + k` naming the
/// table and dword, which the shader does not read).
///
/// With `positions` (the word after the dword): also the root UAVs
/// `u<SLOT_INSTANCES + k> space1`, the instance array of that top level,
/// `u<SLOT_POOL> space1`, the pool of the bottom levels' copies of their
/// triangles' positions, and `u<SLOT_RT_COUNTS> space1`, the counters the
/// replacement adds to (`crate::rt::POSITION_COUNTS_AT`), all read only but
/// the counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct View {
    k: u8,
    slot: u8,
    dword: u32,
    positions: bool,
}

impl std::fmt::Display for Binding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (class, what) = match self.kind {
            4 if self.structure => ('t', "ray-tracing structure"),
            1 => ('s', "sampler"),
            2 => ('b', "constant buffer"),
            3 => ('t', "typed SRV"),
            4 => ('t', "raw SRV"),
            5 => ('t', "structured SRV"),
            6 => ('u', "typed UAV"),
            7 => ('u', "raw UAV"),
            8 => ('u', "structured UAV"),
            9 => ('u', "structured UAV with a counter"),
            _ => ('?', "resource of unknown type"),
        };
        write!(f, "{what} {class}{}", self.lower)?;
        if self.upper != self.lower {
            write!(f, "..{}", self.upper)?;
        }
        write!(f, " space{}", self.space)
    }
}

/// A usable file of the folder.
struct File {
    path: PathBuf,
    /// The container, its digest set if the file's did not match.
    bytes: Vec<u8>,
    /// Whether the file's digest was wrong (zero: compiled without
    /// validation) and was set.
    digest_set: bool,
    bindings: Vec<Binding>,
    /// The structure views its `.views` file declares (none without one).
    views: Vec<View>,
    /// Its `.views` file has a `heap` line: it picks structures from the view heap.
    heap: bool,
    /// Its `.interface` file, for a program that does not translate.
    interface: Option<Interface>,
}

/// The usable files of the folder, or why the folder was not read.
static FOLDER: OnceLock<Result<HashMap<(String, &'static str), File>, String>> = OnceLock::new();

/// Programs replaced; files refused (when the folder was read, or at a
/// program's first use); files whose program does not translate.
static REPLACED: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static UNTRANSLATED: AtomicU64 = AtomicU64::new(0);
/// Programs replaced without a translation (an interface from the layout and the file).
static WITHOUT: AtomicU64 = AtomicU64::new(0);

/// The programs whose replacement in use picks structures from the view heap, by hash.
static HEAP: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// What `<hash>.<stage>.interface` declares, one per line (`#` begins a comment):
/// - `user <index> group-base`: user-data dword `index` is the number of the first thread
///   group in x (`USER_GROUP_BASE`), which a dispatch in parts sets;
/// - `strides`: the root SRV `t<SLOT_STRIDES> space1`, the stride table of the view heap's
///   buffer views, which also has those views made ready for the dispatch;
/// - `sampler <n> <w0> <w1> <w2> <w3> [compare]`: the immediate sampler `s<n> space0`, the
///   console's four sampler words in hex (a comparison sampler with `compare`), `n` from 0
///   without gaps.
///
/// The rest of the interface is the console layout's (see [`without_translation`]).
#[derive(Debug, Clone, Default)]
struct Interface {
    group_base: Option<u32>,
    strides: bool,
    samplers: Vec<([u32; 4], bool)>,
}

/// The usable file for program `hash` of `stage`.
fn file(hash: &str, stage: &str) -> Option<&'static File> {
    let stage = STAGES.iter().find(|s| s.0 == stage)?.0;
    let file = files().get(&(hash.to_owned(), stage))?;
    // The replacements' code holds the numbers of a heap of 1,000,000 views.
    if !crate::descriptor::host::larp_heap() {
        return None;
    }
    // For finding which replacement a fault comes with:
    // `VICTORY_SHADER_REPLACE_ONLY=<hash,..>` uses those alone,
    // `VICTORY_SHADER_REPLACE_NOT=<hash,..>` all but those.
    static PICK: OnceLock<[Option<Vec<String>>; 2]> = OnceLock::new();
    let [only, not] = PICK.get_or_init(|| {
        ["VICTORY_SHADER_REPLACE_ONLY", "VICTORY_SHADER_REPLACE_NOT"]
            .map(|name| std::env::var(name).ok().map(|v| v.split(',').map(|h| h.trim().to_owned()).collect()))
    });
    let named = |list: &Vec<String>| list.iter().any(|h| !h.is_empty() && hash.starts_with(h.as_str()));
    if only.as_ref().is_some_and(|l| !named(l)) || not.as_ref().is_some_and(named) {
        return None;
    }
    let file = if UNOPTIMIZED.contains(&hash) && !only.as_ref().is_some_and(named) { unoptimized(file)? } else { file };
    // One that traces structures only where the host builds them
    // (`crate::rt`). (One that reads the hit triangle's positions is told
    // there are none: `crate::rt::positions`.)
    let traces = !file.views.is_empty() || file.heap;
    (!traces || crate::rt::on()).then_some(file)
}

/// Replacements this card's driver takes only compiled without
/// optimization: the one for the tiled sun shadow cascades. With its
/// optimized container the driver's compiler never came to an end of the
/// pipeline while the process's memory grew by gigabytes a second (runs sr0
/// to sr8, rt11 to rt14: the PC went down after rt13). Larp knows it of
/// these cards and compiles the file with `-Od` into `nvidia-od` beside the
/// others (larp 56d48d4; the kit's `mksr.sh` does the same): that container
/// is used ([`unoptimized`]), and without one the program is left to its
/// translation. `VICTORY_SHADER_REPLACE_ONLY` naming it takes the folder's
/// own all the same.
const UNOPTIMIZED: [&str; 1] = ["191ecaed66eea3b1"];

/// The container of `file` compiled without optimization
/// (`nvidia-od\<file>` in the replacements' folder), with the file's views
/// and interface; `None` without one or where it is no usable container.
fn unoptimized(file: &'static File) -> Option<&'static File> {
    static MADE: std::sync::Mutex<Option<HashMap<PathBuf, Option<&'static File>>>> = std::sync::Mutex::new(None);
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    *made.get_or_insert_with(HashMap::new).entry(file.path.clone()).or_insert_with(|| {
        let path = file.path.parent()?.join("nvidia-od").join(file.path.file_name()?);
        if !path.is_file() {
            tracing::info!(file = %file.path.display(), "shader replacement left out: this card's driver takes it only compiled without optimization, and the folder has no nvidia-od container of it");
            return None;
        }
        match load(&path) {
            Ok((_, mut variant)) => {
                variant.views.clone_from(&file.views);
                variant.interface.clone_from(&file.interface);
                variant.heap = file.heap;
                Some(&*Box::leak(Box::new(variant)))
            }
            Err(why) => {
                tracing::warn!(file = %path.display(), "shader replacement compiled without optimization refused: {why}");
                None
            }
        }
    })
}

/// Whether program `hash` of `stage` has a usable replacement.
pub fn has(hash: &str, stage: &str) -> bool {
    file(hash, stage).is_some()
}

/// The root UAVs a replacement that declares positions binds, as larp's
/// `rt` names them: the instance array of the top level at `t<248+k>`, and
/// the pool of the triangles' positions.
const SLOT_INSTANCES: u8 = 248;
const SLOT_POOL: u8 = 254;

/// `RootType::Other` codes of ours for the user-data dwords larp's
/// translations ask the host for whose larp codes mean something else in
/// ours (`victory_shader::emit::USER_ROOT_ADDRESS` is 0x104 and 0x105,
/// `USER_DISPATCH_THREADS_X` 0x106, `USER_TABLE_CBV` 0x107,
/// `USER_TABLE_KEPT` 0x108): the first thread group in x of this part of a
/// dispatch (larp's `USER_GROUP_BASE`, 0x104), and the four dwords nothing
/// reads that name the structure views (larp's `USER_RTAS + k`, 0x105 to
/// 0x108).
pub const USER_GROUP_BASE_OURS: u32 = 0x10a;
pub const USER_RTAS_OURS: u32 = 0x110;

/// The registers in space 1 the host binds for a program under larp's
/// contract: the table lists, the shifts, and the first structure.
pub const TABLES: u8 = SLOT_TABLES;
pub const SHIFTS: u8 = SLOT_SHIFTS;
pub const RTAS: u8 = SLOT_RTAS;

/// The usable files: the folder is read at the first ask. None without a
/// folder, or with one that cannot be read (said once).
fn files() -> &'static HashMap<(String, &'static str), File> {
    static NONE: OnceLock<HashMap<(String, &'static str), File>> = OnceLock::new();
    let read = FOLDER.get_or_init(|| {
        let read = folder().and_then(|dir| read(&dir));
        if let Err(why) = &read {
            tracing::info!("shader replacements: none ({why})");
        }
        read
    });
    read.as_ref().unwrap_or_else(|_| NONE.get_or_init(HashMap::new))
}

/// The replacements' folder: `LARP_SHADER_REPLACE` when set, else the
/// first that exists of `<executable's folder>\shader-replace` and
/// `<executable's folder>\..\..\shader-replace`.
fn folder() -> Result<PathBuf, String> {
    if let Some(dir) = std::env::var_os("VICTORY_SHADER_REPLACE") {
        if dir == "0" {
            return Err("VICTORY_SHADER_REPLACE=0".to_owned());
        }
        return Ok(PathBuf::from(dir));
    }
    let exe = std::env::current_exe()
        .map_err(|e| format!("no replacement shaders: the executable's folder is not known ({e})"))?;
    let at = exe.parent().unwrap_or(Path::new("."));
    // (And in the repository's folder, where `Get-RayTracing-Shaders.cmd`
    // makes them: the first folder above the executable with the root's
    // mark.)
    let root = at.ancestors().find(|d| d.join(".victory-root").is_file());
    let looked: Vec<PathBuf> =
        [Some(at), at.parent().and_then(Path::parent), root].into_iter().flatten().map(|d| d.join("shader-replace")).collect();
    looked.iter().find(|d| d.is_dir()).cloned().ok_or_else(|| {
        let looked: Vec<String> = looked.iter().map(|d| d.display().to_string()).collect();
        format!(
            "no replacement shaders: none of these folders exists: {} (VICTORY_SHADER_REPLACE=<folder> names another)",
            looked.join(", ")
        )
    })
}

fn read(dir: &Path) -> Result<HashMap<(String, &'static str), File>, String> {
    let mut files = HashMap::new();
    let mut refused = 0u64;
    let entries = std::fs::read_dir(dir)
        .map_err(|e| format!("the replacement shaders' folder {} cannot be read: {e}", dir.display()))?;
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).filter(|p| p.is_file()).collect();
    paths.sort();
    let (declarations, paths): (Vec<PathBuf>, Vec<PathBuf>) =
        paths.into_iter().partition(|p| p.extension().is_some_and(|e| e == "views"));
    let (interfaces, paths): (Vec<PathBuf>, Vec<PathBuf>) =
        paths.into_iter().partition(|p| p.extension().is_some_and(|e| e == "interface"));
    for path in paths {
        match load(&path) {
            Ok((key, file)) => {
                files.insert(key, file);
            }
            Err(why) => {
                refused += 1;
                tracing::warn!(file = %path.display(), "shader replacement refused: {why}; the translation is used");
            }
        }
    }
    for path in declarations {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        let declared = key(name, ".views").ok_or_else(|| {
            "not named <16 lower-case hex digits>.<vertex|pixel|compute|mesh>.views".to_owned()
        });
        let declared = declared.and_then(|(hash, stage, _)| {
            let key = (hash, stage);
            if !files.contains_key(&key) {
                return Err(format!(
                    "a declaration of structure views with no usable {}.{}.dxil beside it",
                    key.0, key.1
                ));
            }
            let views = views(&path);
            match views {
                Ok((views, heap)) => {
                    let file = files.get_mut(&key).expect("checked above");
                    file.views = views;
                    file.heap = heap;
                    Ok(())
                }
                Err(why) => {
                    // The container was written to trace these views: without them it is not used.
                    let name = files.remove(&key).map(|f| f.path.display().to_string()).unwrap_or_default();
                    Err(format!("{why}; the replacement {name} beside it is not used"))
                }
            }
        });
        if let Err(why) = declared {
            refused += 1;
            tracing::warn!(file = %path.display(), "shader replacement refused: {why}; the translation is used");
        }
    }
    for path in interfaces {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        let declared = key(name, ".interface")
            .ok_or_else(|| "not named <16 lower-case hex digits>.<vertex|pixel|compute|mesh>.interface".to_owned())
            .and_then(|(hash, stage, _)| {
                let key = (hash, stage);
                if !files.contains_key(&key) {
                    return Err(format!("an interface with no usable {}.{}.dxil beside it", key.0, key.1));
                }
                let interface = read_interface(&path)?;
                files.get_mut(&key).expect("checked above").interface = Some(interface);
                Ok(())
            });
        if let Err(why) = declared {
            refused += 1;
            tracing::warn!(file = %path.display(), "shader replacement interface refused: {why}");
        }
    }
    REFUSED.fetch_add(refused, Relaxed);
    tracing::info!(
        folder = %dir.display(),
        usable = files.len(),
        with_structure_views = files.values().filter(|f| !f.views.is_empty()).count(),
        with_interface = files.values().filter(|f| f.interface.is_some()).count(),
        refused,
        "shader replacements: folder read"
    );
    Ok(files)
}

/// The (hash, stage name, stage) a file of the folder is for, by its name:
/// `<16 lower-case hex digits>.<stage><suffix>`.
fn key(name: &str, suffix: &str) -> Option<(String, &'static str, ShaderKind)> {
    name.strip_suffix(suffix)
        .and_then(|stem| stem.split_once('.'))
        .filter(|(hash, _)| hash.len() == 16 && hash.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
        .and_then(|(hash, stage)| STAGES.iter().find(|s| s.0 == stage).map(|s| (hash.to_owned(), s.0, s.1)))
}

/// The structure views a `.views` file declares: one per line, `<k> <root
/// parameter> <dword>` (decimal; `#` begins a comment), `k` below
/// `RTAS_VIEWS` and each at most once, the dword a multiple of 8 (a view
/// descriptor is 32 bytes), optionally followed by the word `positions`
/// ([`View`]); and a line `heap` for a replacement that also picks
/// structures from the view heap. Whether it has that line.
fn views(path: &Path) -> Result<(Vec<View>, bool), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("unreadable: {e}"))?;
    let mut views: Vec<View> = Vec::new();
    let mut heap = false;
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or_default().trim();
        if line.is_empty() {
            continue;
        }
        if line == "heap" {
            heap = true;
            continue;
        }
        let bad =
            |what: &str| format!("line {}: {what} (a line is `<k> <root parameter> <dword>` [positions])", n + 1);
        let mut words: Vec<&str> = line.split_whitespace().collect();
        let positions = words.len() == 4 && words[3] == "positions";
        if positions {
            words.pop();
        }
        let words: Vec<u32> = words
            .into_iter()
            .map(str::parse)
            .collect::<Result<_, _>>()
            .map_err(|_| bad("not three decimal numbers"))?;
        let &[k, slot, dword] = words.as_slice() else {
            return Err(bad("not three numbers"));
        };
        if k >= u32::from(RTAS_VIEWS) {
            return Err(bad(&format!("structure view {k}: there are {RTAS_VIEWS} (t{SLOT_RTAS}..)")));
        }
        let slot = u8::try_from(slot).map_err(|_| bad(&format!("root parameter {slot}")))?;
        if dword % 8 != 0 {
            return Err(bad(&format!("dword {dword} is not the start of a descriptor (a multiple of 8)")));
        }
        if views.iter().any(|v| u32::from(v.k) == k) {
            return Err(bad(&format!("structure view {k} declared twice")));
        }
        views.push(View { k: k as u8, slot, dword, positions });
    }
    if views.is_empty() {
        return Err("it declares no structure view".to_owned());
    }
    Ok((views, heap))
}

/// What an `.interface` file declares ([`Interface`]).
fn read_interface(path: &Path) -> Result<Interface, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("unreadable: {e}"))?;
    let mut f = Interface::default();
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or_default().trim();
        if line.is_empty() {
            continue;
        }
        let bad = |what: &str| format!("line {}: {what}", n + 1);
        let words: Vec<&str> = line.split_whitespace().collect();
        match words.as_slice() {
            ["user", index, "group-base"] => {
                let index = index.parse().map_err(|_| bad("not a decimal user-data dword"))?;
                if f.group_base.replace(index).is_some() {
                    return Err(bad("the group base declared twice"));
                }
            }
            ["strides"] => f.strides = true,
            ["sampler", at, w @ ..] if (4..=5).contains(&w.len()) => {
                let at: usize = at.parse().map_err(|_| bad("not a decimal sampler number"))?;
                if at != f.samplers.len() {
                    return Err(bad(&format!("sampler {at} where s{} comes next", f.samplers.len())));
                }
                let compare = match w.get(4) {
                    None => false,
                    Some(&"compare") => true,
                    Some(_) => return Err(bad("the word after the sampler's four is not `compare`")),
                };
                let mut words = [0u32; 4];
                for (k, word) in w[..4].iter().enumerate() {
                    words[k] = u32::from_str_radix(word.trim_start_matches("0x"), 16)
                        .map_err(|_| bad("a sampler word that is not hex"))?;
                }
                f.samplers.push((words, compare));
            }
            _ => {
                return Err(bad(
                    "not `user <index> group-base`, `strides` or `sampler <n> <four hex words> [compare]`",
                ));
            }
        }
    }
    Ok(f)
}

/// A file of the folder: its key (hash, stage) and contents, or why it is
/// refused.
fn load(path: &Path) -> Result<((String, &'static str), File), String> {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    let Some((hash, stage, kind)) = key(name, ".dxil") else {
        return Err(
            "not named <16 lower-case hex digits>.<vertex|pixel|compute|mesh>.dxil (or .views, a declaration)".to_owned()
        );
    };
    let mut bytes = std::fs::read(path).map_err(|e| format!("unreadable: {e}"))?;
    let c = Container::parse(&bytes).map_err(|e| format!("its container does not parse ({e})"))?;
    if c.size != bytes.len() {
        return Err(format!("{} bytes, its container {}", bytes.len(), c.size));
    }
    let part = c.part(FourCC::DXIL).ok_or("a container without a DXIL part")?;
    let program = DxilProgram::parse(part.data).map_err(|e| format!("its DXIL part does not parse: {e}"))?;
    if program.kind != kind {
        return Err(format!("a {:?} program, named {stage}", program.kind));
    }
    if c.part(FourCC::RTS0).is_some() {
        return Err("it has a root signature of its own (RTS0); the host's is made from the translation".to_owned());
    }
    let bindings = bindings(&c)?;
    let digest = larp_shader::emit::container_digest(&bytes);
    let digest_set = bytes[4..20] != digest;
    if digest_set {
        bytes[4..20].copy_from_slice(&digest);
    }
    let file = File {
        path: path.to_owned(),
        bytes,
        digest_set,
        bindings,
        views: Vec::new(),
        heap: false,
        interface: None,
    };
    Ok(((hash, stage), file))
}

/// The resources a container binds by register (`PSV0`: the runtime
/// info's size and the info, the resource count, the record size, the
/// records, each starting type, space, lower and upper register, from
/// version 1 (24-byte records) then the resource kind and flags).
fn bindings(c: &Container) -> Result<Vec<Binding>, String> {
    let psv = c.part(FourCC::PSV0).ok_or("no PSV0 part: its bindings cannot be checked")?.data;
    let word = |at: usize| {
        psv.get(at..at + 4)
            .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")))
            .ok_or_else(|| "a PSV0 part cut short".to_owned())
    };
    let info = word(0)? as usize;
    let count = word(4 + info)? as usize;
    if count == 0 {
        return Ok(Vec::new());
    }
    let stride = word(8 + info)? as usize;
    if stride < 16 {
        return Err(format!("PSV0 resource records of {stride} bytes"));
    }
    (0..count)
        .map(|i| {
            let at = 12 + info + i * stride;
            Ok(Binding {
                kind: word(at)?,
                space: word(at + 4)?,
                lower: word(at + 8)?,
                upper: word(at + 12)?,
                structure: stride >= 24 && word(at + 16)? == KIND_STRUCTURE,
            })
        })
        .collect()
}

/// Whether the host's root signature declares register `register` of
/// binding `b`'s kind for a stage translated as `host`
/// (`pipeline::host::HostPipeline::new`): user data as root constants at
/// `b0 space0`, root views at `b/t/u<root parameter> space1` (SRVs and UAVs
/// are raw views or, the layer's own, root descriptors), immediate samplers
/// at `s<n> space0`. A structure binds only at a host structure's slot
/// (`t<SLOT_RTAS + k>`), and nothing else does.
fn declared(host: &HostShader, b: &Binding, register: u32) -> bool {
    let root = |slots: &[u8]| b.space == ROOT_CBV_SPACE && u8::try_from(register).is_ok_and(|r| slots.contains(&r));
    match b.kind {
        2 => {
            (b.space == USER_DATA_SPACE && register == 0 && host.user_data_dwords() > 0) || root(&host.root_cbvs)
        }
        4 => root(&host.root_srvs) && u8::try_from(register).is_ok_and(is_rtas_slot) == b.structure,
        7 => root(&host.root_uavs),
        1 => b.space == SAMPLER_SPACE && (register as usize) < host.static_samplers.len(),
        _ => false,
    }
}

/// What the host declares for a stage translated as `host`, for the log.
fn interface(host: &HostShader) -> String {
    let slots = |s: &[u8]| s.iter().map(u8::to_string).collect::<Vec<_>>().join(",");
    let user = host
        .user_data
        .iter()
        .map(|u| format!("{}:{}/{:?}/{}", u.index, u.slot, u.root, u.dword))
        .collect::<Vec<_>>()
        .join(" ");
    let (structures, raw): (Vec<u8>, Vec<u8>) = host.root_srvs.iter().partition(|&&s| is_rtas_slot(s));
    format!(
        "user data b0 space0 {} dwords [dword:root parameter/type/dword {user}]; root CBVs b space1 [{}]; raw SRVs t \
         space1 [{}]; structures t space1 [{}]; raw UAVs u space1 [{}]; immediate samplers s0..s{} space0",
        host.user_data_dwords(),
        slots(&host.root_cbvs),
        slots(&raw),
        slots(&structures),
        slots(&host.root_uavs),
        host.static_samplers.len() as i64 - 1,
    )
}

/// The declared structure views, for the log: `t<slot>=<root parameter>/<dword>`, and
/// `+positions` for one declared with them.
fn views_text(views: &[View]) -> String {
    if views.is_empty() {
        return "none declared".to_owned();
    }
    let positions = |v: &View| {
        if v.positions {
            format!("+positions(u{},u{})", SLOT_INSTANCES + v.k, SLOT_POOL)
        } else {
            String::new()
        }
    };
    views
        .iter()
        .map(|v| format!("t{}={}/{}{}", SLOT_RTAS + v.k, v.slot, v.dword, positions(v)))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Whether a container binds the positions' pool (`u<SLOT_POOL> space1`).
fn reads_positions(file: &File) -> bool {
    file.bindings.iter().any(|b| {
        b.kind == 7 && b.space == ROOT_CBV_SPACE && (b.lower..=b.upper).contains(&u32::from(SLOT_POOL))
    })
}

/// vkd3d-proton's hash of a shader (`vkd3d_shader_hash`, FNV-1 over the
/// bytes): the name of its dumps (`VKD3D_SHADER_DUMP_PATH`).
fn fnv1(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| h.wrapping_mul(0x0000_0100_0000_01b3) ^ u64::from(b))
}

/// `host` with the structure views `views` declared as the translation of a
/// substituted walk declares them (`emit::sites`): root SRV `SLOT_RTAS + k`,
/// and a user-data dword of kind `USER_RTAS + k` naming the view's table and
/// dword, at the first dword after the translation's last (so the root
/// constants, `user_data_dwords`, cover it). A view the translation already
/// declares must be declared at the same place; why not otherwise.
fn with_views(host: &HostShader, views: &[View]) -> Result<HostShader, String> {
    let mut with = host.clone();
    for v in views {
        let root = RootType::Other(USER_RTAS + u32::from(v.k));
        if let Some(u) = host.user_data.iter().find(|u| u.root == root) {
            if (u.slot, u.dword) != (v.slot, v.dword) {
                return Err(format!(
                    "it declares structure view {} at root parameter {} dword {}, the translation at root parameter {} \
                     dword {}",
                    v.k, v.slot, v.dword, u.slot, u.dword
                ));
            }
        } else {
            let index = with.user_data.iter().map(|u| u.index + 1).max().unwrap_or(0);
            with.user_data.push(UserData { index, slot: v.slot, root, dword: v.dword });
        }
        let slot = SLOT_RTAS + v.k;
        if !with.root_srvs.contains(&slot) {
            with.root_srvs.push(slot);
        }
        if v.positions {
            for slot in [SLOT_INSTANCES + v.k, SLOT_POOL, SLOT_RT_COUNTS] {
                if !with.root_uavs.contains(&slot) {
                    with.root_uavs.push(slot);
                }
            }
        }
    }
    Ok(with)
}

/// Puts the replacement for program `hash` of `stage`, if the folder has a
/// usable one, in place of `host`'s code, with the structure views it
/// declares added to the interface. The file's path when it did.
pub fn apply(hash: &str, stage: &str, host: &mut HostShader) -> Option<&'static Path> {
    let file = file(hash, stage)?;
    let with = match with_views(host, &file.views) {
        Ok(with) => with,
        Err(why) => {
            REFUSED.fetch_add(1, Relaxed);
            tracing::warn!(
                hash,
                stage,
                file = %file.path.display(),
                "shader replacement refused: {why}; the translation is used"
            );
            return None;
        }
    };
    let undeclared = file.bindings.iter().find_map(|b| {
        let unbounded = b.upper < b.lower || b.upper - b.lower >= 256;
        (unbounded || (b.lower..=b.upper).any(|r| !declared(&with, b, r))).then_some(b)
    });
    if let Some(b) = undeclared {
        REFUSED.fetch_add(1, Relaxed);
        tracing::warn!(
            hash,
            stage,
            file = %file.path.display(),
            "shader replacement refused: it binds {b}, which the host does not declare for this program (it \
             declares: {}); the translation is used",
            interface(&with)
        );
        return None;
    }
    *host = with;
    host.dxil = file.bytes.clone();
    // The replacement's own code says how it reads its views: no place is
    // shown an unsigned twin for it (larp's `halves`).
    host.half_views.clear();
    host.half_accesses = 0;
    // And it takes every entry of its tables as a view's slot alone: none
    // is named by its bytes' place for it
    // (`larp_shader::emit::BYTES_IN_HEAP`).
    host.slot_views = host
        .user_data
        .iter()
        .filter(|u| u.root == RootType::Table)
        .map(|u| (u.slot, larp_shader::emit::EVERY_ENTRY))
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    // (nor are the translation's meetings its)
    host.lds_meetings = [0; 2];
    REPLACED.fetch_add(1, Relaxed);
    if file.heap {
        let mut heap = HEAP.lock().unwrap_or_else(|e| e.into_inner());
        if !heap.iter().any(|h| h == hash) {
            heap.push(hash.to_owned());
        }
    }
    tracing::info!(
        hash,
        stage,
        file = %file.path.display(),
        size = file.bytes.len(),
        blake3 = %&blake3::hash(&file.bytes).to_hex()[..16],
        vkd3d_hash = format_args!("{:016x}", fnv1(&file.bytes)),
        digest = if file.digest_set { "set (the file's did not match)" } else { "kept" },
        structure_views = %views_text(&file.views),
        heap_structures = file.heap,
        positions = if reads_positions(file) { "read" } else { "not read" },
        interface = %interface(host),
        "shader replaced"
    );
    Some(&file.path)
}

/// Program `hash` of `stage` does not translate: said if the folder has a
/// replacement for it, which then is not used.
pub fn untranslated(hash: &str, stage: &str) {
    let Some(file) = file(hash, stage) else {
        return;
    };
    if file.interface.is_some() {
        // Its interface from the layout was refused: said there.
        return;
    }
    UNTRANSLATED.fetch_add(1, Relaxed);
    tracing::warn!(
        hash,
        stage,
        file = %file.path.display(),
        "shader replacement not used: the program does not translate, and its binding interface comes from the \
         translation"
    );
}

/// For program `hash` of `stage`, which does not translate, the interface
/// its replacement's `.interface` file asks for, if the folder has both: what
/// [`apply`] then puts the replacement in. Made from the console layout
/// `native`, as the translation binds the same parameters:
/// - user data for each `Constants` and `Table` parameter: dword `d` of the
///   parameter at index `user_data + d` (a parameter's ranges share it);
/// - the table lists `t<SLOT_TABLES>` when a table holds views;
/// - root descriptors (`Descriptor` parameters) as root views `b`, `t` or
///   `u<root parameter> space1` by the kind the used-resource list gives (a
///   root UAV gets no bias dword: the replacement reads it from its start);
/// - what the file adds ([`Interface`]).
///
/// A program with a spilled user-data table is refused (its parameters'
/// dwords are not where the layout says), as is a layout parameter of another
/// kind.
pub fn without_translation(hash: &str, stage: &str, native: &NativeProgram) -> Option<HostShader> {
    let file = file(hash, stage)?;
    let f = file.interface.as_ref()?;
    let refuse = |why: String| {
        REFUSED.fetch_add(1, Relaxed);
        tracing::warn!(hash, stage, file = %file.path.display(), "shader replacement refused: {why}");
        None
    };
    if larp_shader::spill::is_spilled(native) {
        return refuse("the program does not translate and has a spilled user-data table".to_owned());
    }
    let mut host = HostShader {
        stage: native.stage,
        dxil: Vec::new(),
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0; 2],
        constant_reads: Vec::new(),
        slot_views: Vec::new(),
    };
    for p in &native.layout {
        match p.root {
            RootType::Constants | RootType::Table => {
                for dword in 0..p.sgprs.max(1) {
                    let index = u32::from(p.user_data) + dword;
                    if !host.user_data.iter().any(|u| u.index == index) {
                        host.user_data.push(UserData { index, slot: p.slot, root: p.root, dword });
                    }
                }
            }
            RootType::Descriptor => {
                let kinds: Vec<ResourceType> =
                    native.used.iter().filter(|u| u.slot == p.slot && u.root == p.root).map(|u| u.kind).collect();
                let list = match kinds.first() {
                    Some(ResourceType::Cbv) => &mut host.root_cbvs,
                    Some(ResourceType::Srv) => &mut host.root_srvs,
                    Some(ResourceType::Uav) => &mut host.root_uavs,
                    _ => return refuse(format!("root descriptor parameter {} is read as {kinds:?}", p.slot)),
                };
                if !list.contains(&p.slot) {
                    list.push(p.slot);
                }
            }
            RootType::ImmediateSampler | RootType::ResourceHeap | RootType::SamplerHeap => {}
            RootType::Other(n) => return refuse(format!("a layout parameter of kind {n}")),
        }
    }
    let views_in_tables =
        native.used.iter().any(|u| u.root == RootType::Table && !matches!(u.kind, ResourceType::Sampler));
    if views_in_tables {
        host.root_srvs.push(SLOT_TABLES);
    }
    if f.strides {
        host.root_srvs.push(SLOT_STRIDES);
    }
    // The bytes each raw buffer view of the heap begins early by, as the
    // translation binds them for a program that reads views from tables or
    // the heap.
    if views_in_tables || f.strides {
        host.root_srvs.push(SLOT_SHIFTS);
    }
    if let Some(index) = f.group_base {
        if host.user_data.iter().any(|u| u.index == index) {
            return refuse(format!("user-data dword {index} is the layout's and the group base's"));
        }
        host.user_data.push(UserData { index, slot: 0, root: RootType::Other(USER_GROUP_BASE), dword: 0 });
    }
    for &(words, compare) in &f.samplers {
        let mut s = StaticSampler::from_words(words);
        if compare {
            s.filter |= 0x80;
        }
        host.samplers.push(words);
        host.static_samplers.push(s);
    }
    host.user_data.sort_by_key(|u| u.index);
    WITHOUT.fetch_add(1, Relaxed);
    tracing::debug!(
        hash,
        stage,
        file = %file.path.display(),
        interface = %interface(&host),
        "shader replacement: the program does not translate, the replacement's interface is made from the console \
         layout and its .interface file"
    );
    Some(host)
}

/// Whether the replacement in use for program `hash` picks structures from
/// the view heap (its `.views` file's `heap` line).
pub fn heap_structures(hash: &str) -> bool {
    HEAP.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|h| h == hash)
}

/// Programs replaced, files refused and files for programs that do not
/// translate (and have no interface of their own), since the start.
pub fn counts() -> [u64; 3] {
    [REPLACED.load(Relaxed), REFUSED.load(Relaxed), UNTRANSLATED.load(Relaxed)]
}

/// A program's interface as larp's translator gives it, with its replacement
/// in place, turned into ours: the same fields but the user-data kinds whose
/// numbers mean something else in ours ([`USER_GROUP_BASE_OURS`],
/// [`USER_RTAS_OURS`]); what larp's has more (the views read in halves, the
/// meetings, the constant reads, the slots taken as views alone) says how
/// larp's host serves its own translation, and a replacement has none of it
/// ([`apply`]).
pub fn to_ours(l: HostShader) -> victory_shader::emit::HostShader {
    use victory_shader::RootType as Ours;
    let stage = match l.stage {
        HwStage::Ls => victory_shader::HwStage::Ls,
        HwStage::Hs => victory_shader::HwStage::Hs,
        HwStage::Es => victory_shader::HwStage::Es,
        HwStage::Gs => victory_shader::HwStage::Gs,
        HwStage::Vs => victory_shader::HwStage::Vs,
        HwStage::Ps => victory_shader::HwStage::Ps,
        HwStage::Ms => victory_shader::HwStage::Ms,
        HwStage::Cs => victory_shader::HwStage::Cs,
    };
    let root = |r: RootType| match r {
        RootType::Constants => Ours::Constants,
        RootType::Descriptor => Ours::Descriptor,
        RootType::Table => Ours::Table,
        RootType::ImmediateSampler => Ours::ImmediateSampler,
        RootType::ResourceHeap => Ours::ResourceHeap,
        RootType::SamplerHeap => Ours::SamplerHeap,
        RootType::Other(n) if n == USER_GROUP_BASE => Ours::Other(USER_GROUP_BASE_OURS),
        RootType::Other(n) if (USER_RTAS..USER_RTAS + u32::from(RTAS_VIEWS)).contains(&n) => {
            Ours::Other(USER_RTAS_OURS + (n - USER_RTAS))
        }
        RootType::Other(n) => Ours::Other(n),
    };
    victory_shader::emit::HostShader {
        stage,
        dxil: l.dxil,
        user_data: l
            .user_data
            .iter()
            .map(|u| victory_shader::emit::UserData { index: u.index, slot: u.slot, root: root(u.root), dword: u.dword })
            .collect(),
        samplers: l.samplers,
        static_samplers: l
            .static_samplers
            .iter()
            .map(|s| victory_shader::emit::StaticSampler {
                filter: s.filter,
                address: s.address,
                mip_lod_bias: s.mip_lod_bias,
                max_anisotropy: s.max_anisotropy,
                comparison: s.comparison,
                border: s.border,
                min_lod: s.min_lod,
                max_lod: s.max_lod,
            })
            .collect(),
        root_cbvs: l.root_cbvs,
        root_srvs: l.root_srvs,
        root_uavs: l.root_uavs,
        root_indexed_views: l
            .root_indexed_views
            .iter()
            .map(|v| victory_shader::resource::RootIndexedView {
                table_slot: v.table_slot,
                constant_slot: v.constant_slot,
                constant_dword: v.constant_dword,
                byte_offset: v.byte_offset,
                shift: v.shift,
            })
            .collect(),
    }
}

/// Program `hash` of `stage` (the console container `container`) under
/// larp's contract, if the folder has a usable replacement for it: larp's
/// translation of it for the interface (or, for a program that does not
/// translate, the interface its `.interface` file and the console layout
/// give), the replacement's code in its place, as ours. `None` without a
/// replacement, or where it is refused (said why): our own translation is
/// used then.
pub fn replaced(hash: &str, stage: &str, container: &[u8]) -> Option<victory_shader::emit::HostShader> {
    let file = file(hash, stage);
    if file.is_none() && !larp_translates(hash, stage) {
        return None;
    }
    // Kept on disk: larp's translator takes a minute and more over each of
    // the title's largest compute programs (ten of 60 to 79 KB at the
    // world's start), and the pipeline workers stood on them at every
    // start. The key: the translator and its settings, the rules by hash
    // that apply to the program, and the replacement's file.
    let mut key = blake3::Hasher::new();
    key.update(translator());
    key.update(&larp_shader::emit::rules_for(container));
    if let Some(f) = file {
        key.update(blake3::hash(&f.bytes).as_bytes());
        key.update(format!("{:?}{:?}{}", f.views, f.interface, f.heap).as_bytes());
    }
    let made = crate::shader_cache::host_shader_by(key.finalize().as_bytes(), container, |c| made(hash, stage, c, file.is_some()));
    // (No code: a program left to our translator.)
    made.ok().filter(|h| !h.dxil.is_empty())
}

/// What identifies larp's translator as this build runs it: its sources,
/// its settings (as larp's own cache keys them, `larp-gpu`
/// `shader_cache.rs`) and this file.
fn translator() -> &'static [u8; 32] {
    static BUILD: OnceLock<[u8; 32]> = OnceLock::new();
    BUILD.get_or_init(|| {
        let mut hash = blake3::Hasher::new();
        for source in larp_shader::sources().iter().copied().chain([include_str!("shader_replace.rs")]) {
            hash.update(&(source.len() as u64).to_le_bytes());
            hash.update(source.as_bytes());
        }
        crate::descriptor::host::probe_view_limit();
        hash.update(&larp_shader::emit::loop_limit().to_le_bytes());
        hash.update(&larp_shader::emit::view_heap_limit().to_le_bytes());
        hash.update(&larp_shader::emit::view_title_limit().to_le_bytes());
        hash.update(&[u8::from(larp_shader::emit::host_uses_wave32())]);
        for name in larp_shader::SWITCHES {
            hash.update(name.as_bytes());
            hash.update(b"=");
            if let Some(value) = std::env::var_os(name) {
                hash.update(value.as_encoded_bytes());
            }
            hash.update(&[0]);
        }
        hash.update(&larp_shader::emit::shader_opt().to_le_bytes());
        *hash.finalize().as_bytes()
    })
}

/// [`replaced`], made: larp's translation of `container` as ours, with the
/// replacement's code in its place where there is a `file`. A translation
/// without code stands for a program left to our translator.
fn made(hash: &str, stage: &str, container: &[u8], file: bool) -> Result<victory_shader::emit::HostShader, String> {
    let mut host = match larp_shader::emit::translate(container) {
        Ok(host) => host,
        // (One without a replacement: ours translates it.)
        Err(e) if !file => {
            LARP_COMPUTE[1].fetch_add(1, Relaxed);
            tracing::info!(hash, stage, error = %e, "larp's translator does not translate the program: ours does");
            return Err(e.to_string());
        }
        Err(e) => {
            let native = Container::parse(container)
                .ok()
                .and_then(|c| c.part(FourCC::DXIL).map(|p| p.data.to_vec()))
                .and_then(|part| larp_shader::native_programs(&part).ok())
                .and_then(|programs| {
                    programs.into_iter().find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs))
                });
            match native.and_then(|n| without_translation(hash, stage, &n)) {
                Some(host) => host,
                None => {
                    tracing::warn!(hash, stage, error = %e, "shader replacement not used: larp's translator does not translate the program");
                    untranslated(hash, stage);
                    return Err(e.to_string());
                }
            }
        }
    };
    if file {
        if apply(hash, stage, &mut host).is_none() {
            return Err("the replacement is refused".to_owned());
        }
    } else {
        // What the host does not give a program of larp's translation: a
        // 16-bit view shown as its unsigned twin (`half_views`), and title
        // memory by address in larp's form (our directory marks pages).
        let memory = host.root_srvs.contains(&larp_shader::emit::SLOT_MEMORY) || host.root_uavs.contains(&larp_shader::emit::SLOT_FAULTS);
        let structures = host.root_srvs.iter().any(|&s| is_rtas_slot(s));
        if !host.half_views.is_empty() || memory || structures {
            LARP_COMPUTE[2].fetch_add(1, Relaxed);
            tracing::info!(hash, stage, halves = host.half_views.len(), memory, structures, "a program of larp's translation the host does not serve: ours translates it");
            let mut none = to_ours(host);
            none.dxil.clear();
            return Ok(none);
        }
        let n = LARP_COMPUTE[0].fetch_add(1, Relaxed) + 1;
        if n.is_power_of_two() || n.is_multiple_of(500) {
            tracing::info!(
                translated = n,
                not_translated = LARP_COMPUTE[1].load(Relaxed),
                left_to_ours = LARP_COMPUTE[2].load(Relaxed),
                "compute programs under larp's translator (host ray tracing), translated in this run"
            );
        }
    }
    Ok(to_ours(host))
}

/// Compute programs larp's translator took, those it did not translate and
/// those left to ours for what they need of the host.
static LARP_COMPUTE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Whether program `hash` of `stage`, which has no replacement, is
/// translated by larp's translator all the same: every compute program
/// while the host builds the title's structures (`crate::rt`).
///
/// The programs between the tracing ones (ray bins, hit shading, the
/// probes' and the cache's integration, the resolves, the filters) are then
/// larp's translations as the tracing ones are. Under our own translation of
/// them the traced light was wrong whatever the tracing programs were given:
/// the room at Jason's house got a twenty-fourth of the bounced light larp's
/// own run gives it and single texels a hundred times too much (the median
/// and the maximum of the diffuse light pass's output: 0.008 and 576 against
/// 0.199 and 53; with every compute program larp's 0.074 and 68, run al2,
/// and the picture is larp's).
///
/// `VICTORY_LARP_COMPUTE=0`: none. For finding which programs matter:
/// `VICTORY_LARP_COMPUTE_ONLY=<hash,..>` those alone (by the start of
/// their hashes), `VICTORY_LARP_COMPUTE_NOT=<hash,..>` all but those.
fn larp_translates(hash: &str, stage: &str) -> bool {
    static PICK: OnceLock<(bool, [Option<Vec<String>>; 2])> = OnceLock::new();
    let (on, [only, not]) = PICK.get_or_init(|| {
        (
            std::env::var_os("VICTORY_LARP_COMPUTE").is_none_or(|v| v != "0"),
            ["VICTORY_LARP_COMPUTE_ONLY", "VICTORY_LARP_COMPUTE_NOT"]
                .map(|name| std::env::var(name).ok().map(|v| v.split(',').map(|h| h.trim().to_owned()).collect())),
        )
    });
    if !*on || stage != "compute" || !crate::descriptor::host::larp_heap() || !crate::rt::on() {
        return false;
    }
    let named = |list: &Vec<String>| list.iter().any(|h| !h.is_empty() && hash.starts_with(h.as_str()));
    !(only.as_ref().is_some_and(|l| !named(l)) || not.as_ref().is_some_and(named))
}
