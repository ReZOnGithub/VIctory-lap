# Makes the replacement shaders host ray tracing needs, in shader-replace\ here (git-ignored), where the layer
# looks for them (crates\victory-gpu\src\shader_replace.rs). They are larp's (gamingwithhomie/larp,
# GPL-3.0-or-later, its shaders\replace and the README there): HLSL made from that layer's translations of the
# title's programs, with host ray queries in place of the console's structure walks. This repository does not and
# may not carry them (docs\asset-policy.md), so each person gets them from larp directly, at the commit named
# below, and compiles them here with dxc. Get-RayTracing-Shaders.cmd in the repository's folder runs this.
#
# Needs git and the Windows SDK's dxc.exe (or $env:DXC naming one). Compiled as larp's build does
# (apps\larp\build.rs): -O3, one view-heap layout (1,000,000 views), and the tiled sun cascades' program
# (191ecaed66eea3b1) also without optimization into nvidia-od\, the only build of it some NVIDIA drivers'
# compilers come to an end of.
param(
    # The commit of larp the shaders are taken at.
    [string]$Commit = '8fdce55',
    # Another folder for them than shader-replace here.
    [string]$To = '',
    # A checkout of larp to take them from in place of fetching one.
    [string]$From = ''
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$out = if ($To) { $To } else { Join-Path $root 'shader-replace' }
New-Item -ItemType Directory -Force $out | Out-Null

$dxc = $env:DXC
if (-not $dxc) {
    $kits = 'C:\Program Files (x86)\Windows Kits\10\bin'
    if (Test-Path $kits) {
        $dxc = Get-ChildItem $kits -Directory | Sort-Object Name | ForEach-Object { Join-Path $_.FullName 'x64\dxc.exe' } |
            Where-Object { Test-Path $_ } | Select-Object -Last 1
    }
}
if (-not $dxc -or -not (Test-Path $dxc)) {
    throw 'dxc.exe was not found: install the Windows SDK (Visual Studio Installer, "Windows 11 SDK"), or name one in $env:DXC'
}

if ($From) {
    $sources = Join-Path $From 'shaders\replace'
} else {
    if (-not (Get-Command git.exe -ErrorAction SilentlyContinue)) { throw 'git was not found: install Git for Windows' }
    $clone = Join-Path $out '.larp'
    if (-not (Test-Path (Join-Path $clone '.git'))) {
        Write-Host "Getting larp's shader sources (shaders\replace of gamingwithhomie/larp)..."
        & git.exe clone --quiet --filter=blob:none --no-checkout https://github.com/gamingwithhomie/larp.git $clone
        if ($LASTEXITCODE -ne 0) { throw 'could not clone larp' }
        & git.exe -C $clone sparse-checkout set --no-cone shaders/replace
    }
    & git.exe -C $clone fetch --quiet origin
    & git.exe -C $clone checkout --quiet $Commit
    if ($LASTEXITCODE -ne 0) { throw "larp has no commit $Commit" }
    $sources = Join-Path $clone 'shaders\replace'
}
if (-not (Test-Path $sources)) { throw "no shader sources at $sources" }

$profiles = @{ compute = 'cs_6_6'; pixel = 'ps_6_6'; vertex = 'vs_6_6'; mesh = 'ms_6_6' }
$files = Get-ChildItem $sources -Filter '*.hlsl'
$failed = @()
$n = 0
foreach ($f in $files) {
    $n++
    $name = $f.BaseName                       # <16 hex>.<stage>
    $stage = $name.Split('.')[-1]
    if (-not $profiles.ContainsKey($stage)) { continue }
    $to = Join-Path $out "$name.dxil"
    # (Made again only when its source is newer.)
    if ((Test-Path $to) -and (Get-Item $to).LastWriteTime -ge $f.LastWriteTime) { continue }
    Write-Host ("[{0}/{1}] {2}" -f $n, $files.Count, $name)
    $common = '-nologo', '-T', $profiles[$stage], '-E', 'main', '-HV', '2021', '-Qstrip_reflect', '-DLARP_VIEW_HEAP_SIZE=1000000u'
    & $dxc @common -O3 $f.FullName -Fo "$to.part" 2>&1 | Out-Null
    if ($LASTEXITCODE -ne 0) { $failed += $name; continue }
    Move-Item "$to.part" $to -Force
    if ($name -eq '191ecaed66eea3b1.compute') {
        $od = Join-Path $out 'nvidia-od'
        New-Item -ItemType Directory -Force $od | Out-Null
        & $dxc @common -Od $f.FullName -Fo (Join-Path $od "$name.dxil") 2>&1 | Out-Null
        if ($LASTEXITCODE -ne 0) { $failed += "$name (-Od)" }
    }
}
# What says which structure views a replacement traces, and the interface of a program that does not translate.
Get-ChildItem $sources -Include '*.views', '*.interface' -Recurse | Copy-Item -Destination $out -Force
if ($failed) { throw "these did not compile: $($failed -join ', ')" }
$made = (Get-ChildItem $out -Filter '*.dxil').Count
Write-Host "$made replacement shaders are in $out. Host ray tracing uses them when it is switched on (VICTORY_RT_NATIVE=1)."
