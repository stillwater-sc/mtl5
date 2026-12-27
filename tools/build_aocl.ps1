<#
.SYNOPSIS
    Build AMD's AOCL (AOCL-BLAS, AOCL-Utils, AOCL-LAPACK) from AMD's GitHub
    sources on Windows, and install it under one prefix (#1113).

.DESCRIPTION
    The Windows counterpart of tools/build_aocl.sh. AMD's prebuilt Windows
    package sits behind a licence form; this builds the same release tag from
    source instead, with the clang-cl and Ninja that Visual Studio ships
    ("C++ Clang tools for Windows" in the "Desktop development with C++"
    workload). AOCL-BLAS's CMake build supports only clang-cl on Windows.

    - AOCL-BLAS: amdzen (every Zen generation, chosen at run time), OpenMP
      threads (Visual Studio's LLVM libomp, copied to <prefix>\bin), CBLAS,
      a DLL with its import library.
    - AOCL-Utils, then AOCL-LAPACK, coupled to AOCL-BLAS as on Linux.

    The DLLs land in <prefix>\bin, which must be on PATH when MTL5's programs
    run against them.

.PARAMETER Version
    The release tag of the three repositories (default 6.0.0).

.PARAMETER Prefix
    Where to install (default $env:USERPROFILE\aocl\install). Made absolute.

.PARAMETER Work
    Where to clone and build (default $env:USERPROFILE\aocl\src). Kept, so a
    failed step can be rerun.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File tools\build_aocl.ps1 -Version 6.0.0
#>
[CmdletBinding()]
param(
    [string]$Version = "6.0.0",
    [string]$Prefix = (Join-Path $env:USERPROFILE "aocl\install"),
    [string]$Work = (Join-Path $env:USERPROFILE "aocl\src"),
    [int]$Jobs = [Environment]::ProcessorCount
)

# Native tools write progress on stderr; check exit codes instead of
# $ErrorActionPreference = 'Stop' (see run_sweeps.ps1).
$ProgressPreference = 'SilentlyContinue'
function Invoke-Checked {
    param([string]$What, [scriptblock]$Block)
    Write-Host "=== $What"
    # A command that never starts (not on PATH) sets no exit code, and
    # LASTEXITCODE would keep an earlier step's 0: start from a failure.
    $global:LASTEXITCODE = -1
    & $Block
    if ($LASTEXITCODE -ne 0) { Write-Host "build_aocl.ps1: $What failed ($LASTEXITCODE)"; exit 1 }
}

# Visual Studio's x64 environment: vcvars64.bat's variables, imported into
# this PowerShell. The newest installation with the C++ tools wins.
$vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { Write-Host "build_aocl.ps1: no Visual Studio with the C++ tools"; exit 1 }
$vcvars = Join-Path $vs "VC\Auxiliary\Build\vcvars64.bat"
cmd /c "`"$vcvars`" >nul && set" | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') { Set-Item -Path "env:$($Matches[1])" -Value $Matches[2] }
}
$llvm = Join-Path $vs "VC\Tools\Llvm\x64\bin"
if (-not (Test-Path (Join-Path $llvm "clang-cl.exe"))) {
    Write-Host "build_aocl.ps1: no clang-cl in $llvm; install 'C++ Clang tools for Windows'"; exit 1
}
$env:PATH = "$llvm;$env:PATH"
# LLVM's OpenMP runtime, as Visual Studio ships it. AOCL-BLAS and AOCL-LAPACK
# both default to a standalone LLVM's C:/Program Files/LLVM/lib/libomp.lib.
$ompLib = Join-Path $vs "VC\Tools\Llvm\x64\lib\libomp.lib"
$ompDll = Join-Path $llvm "libomp.dll"
if (-not (Test-Path $ompLib) -or -not (Test-Path $ompDll)) { Write-Host "build_aocl.ps1: no libomp in $vs\VC\Tools\Llvm\x64"; exit 1 }
$O = $ompLib -replace '\\', '/'
foreach ($tool in 'cmake', 'ninja', 'git') {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) { Write-Host "build_aocl.ps1: no $tool on PATH"; exit 1 }
}

New-Item -ItemType Directory -Force -Path $Prefix, $Work | Out-Null
$Prefix = (Resolve-Path $Prefix).Path
$Work = (Resolve-Path $Work).Path
$P = $Prefix -replace '\\', '/'   # CMake wants forward slashes

foreach ($repo in 'blis', 'aocl-utils', 'libflame') {
    $dir = Join-Path $Work $repo
    if (-not (Test-Path $dir)) {
        Invoke-Checked "clone $repo $Version" { git clone --quiet --depth 1 --branch $Version "https://github.com/amd/$repo.git" $dir 2>&1 | Out-Null }
    }
    # A checkout kept from an earlier run must be the release asked for, or
    # the build would install another release under this one's name.
    $head = (git -C $dir rev-parse HEAD 2>$null)
    $want = (git -C $dir rev-parse --verify --quiet "refs/tags/$Version^{commit}" 2>$null)
    if (-not $want -or $head -ne $want) {
        Write-Host "build_aocl.ps1: $dir is not at tag $Version; remove it, or give -Work a new directory"; exit 1
    }
}
$common = @("-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_C_COMPILER=clang-cl",
            "-DCMAKE_CXX_COMPILER=clang-cl", "-DCMAKE_INSTALL_PREFIX=$P")

$b = Join-Path $Work "blis\build-win"
Invoke-Checked "configure AOCL-BLAS" { cmake -S (Join-Path $Work "blis") -B $b @common `
    -DBLIS_CONFIG_FAMILY=amdzen -DENABLE_THREADING=openmp -DOpenMP_libomp_LIBRARY="$O" `
    -DENABLE_CBLAS=ON -DBUILD_SHARED_LIBS=ON }
Invoke-Checked "build AOCL-BLAS" { cmake --build $b -j $Jobs }
Invoke-Checked "install AOCL-BLAS" { cmake --install $b }

$u = Join-Path $Work "aocl-utils\build-win"
Invoke-Checked "configure AOCL-Utils" { cmake -S (Join-Path $Work "aocl-utils") -B $u @common -DCMAKE_INSTALL_LIBDIR=lib }
Invoke-Checked "build AOCL-Utils" { cmake --build $u -j $Jobs }
Invoke-Checked "install AOCL-Utils" { cmake --install $u }

$utilsLib = Get-ChildItem (Join-Path $Prefix "lib") -Filter "libaoclutils.lib" | Select-Object -First 1
if (-not $utilsLib) { Write-Host "build_aocl.ps1: no AOCL-Utils import library in $Prefix\lib"; exit 1 }
$U = $utilsLib.FullName -replace '\\', '/'
$f = Join-Path $Work "libflame\build-win"
Invoke-Checked "configure AOCL-LAPACK" { cmake -S (Join-Path $Work "libflame") -B $f @common `
    -DENABLE_AMD_FLAGS=ON -DENABLE_AOCL_BLAS=ON -DAOCL_ROOT="$P" -DBUILD_SHARED_LIBS=ON `
    -DOpenMP_libomp_LIB="$O" `
    -DLIBAOCLUTILS_INCLUDE_PATH="$P/include" `
    "-DLIBAOCLUTILS_LIBRARY_PATH=$U" -DCMAKE_INSTALL_LIBDIR=lib }
Invoke-Checked "build AOCL-LAPACK" { cmake --build $f -j $Jobs }
Invoke-Checked "install AOCL-LAPACK" { cmake --install $f }

# AOCL-BLAS and AOCL-LAPACK install their DLLs in <prefix>\lib, beside the
# import libraries. Copy them, and the OpenMP runtime, to <prefix>\bin, so that
# directory on PATH is enough.
# A copy that fails (a DLL held open by a running program) stops the script.
$bin = Join-Path $Prefix "bin"
try {
    New-Item -ItemType Directory -Force -Path $bin -ErrorAction Stop | Out-Null
    Get-ChildItem (Join-Path $Prefix "lib") -Filter "*.dll" -ErrorAction Stop |
        Copy-Item -Destination $bin -Force -ErrorAction Stop
    Copy-Item $ompDll $bin -Force -ErrorAction Stop
} catch {
    Write-Host "build_aocl.ps1: copying the DLLs to $bin failed: $_"; exit 1
}
Write-Host "AOCL $Version installed in $Prefix"
Get-ChildItem (Join-Path $Prefix "lib"), (Join-Path $Prefix "bin") -ErrorAction SilentlyContinue |
    Where-Object Name -match '\.(lib|dll)$' | ForEach-Object { "  $($_.FullName)" }
