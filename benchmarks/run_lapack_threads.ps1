<#
.SYNOPSIS
Thread scaling of a vendor LAPACK's factorizations on a Windows machine
(issue 1063): bench_lapack_threads against OpenBLAS and MKL, pinned and not.

.DESCRIPTION
Builds bench_lapack_threads (Release) once per vendor found, then runs it in
each arm, with the vendor's thread count swept inside the process:

  pinned      the process's affinity is the CPUs in $env:CPUS (default one
              logical CPU per physical core, as the platform profiles use);
  all         every logical CPU, SMT siblings included;
  unpinned    the affinity the shell has (normally every CPU), and no
              OPENBLAS_NUM_THREADS/MKL_NUM_THREADS in the environment, so the
              library sizes its thread pool itself. The binary still sets
              each cell's thread count, as in the other arms.

The vendors:
  openblas    the newest ~\opt\OpenBLAS-<ver> (the official Windows binary,
              as the platform profiles use), or $env:OPENBLAS_DIR;
  mkl         $env:MKL_DIR (a directory with lib\mkl_rt.lib and bin\), default
              ~\dev\mkl-venv\Library (the pip mkl-devel wheel).
A vendor that isn't found is skipped.

The clock policy is the platform profiles' (_platform_profile.ps1: a copy of
the active power scheme at 100% processor state and EPP 0, put back at the end);
$env:NO_CLOCK_POLICY = '1' measures without it and records "not applied".

Output: $env:OUT (default ~\mtl5-lapack-threads\<host>-<UTC time>, outside the
checkout so that preflight does not count the results as a dirty tree) holds
<vendor>-<arm>.csv and .txt (the binary's tables), each CSV with its sidecar.

Environment: ARMS (default pinned,all,unpinned), VENDORS (default
openblas,mkl), CPUS, BENCH_MACHINE, OUT, NO_CLOCK_POLICY, and NO_GATE: preflight
gates are enforced per arm (an arm that fails one is not measured) unless
NO_GATE is 1, which records them as report-only. Extra arguments go to
the binary (--ops, --sizes, --threads, --reps, --min-time).

.EXAMPLE
powershell -ExecutionPolicy Bypass -File benchmarks\run_lapack_threads.ps1 --sizes 256,512,1024 --threads 1,2,4,8
#>
# 'Continue', not 'Stop': under Windows PowerShell 5.1 a native command's
# stderr (CMake's) would otherwise end the script; exit codes are checked.
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot 'machines\_platform_profile.ps1')
. (Join-Path $PSScriptRoot 'sidecar.ps1')
$env:MSBUILDDISABLENODEREUSE = '1'

# An unquoted 256,512 is an array in PowerShell; the binary takes one
# comma-separated word.
$binArgs = @($args | ForEach-Object { if ($_ -is [array]) { $_ -join ',' } else { "$_" } })
$arms = if ($env:ARMS) { $env:ARMS -split ',' } else { @('pinned', 'all', 'unpinned') }
$vendors = if ($env:VENDORS) { $env:VENDORS -split ',' } else { @('openblas', 'mkl') }
foreach ($a in $arms) { if ($a -notin 'pinned', 'all', 'unpinned') { Write-Host "unknown arm '$a'"; exit 2 } }
foreach ($v in $vendors) { if ($v -notin 'openblas', 'mkl') { Write-Host "unknown vendor '$v'"; exit 2 } }
$cpus = if ($env:CPUS) { $env:CPUS } else { Get-OneCpuPerCore }
$cpuList = @($cpus -split ',' | ForEach-Object { [int]$_ })
[int64]$pinMask = 0
foreach ($c in $cpuList) { $pinMask = $pinMask -bor ([int64]1 -shl $c) }
$nlp = [Environment]::ProcessorCount
[int64]$allMask = if ($nlp -ge 63) { -1 } else { ([int64]1 -shl $nlp) - 1 }

$stamp = (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ')
$out = if ($env:OUT) { $env:OUT } else { Join-Path $env:USERPROFILE "mtl5-lapack-threads\$env:COMPUTERNAME-$stamp" }
New-Item -ItemType Directory -Force -Path $out | Out-Null

# -- the vendors' libraries ---------------------------------------------------
$found = @{}
if ($vendors -contains 'openblas') {
    $dir = if ($env:OPENBLAS_DIR) { Get-Item $env:OPENBLAS_DIR -ErrorAction SilentlyContinue } else {
        Get-ChildItem -Directory (Join-Path $env:USERPROFILE 'opt') -Filter 'OpenBLAS-*' -ErrorAction SilentlyContinue |
            Where-Object { Test-Path (Join-Path $_.FullName 'lib\libopenblas.lib') } |
            Sort-Object { [version]($_.Name -replace '^OpenBLAS-', '') } | Select-Object -Last 1 }
    if ($dir -and (Test-Path (Join-Path $dir.FullName 'lib\libopenblas.lib'))) {
        $found['openblas'] = @{ lib = (Join-Path $dir.FullName 'lib\libopenblas.lib'); bin = (Join-Path $dir.FullName 'bin'); name = $dir.Name }
    } else { Write-Host "openblas: not found, skipped" }
}
if ($vendors -contains 'mkl') {
    $dir = if ($env:MKL_DIR) { $env:MKL_DIR } else { Join-Path $env:USERPROFILE 'dev\mkl-venv\Library' }
    if (Test-Path (Join-Path $dir 'lib\mkl_rt.lib')) {
        $found['mkl'] = @{ lib = (Join-Path $dir 'lib\mkl_rt.lib'); bin = (Join-Path $dir 'bin'); name = "MKL ($dir)" }
    } else { Write-Host "mkl: no lib\mkl_rt.lib under $dir, skipped" }
}
if ($found.Count -eq 0) { Write-Host 'no vendor library found'; exit 1 }
foreach ($v in $found.Keys) { $env:PATH = $found[$v].bin + ';' + $env:PATH }

# -- build ----------------------------------------------------------------------
Use-VisualStudio
$exes = @{}
foreach ($v in @($vendors | Where-Object { $found.ContainsKey($_) })) {
    $dir = Join-Path $root "build-platform\lapack-threads\build-$v"
    if (Test-Path $dir) { Remove-Item -Recurse -Force $dir }
    $lib = $found[$v].lib -replace '\\', '/'
    Write-Host "== build $v ($($found[$v].name))"
    & cmake -S $root -B $dir -DMTL5_BUILD_BENCHMARKS=ON -DMTL5_BUILD_TESTS=OFF -DMTL5_BUILD_EXAMPLES=OFF `
        -DMTL5_WITH_BLAS=ON -DMTL5_WITH_LAPACK=ON "-DBLAS_LIBRARIES=$lib" "-DLAPACK_LIBRARIES=$lib" `
        *> (Join-Path $out "$v.configure.log")
    if ($LASTEXITCODE -ne 0) { Write-Host "   configure failed (see $v.configure.log), skipped"; continue }
    & cmake --build $dir --config Release --target bench_lapack_threads --parallel 4 *> (Join-Path $out "$v.build.log")
    if ($LASTEXITCODE -ne 0) { Write-Host "   build failed (see $v.build.log), skipped"; continue }
    $exe = Get-ChildItem -Path $dir -Recurse -Filter 'bench_lapack_threads.exe' | Select-Object -First 1
    if ($exe) { $exes[$v] = $exe.FullName }
}
if ($exes.Count -eq 0) { Write-Host 'nothing built -- no measurements'; exit 1 }

# -- measure --------------------------------------------------------------------
$policy = 'not applied'
if ($env:NO_CLOCK_POLICY -ne '1') { $policy = Enter-ClockPolicy }
$env:CLOCK_POLICY = $policy
$self = [System.Diagnostics.Process]::GetCurrentProcess()
$full = $self.ProcessorAffinity
$status = 0
try {
    foreach ($v in @($vendors | Where-Object { $exes.ContainsKey($_) })) {
        foreach ($arm in $arms) {
            $base = Join-Path $out "$v-$arm"
            foreach ($f in "$base.csv", "$base.csv.sysinfo", "$base.txt") { if (Test-Path $f) { Remove-Item -Force $f } }
            $mask = switch ($arm) { 'pinned' { $pinMask } 'all' { $allMask } default { [int64]0 } }
            $benchCpus = switch ($arm) { 'pinned' { $cpus } 'all' { "0-$($nlp - 1)" } default { 'unpinned' } }
            # The largest thread count of the sweep, as platform.ps1 sets every
            # library's pool; the unpinned arm leaves the library to choose.
            $tmax = 8
            for ($i = 0; $i -lt $binArgs.Count - 1; $i++) {
                if ($binArgs[$i] -eq '--threads') { $tmax = ($binArgs[$i + 1] -split ',' | ForEach-Object { [int]$_ } | Measure-Object -Maximum).Maximum }
            }
            foreach ($name in 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS') {
                if ($arm -eq 'unpinned') { Remove-Item "env:$name" -ErrorAction SilentlyContinue }
                else { Set-Item "env:$name" "$tmax" }
            }
            Write-Host "== run $v, $arm (cpus $benchCpus)"
            # An arm whose mask does not take (a CPU the machine lacks) is not
            # measured: its sidecar would record a pinning it did not have.
            if ($mask -ne 0) {
                try { $self.ProcessorAffinity = [IntPtr]$mask } catch { }
                if ($self.ProcessorAffinity.ToInt64() -ne $mask) {
                    Write-Host "   could not set the affinity mask 0x$('{0:X}' -f $mask), not measured"
                    $self.ProcessorAffinity = $full
                    $status = 1
                    continue
                }
            }
            try {
                # Preflight under the arm's affinity, so cpu_affinity is the run's.
                # Its gates are enforced: an arm whose preflight fails (a
                # competing build or benchmark, a dirty tree) is not measured.
                # $env:NO_GATE = '1' records the gates without enforcing them.
                $global:LASTEXITCODE = 0   # preflight sets it only when it fails
                $preflight = @(& (Join-Path $PSScriptRoot 'preflight.ps1') -Threads $tmax -Repo $root `
                                   -ReportOnly:($env:NO_GATE -eq '1') -IgnorePath $out)
                $gate = $LASTEXITCODE
                if ($gate -ne 0) {
                    $rc = -1
                } else {
                    & $exes[$v] @binArgs --label "$v-$arm" --csv "$base.csv" *> "$base.txt"
                    $rc = $LASTEXITCODE
                }
            } finally { $self.ProcessorAffinity = $full }
            if ($gate -ne 0) {
                Write-Host "   preflight failed (above), not measured; NO_GATE=1 measures and records it"
                $status = 1
                continue
            }
            if ($rc -ne 0) {
                Write-Host "   failed (exit $rc), see $base.txt"; $status = 1
                if (Test-Path "$base.csv") { Move-Item -Force "$base.csv" "$base.failed.csv" }
                if (Test-Path "$base.csv.sysinfo") { Remove-Item -Force "$base.csv.sysinfo" }
                continue
            }
            Write-SidecarLines "$base.csv.sysinfo" (@(Get-SidecarLines "$base.csv.sysinfo") + $preflight + @(
                "arm=$arm", "vendor_library=$($found[$v].name)", "cpu_affinity_mask=0x$('{0:X}' -f $mask)"))
            if (-not (Complete-Sidecar "$base.csv.sysinfo" @{ class = 'sweep'; bench_cpus = $benchCpus })) { $status = 1 }
        }
    }
} finally { Exit-ClockPolicy }
# A power scheme that could not be put back leaves the machine on the session
# scheme: the run fails, as the platform profiles' does.
if ($script:RestoreFailed) { $status = 1 }
Write-Host "results: $out"
exit $status
