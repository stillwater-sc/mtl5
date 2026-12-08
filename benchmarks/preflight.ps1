<#
.SYNOPSIS
Preflight: gate a measurement on machine state, and record that state (#442).

.DESCRIPTION
The Windows half of benchmarks/preflight.sh; the contract is identical and the
key names it emits are the same, so a Zen 4 sidecar and an i7 sidecar can be read
side by side.

Two jobs:
  1. FAIL on conditions that make a measurement meaningless (dirty tree,
     competing build, more threads than cpus). Not warn -- a warning scrolls past
     and the CSV gets committed anyway.
  2. EMIT key=value lines for the sidecar, so machine state is IN the data.

WHAT WINDOWS CANNOT TELL US. Two of the probes are usually blank here, and both
are recorded as `unavailable` rather than guessed:

  * Temperature. MSAcpi_ThermalZoneTemperature is an ACPI optional feature that
    most desktop firmware does not implement; on the Zen 4 machine it returns
    nothing. The thermal gate therefore only FAILS where a sensor and a limit are
    both readable -- refusing to run would make the machine unbenchmarkable, and
    passing silently would hide the gap.
  * Turbo state. Reachable only by parsing powercfg, and not on every SKU.

.PARAMETER Phase
'before' (default) runs every gate and emits the full record. 'after' emits
thermal_after_c only; call it once the run finishes, since a session that ends
hot and one that ran slow look identical in GFLOP/s alone.

.PARAMETER Threads
The largest thread count the run will ask for.

.PARAMETER Repo
Repository to check. Defaults to the parent of this script.

.PARAMETER ReportOnly
Probe and emit, never fail. For CI and for inspecting a machine; NOT for taking
measurements.

.NOTES
Environment: ALLOW_DIRTY=1 permits a dirty tree (still recorded),
MIN_THERMAL_HEADROOM_C (default 15) sets the required margin.
Exit: 0 all gates pass, 1 a gate failed, 2 bad usage.
#>
param(
    [ValidateSet('before', 'after')][string]$Phase = 'before',
    [int]$Threads = 0,
    [string]$Repo = '',
    [switch]$ReportOnly,
    # Permit a dirty working tree (still recorded as tree_git_dirty=1).
    #
    # A SWITCH, not just the ALLOW_DIRTY environment variable, because the
    # obvious way to set that variable does not work here: `set ALLOW_DIRTY=1` is
    # cmd.exe syntax, and in PowerShell `set` is an alias for Set-Variable, so it
    # creates a shell variable (or errors) and the run fails again with the same
    # message. The environment form is $env:ALLOW_DIRTY = "1"; this switch means
    # nobody has to know that.
    [switch]$AllowDirty,

    # Exclude a directory from the dirty check -- a harness passes its own
    # OutDir. A previous run's CSVs, and the cmake logs these harnesses write
    # beside them, say NOTHING about whether the source that built the binary is
    # reproducible; counting them would stamp tree_git_dirty=1 on a sidecar whose
    # code was pristine, and a field that lies is worse than one that is missing.
    [string]$IgnorePath = ''
)

$ErrorActionPreference = 'Continue'

if (-not $Repo) { $Repo = Split-Path -Parent $PSScriptRoot }
$margin = if ($env:MIN_THERMAL_HEADROOM_C) { [double]$env:MIN_THERMAL_HEADROOM_C } else { 15.0 }

$script:failures = 0
function Emit($k, $v) { Write-Output "$k=$v" }
function GateFailed($msg) {
    Write-Error -Message "preflight: FAIL: $msg" -ErrorAction Continue
    $script:failures++
}
function Warn($msg) { Write-Warning "preflight: $msg" }

# -- thermal ----------------------------------------------------------------
# Tenths of a Kelvin, per the ACPI spec. Absent on most desktop firmware.
function Read-Thermal {
    $r = [pscustomobject]@{ Temp = 'unavailable'; Limit = 'unavailable'; Sensor = 'unavailable' }
    try {
        $z = Get-CimInstance -Namespace 'root/wmi' -ClassName 'MSAcpi_ThermalZoneTemperature' -ErrorAction Stop |
             Select-Object -First 1
        if ($z) {
            $r.Temp = '{0:F1}' -f (($z.CurrentTemperature / 10.0) - 273.15)
            $r.Sensor = "acpi:$($z.InstanceName)"
            # CriticalTripPoint is where the machine shuts down, not where it
            # throttles. Gate on it anyway when it is all we have -- it is still
            # a real limit -- but the headroom it yields is generous.
            if ($z.CriticalTripPoint -gt 0) {
                $r.Limit = '{0:F1}' -f (($z.CriticalTripPoint / 10.0) - 273.15)
            }
        }
    } catch {
        # Not implemented by this firmware; leave everything 'unavailable'.
    }
    return $r
}

$thermal = Read-Thermal

if ($Phase -eq 'after') {
    Emit 'thermal_after_c' $thermal.Temp
    exit 0
}

Emit 'preflight_version' 1
Emit 'preflight_host'    $env:COMPUTERNAME
Emit 'preflight_kernel'  ([System.Environment]::OSVersion.VersionString -replace ' ', '_')

# -- working tree -----------------------------------------------------------
# The BINARY records the commit it was built from (mtl/build_info.hpp); this
# records the commit the tree is on NOW. If they disagree the binary is stale
# relative to the checkout.
# CONTAINED to benchmarks/data/<something>. The exclusion is for GENERATED
# output, and an unrestricted one is a hole straight through the gate: pass
# -IgnorePath benchmarks and an edit to this very script stops counting, so
# preflight reports a clean tree and the sidecar records tree_git_dirty=0 for a
# build whose source had been modified. A recorded fact has to be true, so the
# exclusion may only cover a directory that cannot hold source.
#
# In-repo paths outside that root are REFUSED, not silently narrowed: a run whose
# OutDir sits somewhere unexpected should be blocked by the ordinary dirty gate
# rather than quietly measured with a weaker one.
$ignoreRel = ''
if ($IgnorePath -and (Test-Path $IgnorePath)) {
    $ig = (Resolve-Path $IgnorePath).Path.TrimEnd('\', '/')
    $rp = (Resolve-Path $Repo).Path.TrimEnd('\', '/')
    if ($ig.StartsWith($rp, [System.StringComparison]::OrdinalIgnoreCase)) {
        $rel = ($ig.Substring($rp.Length).TrimStart('\', '/')) -replace '\\', '/'
        if ($rel -match '^benchmarks/data/.+') {
            $ignoreRel = $rel
        } else {
            Warn ("-IgnorePath '$IgnorePath' is inside the repository but not under " +
                  "benchmarks/data/<machine>; it will NOT be excluded from the dirty check.")
        }
    }
    # Outside the repository entirely: git never reports it, nothing to exclude.
}

$treeCommit = 'unknown'
$treeDirty = 'unknown'
if (Get-Command git -ErrorAction SilentlyContinue) {
    $sha = & git -C $Repo rev-parse --short=12 HEAD 2>$null
    if ($LASTEXITCODE -eq 0 -and $sha) {
        $treeCommit = $sha.Trim()
        # --untracked-files=ALL, not `normal`: git collapses a wholly untracked
        # directory into one entry ("?? benchmarks/"), which no prefix filter for
        # benchmarks/data/<machine>/ can ever match.
        $status = & git -C $Repo status --porcelain --untracked-files=all 2>$null
        if ($LASTEXITCODE -eq 0) {
            $entries = @($status | Where-Object { $_ -and $_.Length -gt 3 })
            if ($ignoreRel) {
                Emit 'tree_dirty_excluded' $ignoreRel
                $entries = @($entries | Where-Object { $_.Substring(3) -notlike "$ignoreRel/*" })
            }
            if ($entries.Count -eq 0) {
                $treeDirty = '0'
            } else {
                $treeDirty = '1'
                if ($AllowDirty -or $env:ALLOW_DIRTY -eq '1') {
                    Warn "working tree is dirty; recording tree_git_dirty=1"
                } else {
                    # Show what is dirty. Without this the operator has to guess,
                    # and the usual answer is that a harness or an editor dropped
                    # a file nobody meant to keep.
                    $names = ($entries | Select-Object -First 5) -join '; '
                    # Single-quoted so $env: and the backtick-free cmd example
                    # survive verbatim -- a hint that gets mangled by the shell
                    # it is teaching is worse than no hint.
                    $hint = 'Commit, stash or clean them, or pass -AllowDirty. ' +
                            'The environment form is $env:ALLOW_DIRTY = "1"; ' +
                            'set ALLOW_DIRTY=1 is cmd.exe syntax and does nothing in PowerShell.'
                    GateFailed ("working tree is dirty -- this result could not be reproduced.`n" +
                                $hint + "`n  " + $names)
                }
            }
        }
    }
}
Emit 'tree_git_commit' $treeCommit
Emit 'tree_git_dirty'  $treeDirty

# -- competing load ---------------------------------------------------------
# A competing compile does not make the run noisy, it makes it wrong: the arms
# are interleaved, so a build finishing mid-session penalises whichever arm was
# running then, and the difference is reported as a result.
#
# Matched on process NAME. Matching command lines caught the shell that had
# merely typed the benchmark's path on the POSIX side, which failed every clean
# run.
#
# A matched build process counts only if it is USING CPU (#756). MSBuild keeps
# reusable worker nodes (/nodemode:1 /nodeReuse:true) alive and idle after a
# build -- about 15 minutes from the command line, as long as the IDE is open
# from Visual Studio -- and an idle devenv matches by name as well. By name
# alone, each of those failed the gate with no build running. So every matched
# build process is sampled twice, a second apart: more than 50 ms of CPU in that
# second (5% of one core) is competing load; less is recorded under
# idle_build_processes and does not fail the gate. A build that is really
# running has a process over the line -- the compiler or linker even when the
# driver is waiting on it. The sample costs a second, only when a candidate
# exists. A build that starts after it is missed, as before; the second
# preflight, after platform.ps1's builds, narrows that window.
#
# A benchmark is always competing load, sampled or not: bench_* (the ad-hoc
# harnesses) and *_bench (mtl5_bench, the platform harness itself, so a second
# platform.ps1 cannot measure alongside the first).
$busyNames = @('make', 'ninja', 'cmake', 'MSBuild', 'cl', 'link', 'devenv', 'cc1plus')
$candidates = @(foreach ($n in $busyNames) { Get-Process -Name $n -ErrorAction SilentlyContinue })
$busy = @()
$idle = @()
if ($candidates.Count -gt 0) {
    # A sample that cannot be read -- access denied throws, or the getter
    # yields $null -- never makes a process idle: it is busy unless it is gone.
    $cpu0 = @{}
    foreach ($p in $candidates) {
        try { $t = $p.TotalProcessorTime } catch { $t = $null }
        if ($null -ne $t) { $cpu0[$p.Id] = $t }
    }
    Start-Sleep -Milliseconds 1000
    foreach ($p in $candidates) {
        $tag = "$($p.ProcessName)($($p.Id))"
        if (-not (Get-Process -Id $p.Id -ErrorAction SilentlyContinue)) { continue }   # exited
        try { $p.Refresh(); $t1 = $p.TotalProcessorTime } catch { $t1 = $null }
        if (-not $cpu0.ContainsKey($p.Id) -or $null -eq $t1) { $busy += $tag; continue }   # cannot tell
        $ms = ($t1 - $cpu0[$p.Id]).TotalMilliseconds
        if ($ms -gt 50) { $busy += $tag } else { $idle += $tag }
    }
}
Get-Process -Name 'bench_*', '*_bench' -ErrorAction SilentlyContinue |
    Where-Object { $_.Id -ne $PID } |
    ForEach-Object { $busy += "$($_.ProcessName)($($_.Id))" }

Emit 'idle_build_processes' ($(if ($idle.Count -gt 0) { $idle -join ',' } else { 'none' }))
if ($busy.Count -gt 0) {
    Emit 'competing_load' ($busy -join ',')
    GateFailed "a build or benchmark is already running: $($busy -join ' ')"
} else {
    Emit 'competing_load' 'none'
}

# -- cores and thread budget ------------------------------------------------
# The CPUs in this process's affinity mask, which is the number a thread budget
# must fit into; NumberOfLogicalProcessors is the machine. Counted from the live
# mask: Environment.ProcessorCount ignores the affinity on .NET Framework, the
# runtime of Windows PowerShell 5.1, and reported 16 for a run pinned to 8
# (issue 1063 review).
$affinity = [System.Environment]::ProcessorCount
try {
    [int64]$mask = [System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity.ToInt64()
    $bits = 0
    # 64 steps, not "until 0": -shr is arithmetic, so a mask with bit 63 set never reaches 0.
    for ($i = 0; $i -lt 64; $i++) { $bits += [int](($mask -shr $i) -band 1) }
    if ($bits -gt 0) { $affinity = $bits }
} catch { }
$online = [System.Environment]::ProcessorCount
try {
    $cs = Get-CimInstance -ClassName Win32_ComputerSystem -ErrorAction Stop
    if ($cs.NumberOfLogicalProcessors) { $online = $cs.NumberOfLogicalProcessors }
} catch { }
Emit 'cpu_online'   $online
Emit 'cpu_affinity' $affinity
if ($Threads -gt 0 -and $Threads -gt $affinity) {
    GateFailed "$Threads threads requested but only $affinity cpu(s) available."
}

# -- frequency policy -------------------------------------------------------
# Recorded and warned about, not failed: every machine in systems.md runs a
# non-performance policy today, and failing here would block all of them. What
# makes the data defensible is that the policy is IN the sidecar, so a balanced
# run is never silently compared with a pinned one.
$governor = 'unavailable'
try {
    $scheme = & powercfg /getactivescheme 2>$null
    if ($LASTEXITCODE -eq 0 -and $scheme) {
        if ($scheme -match '\(([^)]+)\)') { $governor = $Matches[1] -replace ' ', '_' }
    }
} catch { }
Emit 'governor' $governor
if ($governor -notmatch '[Pp]erformance' -and $governor -ne 'unavailable') {
    Warn "power scheme is '$governor', not a performance plan -- clocks are not pinned"
}

$turbo = 'unavailable'
try {
    # /qh, not /q: PERFBOOSTMODE is a hidden setting, which /q leaves out.
    $boost = & powercfg /qh SCHEME_CURRENT SUB_PROCESSOR PERFBOOSTMODE 2>$null
    if ($LASTEXITCODE -eq 0 -and $boost) {
        $ac = ($boost | Select-String -Pattern 'Current AC Power Setting Index:\s*(0x[0-9a-fA-F]+)')
        if ($ac) { $turbo = if ([int]$ac.Matches[0].Groups[1].Value -eq 0) { 'disabled' } else { 'enabled' } }
    }
} catch { }
Emit 'turbo' $turbo

Emit 'power_mode' 'n/a'   # nvpmodel is a Jetson concept

# -- thermal gate -----------------------------------------------------------
Emit 'thermal_sensor'   $thermal.Sensor
Emit 'thermal_before_c' $thermal.Temp
Emit 'thermal_limit_c'  $thermal.Limit
if ($thermal.Temp -ne 'unavailable' -and $thermal.Limit -ne 'unavailable') {
    $headroom = [double]$thermal.Limit - [double]$thermal.Temp
    Emit 'thermal_headroom_c' ('{0:F1}' -f $headroom)
    if ($headroom -lt $margin) {
        GateFailed ("only {0:F1}C below the {1}C limit (need {2}C). Let the machine cool -- throttled data is indistinguishable from a slow configuration." -f $headroom, $thermal.Limit, $margin)
    }
} else {
    # Not a failure. See the note in the header.
    Emit 'thermal_headroom_c' 'unavailable'
}

Emit 'preflight_gates' $(if ($ReportOnly) { 'report-only' } else { 'enforced' })

if ($ReportOnly) {
    if ($script:failures -gt 0) { Warn "$($script:failures) gate(s) would have failed; -ReportOnly, continuing" }
    exit 0
}
if ($script:failures -gt 0) { exit 1 }
exit 0
