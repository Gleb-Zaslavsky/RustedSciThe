param(
    [string]$PythonPath,
    [ValidateRange(1, 64)][int]$CargoBuildJobs = 8,
    [ValidateRange(1, 256)][int]$TestThreads = 1,
    [string]$ReportRoot,
    [string[]]$OnlyGroup,
    [switch]$PlanOnly
)

# Focused release correctness matrix for IVP, symbolic/task-document paths,
# and the Rust/PyO3 binding crate. Ignored tests are included intentionally.
$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

function Resolve-ScipyPython([string]$Requested) {
    $candidates = [System.Collections.Generic.List[string]]::new()
    if (-not [string]::IsNullOrWhiteSpace($Requested)) { $candidates.Add($Requested) }
    if (-not [string]::IsNullOrWhiteSpace($env:IVP_SCIPY_PYTHON)) {
        $candidates.Add($env:IVP_SCIPY_PYTHON)
    }
    $candidates.Add((Join-Path $repoRoot ".venv-gavin-win\Scripts\python.exe"))
    $candidates.Add((Join-Path $repoRoot ".venv\Scripts\python.exe"))
    $candidates.Add((Join-Path $repoRoot ".venv/bin/python"))
    $candidates.Add("python3")
    $candidates.Add("python")

    $seen = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
    foreach ($candidate in $candidates) {
        $executable = $null
        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
            $executable = (Resolve-Path -LiteralPath $candidate).Path
        }
        else {
            $command = Get-Command $candidate -CommandType Application -ErrorAction SilentlyContinue
            if ($null -ne $command) { $executable = $command.Source }
        }
        if ($null -eq $executable -or -not $seen.Add($executable)) { continue }
        & $executable -c "import sys, numpy, scipy; print(sys.executable); print('NumPy', numpy.__version__); print('SciPy', scipy.__version__)" | Out-Host
        if ($LASTEXITCODE -eq 0) { return $executable }
        Write-Warning "Python candidate cannot import NumPy and SciPy: $executable"
    }
    throw "Release IVP/symbolic tests require Python with NumPy and SciPy. Pass -PythonPath or set IVP_SCIPY_PYTHON."
}

function Invoke-NativeLogged([string]$Command, [string[]]$Arguments, [string]$LogPath) {
    $previousPreference = $ErrorActionPreference
    $writer = [System.IO.StreamWriter]::new($LogPath, $true, [System.Text.Encoding]::Unicode)
    try {
        $ErrorActionPreference = "Continue"
        & $Command @Arguments 2>&1 | ForEach-Object {
            $line = "$_"
            $writer.WriteLine($line)
            if ($line -match '^(running \d+ tests|test result:|test .* FAILED|error:|thread .* panicked|.*\[.*progress.*\].*(started|done)|=== Release tests:|Finished `release`|FOCUSED RELEASE)') {
                Write-Host $line
            }
        }
        return [int]$LASTEXITCODE
    }
    finally {
        $writer.Dispose()
        $ErrorActionPreference = $previousPreference
    }
}

$groups = @(
    [pscustomobject]@{ name = "Nonstiff IVP"; filter = "numerical::NonStiff_api::"; manifest = "root" },
    [pscustomobject]@{ name = "ODE API"; filter = "numerical::ODE_api2::"; manifest = "root" },
    [pscustomobject]@{ name = "Cancellation token"; filter = "numerical::cancellation::"; manifest = "root" },
    [pscustomobject]@{ name = "BDF"; filter = "numerical::BDF::"; manifest = "root" },
    [pscustomobject]@{ name = "Backward Euler"; filter = "numerical::BE::"; manifest = "root" },
    [pscustomobject]@{ name = "Radau"; filter = "numerical::Radau::"; manifest = "root" },
    [pscustomobject]@{ name = "LSODE2"; filter = "numerical::LSODE2::"; manifest = "root" },
    [pscustomobject]@{ name = "StiffAPI"; filter = "numerical::StiffAPI::"; manifest = "root" },
    [pscustomobject]@{ name = "Symbolic"; filter = "symbolic::"; manifest = "root" },
    [pscustomobject]@{ name = "Command interpreter"; filter = "command_interpreter::"; manifest = "root" },
    [pscustomobject]@{ name = "Python binding crate"; filter = ""; manifest = "bindings/python/Cargo.toml" },
    [pscustomobject]@{ name = "Python contract"; filter = ""; manifest = "python-contract" }
)

if ($OnlyGroup) {
    $unknownGroups = @($OnlyGroup | Where-Object { $_ -notin $groups.name })
    if ($unknownGroups.Count -gt 0) {
        throw "Unknown group(s): $($unknownGroups -join ', '). Valid groups: $($groups.name -join ', ')"
    }
    $groups = @($groups | Where-Object { $_.name -in $OnlyGroup })
}

if ($PlanOnly) {
    Write-Host "Focused Release correctness matrix (ignored tests included):"
    $groups | Format-Table name, filter, manifest -AutoSize
    exit 0
}

$runId = Get-Date -Format "yyyyMMddTHHmmss"
if ([string]::IsNullOrWhiteSpace($ReportRoot)) {
    $ReportRoot = Join-Path $repoRoot "test_reports\ivp_symbolic_command_bindings_release\$runId"
}
$technicalRoot = Join-Path $ReportRoot "technical"
New-Item -ItemType Directory -Force -Path $technicalRoot | Out-Null

$env:IVP_SCIPY_PYTHON = Resolve-ScipyPython $PythonPath
$env:SOMELINALG_PYTHON = $env:IVP_SCIPY_PYTHON
$env:PYO3_PYTHON = $env:IVP_SCIPY_PYTHON
$pythonDirectory = Split-Path -Parent $env:PYO3_PYTHON
$pythonBaseDirectory = (& $env:PYO3_PYTHON -c "import sys; print(sys.base_prefix)" | Select-Object -Last 1).Trim()
if ([string]::IsNullOrWhiteSpace($pythonBaseDirectory)) {
    throw "Could not resolve the base Python runtime directory for the binding tests."
}
$env:PATH = "$pythonBaseDirectory;$pythonDirectory;$env:PATH"
Write-Host "Parity/binding Python: $env:IVP_SCIPY_PYTHON"

$results = [System.Collections.Generic.List[object]]::new()
Push-Location $repoRoot
try {
    foreach ($group in $groups) {
        Write-Host "`n=== Release tests: $($group.name) (including ignored) ==="
        $watch = [System.Diagnostics.Stopwatch]::StartNew()
        $safeGroupName = $group.name -replace '[^A-Za-z0-9_-]', '_'
        $logPath = Join-Path $technicalRoot "$safeGroupName.log"
        Set-Content -Path $logPath -Value "" -Encoding Unicode
        $exitCode = 1
        if ($group.manifest -eq "python-contract") {
            $env:VIRTUAL_ENV = Split-Path -Parent (Split-Path -Parent $env:PYO3_PYTHON)
            $env:PATH = "$env:VIRTUAL_ENV\Scripts;$env:PATH"
            $maturin = Join-Path $repoRoot "bindings/python/.venv/Scripts/maturin.exe"
            if (-not (Test-Path -LiteralPath $maturin -PathType Leaf)) {
                $maturinCommand = Get-Command maturin -CommandType Application -ErrorAction SilentlyContinue
                if ($null -eq $maturinCommand) {
                    throw "Python contract group requires maturin; install it in the bindings development environment."
                }
                $maturin = $maturinCommand.Source
            }
            Write-Host "Building the Release PyO3 extension for $env:PYO3_PYTHON"
            $maturinArgs = @(
                "develop", "--release", "--manifest-path",
                (Join-Path $repoRoot "bindings/python/Cargo.toml")
            )
            $exitCode = Invoke-NativeLogged $maturin $maturinArgs $logPath
            if ($exitCode -eq 0) {
                $shortBaseTemp = Join-Path $env:SystemDrive ("rst-ivp-" + [guid]::NewGuid().ToString("N").Substring(0, 8))
                $pytestArgs = @(
                    "-m", "pytest", (Join-Path $repoRoot "bindings/python/tests/test_contract.py"),
                    "-q", "--basetemp", $shortBaseTemp
                )
                $exitCode = Invoke-NativeLogged $env:PYO3_PYTHON $pytestArgs $logPath
            }
        }
        elseif ($group.manifest -eq "root") {
            $cargoArgs = @(
                "test", "--release", "--lib", "--no-default-features",
                "--jobs", $CargoBuildJobs, $group.filter, "--",
                "--include-ignored", "--nocapture", "--test-threads=$TestThreads"
            )
            $exitCode = Invoke-NativeLogged "cargo" $cargoArgs $logPath
        }
        elseif ($group.manifest -eq "bindings/python/Cargo.toml") {
            $cargoArgs = @(
                "test", "--release", "--manifest-path", $group.manifest,
                "--lib", "--no-default-features", "--jobs", $CargoBuildJobs, "--",
                "--include-ignored", "--nocapture", "--test-threads=$TestThreads"
            )
            $exitCode = Invoke-NativeLogged "cargo" $cargoArgs $logPath
        }
        $watch.Stop()
        $results.Add([pscustomobject][ordered]@{
            group = $group.name
            status = $(if ($exitCode -eq 0) { "passed" } else { "failed" })
            exit_code = $exitCode
            duration_s = [math]::Round($watch.Elapsed.TotalSeconds, 1)
        })
    }
}
finally {
    Pop-Location
}

Write-Host "`nFocused IVP/Symbolic/Command/Bindings Release summary"
$results | Format-Table -AutoSize
$results | Export-Csv -NoTypeInformation -Encoding UTF8 (Join-Path $ReportRoot "summary.csv")
$summaryLines = @(
    "# Focused IVP/Symbolic/Command/Bindings Release",
    "",
    "Run: ``$runId``",
    "",
    "| Group | Status | Exit code | Duration (s) | Log |",
    "|---|---:|---:|---:|---|"
)
foreach ($result in $results) {
    $safeGroupName = $result.group -replace '[^A-Za-z0-9_-]', '_'
    $summaryLines += "| $($result.group) | $($result.status) | $($result.exit_code) | $($result.duration_s) | ``technical/$safeGroupName.log`` |"
}
Set-Content -Path (Join-Path $ReportRoot "summary.md") -Value $summaryLines -Encoding UTF8
Write-Host "Reports: $ReportRoot"
$failed = @($results | Where-Object { $_.exit_code -ne 0 }).Count
if ($failed -gt 0) {
    Write-Error "$failed focused Release test group(s) failed."
    exit 1
}
Write-Host "FOCUSED RELEASE TESTS COMPLETE: PASS for $($results.Count) groups."
exit 0
