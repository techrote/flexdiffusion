[CmdletBinding()]
param(
    [ValidateSet("Verify", "Qualify", "Plan", "Launch", "Run")]
    [string]$Action = "Verify",
    [string]$ExpectedSourceSha,
    [string]$Python,
    [string]$Node = "node",
    [string]$EasyDiffusionPath,
    [string]$Model = "sd-v1-4",
    [string]$Checkpoint,
    [string]$GpuOwnershipRecord,
    [string]$OutputPath,
    [ValidateRange(1, 65535)]
    [int]$Port = 9000,
    [ValidateSet("low", "balanced", "high")]
    [string]$VramProfile = "balanced"
)
$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot

function Invoke-Checked([string]$Executable, [string[]]$Arguments) {
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code $LASTEXITCODE : $Executable"
    }
}

if ([string]::IsNullOrWhiteSpace($Python)) {
    if ($EasyDiffusionPath) {
        foreach ($candidate in @(
            (Join-Path $EasyDiffusionPath "installer_files\env\python.exe"),
            (Join-Path $EasyDiffusionPath "stable-diffusion\env\python.exe")
        )) {
            if (Test-Path -LiteralPath $candidate -PathType Leaf) {
                $Python = (Resolve-Path -LiteralPath $candidate).Path
                break
            }
        }
    }
    if (-not $Python) { $Python = "python" }
}
$null = Get-Command $Python -ErrorAction Stop

if (-not $ExpectedSourceSha) {
    $manifestPath = Join-Path $repoRoot "SOURCE-MANIFEST.json"
    if (Test-Path -LiteralPath $manifestPath -PathType Leaf) {
        $ExpectedSourceSha = (Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json).source_sha
    } else {
        throw "Pass -ExpectedSourceSha with the full candidate SHA, or use a kit containing SOURCE-MANIFEST.json."
    }
}
if ($ExpectedSourceSha -notmatch '^[0-9a-f]{40}$') {
    throw "ExpectedSourceSha must be the full 40-character candidate commit SHA."
}

$verifyCode = "import sys,json;sys.path.insert(0,sys.argv[1]);from trajectory_lab_campaign import verify_source;print(json.dumps(verify_source(sys.argv[2],sys.argv[3]),indent=2))"
Invoke-Checked $Python @("-c", $verifyCode, $PSScriptRoot, $repoRoot, $ExpectedSourceSha)
Write-Host "Verified FlexDiffusion source: $ExpectedSourceSha"
Write-Host "Disposition: Experimental / Draft / HOLD. Physical acceptance is a separate result."

if ($Action -eq "Verify") { return }

if ($Action -eq "Qualify") {
    $oldCudaVisibility = [Environment]::GetEnvironmentVariable("CUDA_VISIBLE_DEVICES", "Process")
    $oldQualificationPath = [Environment]::GetEnvironmentVariable("PATH", "Process")
    $oldUiPath = [Environment]::GetEnvironmentVariable("SD_UI_PATH", "Process")
    $oldLocation = Get-Location
    try {
        # The qualification suite uses CPU tensors. Do not expose a GPU to tests.
        $env:CUDA_VISIBLE_DEVICES = ""
        $env:SD_UI_PATH = Join-Path $repoRoot "ui"
        $qualificationPythonBin = Split-Path -Parent (Get-Command $Python).Source
        $qualificationNodeBin = Split-Path -Parent (Get-Command $Node).Source
        $env:PATH = "$qualificationPythonBin;$qualificationNodeBin;$(Join-Path $qualificationPythonBin 'Library\bin');$(Join-Path $qualificationPythonBin 'Scripts');$oldQualificationPath"
        Set-Location -LiteralPath $repoRoot
        # This runner imports the actual pinned sdkit/k-diffusion runtime,
        # sets FLEX_REQUIRE_NATIVE=1 and fails if ANY selected test is skipped.
        Invoke-Checked $Python @("scripts/run_trajectory_native_tests.py")
        Invoke-Checked $Node @("--test", "tests/test_trajectory_program_ui.cjs")
        Write-Host "Strict native CPU suite and Node checks passed with zero skipped native tests."
        Write-Host "No model inference or physical Windows/Firefox/GPU acceptance is implied."
    } finally {
        [Environment]::SetEnvironmentVariable("CUDA_VISIBLE_DEVICES", $oldCudaVisibility, "Process")
        [Environment]::SetEnvironmentVariable("PATH", $oldQualificationPath, "Process")
        [Environment]::SetEnvironmentVariable("SD_UI_PATH", $oldUiPath, "Process")
        Set-Location -LiteralPath $oldLocation.Path
    }
    return
}

if ($Action -eq "Plan") {
    if (-not $OutputPath) { throw "Pass -OutputPath for a new plan directory." }
    Invoke-Checked $Python @(
        (Join-Path $PSScriptRoot "trajectory_lab_campaign.py"), "--model", $Model,
        "--output", $OutputPath, "--vram-profile", $VramProfile
    )
    return
}

if (-not $GpuOwnershipRecord -or -not (Test-Path -LiteralPath $GpuOwnershipRecord -PathType Leaf)) {
    throw "Launch/Run requires -GpuOwnershipRecord: a fresh, explicit ownership and occupancy check, as documented in AGENTS.md."
}
$GpuOwnershipRecord = (Resolve-Path -LiteralPath $GpuOwnershipRecord).Path

if ($Action -eq "Run") {
    if (-not $Checkpoint -or -not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) {
        throw "Pass -Checkpoint for the actual local SD1.x checkpoint to hash."
    }
    if (-not $OutputPath) { throw "Pass -OutputPath for a new result directory." }
    Invoke-Checked $Python @(
        (Join-Path $PSScriptRoot "trajectory_lab_campaign.py"), "--run", "--model", $Model,
        "--checkpoint", (Resolve-Path -LiteralPath $Checkpoint).Path,
        "--thread-check", $GpuOwnershipRecord, "--source-sha", $ExpectedSourceSha,
        "--server-source-sha", $ExpectedSourceSha, "--server", "http://127.0.0.1:$Port",
        "--output", $OutputPath, "--vram-profile", $VramProfile
    )
    return
}

# Launch the source directly with an existing runtime. No installation, update,
# model download, dev junction or alteration of the installed application's code.
if ($env:OS -ne "Windows_NT") { throw "The Launch action is intended for Windows." }
if (-not $EasyDiffusionPath) { throw "Launch requires -EasyDiffusionPath for an existing compatible installation." }
$EasyDiffusionPath = (Resolve-Path -LiteralPath $EasyDiffusionPath).Path
$runtimeWorkdir = Join-Path $EasyDiffusionPath "stable-diffusion"
if (-not (Test-Path -LiteralPath $runtimeWorkdir -PathType Container)) {
    throw "Expected existing runtime directory: $runtimeWorkdir"
}
$listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, $Port)
try { $listener.Start() } catch { throw "Loopback port $Port is already occupied. Close only your own evaluator before starting another." }
finally { $listener.Stop() }

$guardCode = "import sys,json;sys.path.insert(0,sys.argv[1]);from sample_render_policy import prepare_titan;print(json.dumps(prepare_titan(sys.argv[2])))"
$preflightJson = & $Python "-c" $guardCode $PSScriptRoot $GpuOwnershipRecord
if ($LASTEXITCODE -ne 0) { throw "TITAN ownership/occupancy preflight failed; evaluator not launched." }
$preflight = $preflightJson | ConvertFrom-Json

$variables = @("SD_UI_PATH", "PYTHONNOUSERSITE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "CUDA_VISIBLE_DEVICES", "PATH")
$prior = @{}
foreach ($name in $variables) { $prior[$name] = [Environment]::GetEnvironmentVariable($name, "Process") }
$oldLocation = Get-Location
try {
    $env:SD_UI_PATH = Join-Path $repoRoot "ui"
    $env:PYTHONNOUSERSITE = "1"
    $env:HF_HUB_OFFLINE = "1"
    $env:TRANSFORMERS_OFFLINE = "1"
    $env:CUDA_VISIBLE_DEVICES = [string]$preflight.gpu[0]
    $resolvedPython = (Get-Command $Python).Source
    $runtimeBin = Split-Path -Parent $resolvedPython
    $env:PATH = "$runtimeBin;$(Join-Path $runtimeBin 'Scripts');$(Join-Path $runtimeBin 'Library\bin');$($prior['PATH'])"
    Set-Location -LiteralPath $runtimeWorkdir
    Write-Host "Source $ExpectedSourceSha"
    Write-Host "UI source: $env:SD_UI_PATH"
    Write-Host "Opening loopback evaluator on http://127.0.0.1:$Port"
    Write-Host "Existing model/config directories are used. Select classic SD1.x in app settings; no model substitution is performed."
    Write-Host "Press Ctrl+C in this window to stop this evaluator."
    Invoke-Checked $Python @("-m", "uvicorn", "main:server_api", "--app-dir", $env:SD_UI_PATH, "--host", "127.0.0.1", "--port", [string]$Port)
} finally {
    foreach ($name in $variables) { [Environment]::SetEnvironmentVariable($name, $prior[$name], "Process") }
    Set-Location -LiteralPath $oldLocation.Path
}
