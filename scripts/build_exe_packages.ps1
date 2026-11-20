<#
.SYNOPSIS
  Build standalone Windows EXE packages for AntennaAgent:
    1) Lite (single-file EXE on Desktop, excludes torch/chromadb/sentence-transformers)
    2) Full (portable --onedir EXE bundle on Desktop, includes torch/chromadb/sentence-transformers + offline E5 model)
#>
param(
    [ValidateSet("lite", "full", "all")]
    [string]$Target = "all",
    [string]$LiteOutputDir = ([Environment]::GetFolderPath("Desktop")),
    [string]$FullOutputDir = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
if (-not $FullOutputDir) {
    $FullOutputDir = Join-Path $RepoRoot "dist_packages"
}
$BuildRoot = Join-Path $RepoRoot ".build_pkg"
$VenvLite = Join-Path $BuildRoot "venv-lite"
$PyInstallerExe = Join-Path $VenvLite "Scripts\pyinstaller.exe"
$EntryScript = Join-Path $RepoRoot "src\antenna_agent\desktop_entry.py"

if (-not (Test-Path $PyInstallerExe)) {
    throw "PyInstaller not found at $PyInstallerExe. Please create $VenvLite first."
}

$CommonData = @(
    "--add-data", "$RepoRoot\src\antenna_agent\ui\static;antenna_agent\ui\static",
    "--add-data", "$RepoRoot\src\antenna_agent\data\demo;antenna_agent\data\demo",
    "--add-data", "$RepoRoot\src\antenna_agent\knowledge\data;antenna_agent\knowledge\data",
    "--collect-submodules", "antenna_agent",
    "--collect-submodules", "uvicorn",
    "--hidden-import", "uvicorn.logging",
    "--hidden-import", "uvicorn.loops.auto",
    "--hidden-import", "uvicorn.protocols.http.auto",
    "--hidden-import", "uvicorn.protocols.websockets.auto",
    "--hidden-import", "uvicorn.lifespan.on",
    "--hidden-import", "langchain_text_splitters",
    "--hidden-import", "langchain_core.documents",
    "--hidden-import", "langgraph.checkpoint.sqlite",
    "--hidden-import", "pypdf",
    "--hidden-import", "reportlab.platypus"
)

if ($Target -eq "lite" -or $Target -eq "all") {
    Write-Host "=== Building AntennaAgent_Lite.exe (Minimal Single-File EXE) ===" -ForegroundColor Cyan
    $LiteWork = Join-Path $BuildRoot "work-lite"
    $LiteDist = Join-Path $BuildRoot "dist-lite"
    $LiteSpec = Join-Path $BuildRoot "spec-lite"
    New-Item -ItemType Directory -Force $LiteWork, $LiteDist, $LiteSpec | Out-Null

    $liteArgs = @(
        "--noconfirm", "--clean", "--onefile", "--noconsole",
        "--name", "AntennaAgent_Lite",
        "--paths", "$RepoRoot\src",
        "--workpath", $LiteWork,
        "--distpath", $LiteDist,
        "--specpath", $LiteSpec,
        "--exclude-module", "torch",
        "--exclude-module", "chromadb",
        "--exclude-module", "sentence_transformers",
        "--exclude-module", "transformers",
        "--exclude-module", "docling",
        "--exclude-module", "matplotlib",
        "--exclude-module", "tkinter",
        "--exclude-module", "pytest"
    ) + $CommonData + @($EntryScript)

    & $PyInstallerExe @liteArgs
    if ($LASTEXITCODE -ne 0) { throw "Lite build failed with exit code $LASTEXITCODE" }

    $srcLite = Join-Path $LiteDist "AntennaAgent_Lite.exe"
    New-Item -ItemType Directory -Force $LiteOutputDir | Out-Null
    $dstLite = Join-Path $LiteOutputDir "AntennaAgent_Lite.exe"
    Copy-Item $srcLite $dstLite -Force
    $sizeMB = [math]::Round((Get-Item $dstLite).Length / 1MB, 2)
    Write-Host "Lite EXE ready: $dstLite ($sizeMB MB)" -ForegroundColor Green
}

if ($Target -eq "full" -or $Target -eq "all") {
    Write-Host "=== Building AntennaAgent_Full (Portable Full EXE Bundle + Offline E5) ===" -ForegroundColor Cyan
    $FullWork = Join-Path $BuildRoot "work-full"
    $FullDist = Join-Path $BuildRoot "dist-full"
    $FullSpec = Join-Path $BuildRoot "spec-full"
    New-Item -ItemType Directory -Force $FullWork, $FullDist, $FullSpec | Out-Null

    $AgentSite = Join-Path $RepoRoot ".venv-agent\Lib\site-packages"
    $prevPyPath = $env:PYTHONPATH
    $env:PYTHONPATH = "$RepoRoot\src;$AgentSite"
    $fullArgs = @(
        "--noconfirm", "--clean", "--onedir", "--noconsole",
        "--name", "AntennaAgent_Full",
        "--paths", "$RepoRoot\src",
        "--paths", $AgentSite,
        "--workpath", $FullWork,
        "--distpath", $FullDist,
        "--specpath", $FullSpec,
        "--collect-all", "chromadb",
        "--collect-all", "sentence_transformers",
        "--collect-all", "onnxruntime",
        "--collect-all", "tokenizers",
        "--collect-all", "safetensors",
        "--copy-metadata", "torch",
        "--copy-metadata", "transformers",
        "--copy-metadata", "sentence-transformers",
        "--copy-metadata", "huggingface-hub",
        "--copy-metadata", "chromadb",
        "--copy-metadata", "tokenizers",
        "--copy-metadata", "safetensors",
        "--copy-metadata", "tqdm",
        "--copy-metadata", "regex",
        "--copy-metadata", "requests",
        "--copy-metadata", "packaging",
        "--copy-metadata", "filelock",
        "--copy-metadata", "numpy",
        "--hidden-import", "chromadb.telemetry.product.posthog",
        "--hidden-import", "chromadb.api.rust",
        "--hidden-import", "chromadb.migrations.embeddings_queue",
        "--exclude-module", "docling",
        "--exclude-module", "tkinter",
        "--exclude-module", "pytest"
    ) + $CommonData + @($EntryScript)

    try {
        & $PyInstallerExe @fullArgs
        if ($LASTEXITCODE -ne 0) { throw "Full build failed with exit code $LASTEXITCODE" }
    } finally {
        $env:PYTHONPATH = $prevPyPath
    }

    $srcFullDir = Join-Path $FullDist "AntennaAgent_Full"
    New-Item -ItemType Directory -Force $FullOutputDir | Out-Null
    $dstFullDir = Join-Path $FullOutputDir "AntennaAgent_Full"
    if (Test-Path $dstFullDir) {
        Remove-Item $dstFullDir -Recurse -Force
    }
    Copy-Item $srcFullDir $dstFullDir -Recurse -Force

    # Bundle offline E5 model weights into AntennaAgent_Full\models\hf_models
    $e5Src = Join-Path $RepoRoot ".cache\hf_models"
    if (Test-Path $e5Src) {
        $e5Dst = Join-Path $dstFullDir "models\hf_models"
        New-Item -ItemType Directory -Force $e5Dst | Out-Null
        Copy-Item "$e5Src\*" $e5Dst -Recurse -Force
    }

    $totalBytes = (Get-ChildItem $dstFullDir -Recurse -File | Measure-Object -Property Length -Sum).Sum
    $totalMB = [math]::Round($totalBytes / 1MB, 2)
    Write-Host "Full EXE bundle ready: $dstFullDir\AntennaAgent_Full.exe (total $totalMB MB)" -ForegroundColor Green
}
