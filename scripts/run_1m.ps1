<#
.SYNOPSIS
Build and run the Epstein-zeta CUDA computation through T=1000000.

.DESCRIPTION
The script configures CMake, builds the Release executable, and runs the
numerical calculation with publication-oriented defaults. It is safe to run
again after interruption because the arithmetic checkpoint and zero caches are
reused.

.EXAMPLE
.\scripts\run_1m.ps1 -Zeros .\zeros.txt

.EXAMPLE
.\scripts\run_1m.ps1 -Zeros .\zeros.txt -CudaArchitecture 89 `
    -PythonExecutable "C:\Path\To\python.exe"
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$Zeros,

    [int]$ZeroColumn = 1,
    [string]$CudaArchitecture = "86",
    [string]$OutputDirectory = "epstein_numerics_1m",
    [string]$PythonExecutable = "python",
    [ValidateRange(10000, [long]::MaxValue)]
    [long]$ArithmeticChunk = 1000000,
    [switch]$FullCheck
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$BuildDirectory = Join-Path $ProjectRoot "build"

cmake -S $ProjectRoot -B $BuildDirectory `
    "-DCMAKE_BUILD_TYPE=Release" `
    "-DCMAKE_CUDA_ARCHITECTURES=$CudaArchitecture"
if ($LASTEXITCODE -ne 0) {
    throw "CMake configuration failed with exit code $LASTEXITCODE."
}

cmake --build $BuildDirectory --config Release -j
if ($LASTEXITCODE -ne 0) {
    throw "CMake build failed with exit code $LASTEXITCODE."
}

$Candidates = @(
    (Join-Path $BuildDirectory "Release\epstein_figures.exe"),
    (Join-Path $BuildDirectory "epstein_figures.exe")
)
$Executable = $Candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $Executable) {
    throw "Could not locate epstein_figures.exe in the build directory."
}

$Arguments = @(
    "--zeros", $Zeros,
    "--zero-column", $ZeroColumn,
    "--tmin", 100,
    "--tmax", 1000000,
    "--sample-stride", 500,
    "--em-factor", 2.0,
    "--em-terms", 14,
    "--validation-factor", 2.5,
    "--validation-count", 32,
    "--zero-batch", 512,
    "--arith-chunk", $ArithmeticChunk,
    "--factor-threads", 256,
    "--factor-work", 8192,
    "--threads", 128,
    "--blocks-per-sm", 8,
    "--coefficient-check", 2000,
    "--out", $OutputDirectory,
    "--run-plots",
    "--python", $PythonExecutable
)
if ($FullCheck) {
    $Arguments += "--full-em-check"
}

& $Executable @Arguments
if ($LASTEXITCODE -ne 0) {
    throw "The numerical executable returned exit code $LASTEXITCODE."
}
