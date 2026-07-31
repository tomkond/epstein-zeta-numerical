<#
.SYNOPSIS
Configure and build the CUDA executable with CMake on Windows.

.EXAMPLE
.\scripts\build.ps1 -CudaArchitecture 89 -Configuration Release
#>
param(
    [string]$BuildDirectory = "build",
    [string]$CudaArchitecture = "75",
    [ValidateSet("Release", "RelWithDebInfo", "Debug")]
    [string]$Configuration = "Release"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot

cmake -S $Root -B (Join-Path $Root $BuildDirectory) `
    "-DCMAKE_BUILD_TYPE=$Configuration" `
    "-DCMAKE_CUDA_ARCHITECTURES=$CudaArchitecture"
if ($LASTEXITCODE -ne 0) {
    throw "CMake configuration failed with exit code $LASTEXITCODE."
}

cmake --build (Join-Path $Root $BuildDirectory) `
    --config $Configuration --parallel
if ($LASTEXITCODE -ne 0) {
    throw "CMake build failed with exit code $LASTEXITCODE."
}
