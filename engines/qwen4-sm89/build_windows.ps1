<#
.SYNOPSIS
  Zero-dependency single-binary Windows build script for qwen4-native.exe (Ada sm_89).
  - Compiles standalone Ada sm_89 CUDA kernels (kernels/qwen4_sm89*.cu) via WSL2 nvcc -> PTX/cubin.
  - Embeds PTX/cubin as a C byte array (build/kernels_sm89_ptx.h) with ZERO cudart/cublas DLLs.
  - Compiles qwen4-native.exe & 5 C++20 unit test suites using native Windows llvm-mingw clang++
    with -O3 -march=alderlake -mavx2 -mfma -mavxvnni (C++20, Win32 API, WinSock2, dynamic nvcuda.dll).

.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File .\build_windows.ps1 -RunTests
#>

[CmdletBinding()]
param(
    [string]$ClangExe   = "clang++.exe",
    [string]$PythonExe  = "python.exe",
    [string]$WslDistro  = "Ubuntu",
    [string]$WslUser    = "",
    [string]$BuildDir   = "",
    [switch]$UseCubin,
    [switch]$ReusePtx,
    [switch]$SkipCuda,
    [switch]$SkipTests,
    [switch]$RunTests
)

$ErrorActionPreference = "Stop"
$ProgressPreference    = "SilentlyContinue"

$EngineDir = (Resolve-Path $PSScriptRoot).Path
if ([string]::IsNullOrWhiteSpace($BuildDir)) {
    $BuildDir = Join-Path $EngineDir "build"
}
if (-not (Test-Path $BuildDir)) {
    New-Item -ItemType Directory -Path $BuildDir -Force | Out-Null
}
$BuildDir = (Resolve-Path $BuildDir).Path

function Resolve-Tool {
    param([string]$Candidate, [string]$Label)
    if (Test-Path $Candidate) { return (Resolve-Path $Candidate).Path }
    $cmd = Get-Command $Candidate -ErrorAction SilentlyContinue
    if ($null -ne $cmd) { return $cmd.Source }
    throw "$Label not found: $Candidate (pass -$Label or add it to PATH)"
}

function Convert-WinPathToWsl {
    param([string]$WinPath)
    if ($WinPath -match '^([A-Za-z]):\\(.*)$') {
        $drv  = $Matches[1].ToLowerInvariant()
        $rest = $Matches[2].Replace('\', '/')
        return "/mnt/$drv/$rest"
    }
    throw "Cannot convert path to WSL mount path: $WinPath"
}

$ClangExe  = Resolve-Tool $ClangExe "ClangExe"
$PythonExe = Resolve-Tool $PythonExe "PythonExe"

$PtxHdrFile = Join-Path $BuildDir "kernels_sm89_ptx.h"
$ExtraDefs  = @()

if ($ReusePtx) {
    if (-not (Test-Path $PtxHdrFile)) { throw "-ReusePtx set but $PtxHdrFile does not exist!" }
    Write-Host "[1-2/4] Reusing existing embedded CUDA header ($PtxHdrFile)."
    $ExtraDefs += "-DQ4_HAS_EMBEDDED_PTX"
} elseif (-not $SkipCuda) {
    $WslEngine = Convert-WinPathToWsl $EngineDir
    $WslBuild  = Convert-WinPathToWsl $BuildDir
    $WslInc    = "$WslEngine/include"
    $nvccMode  = if ($UseCubin) { "--cubin" } else { "-ptx" }
    $outExt    = if ($UseCubin) { "cubin" } else { "ptx" }

    $CuSpecs = @(
        @{ Name = "qwen4_sm89";        Sym = "kQwen4Sm89Ptx";       Required = $true  },
        @{ Name = "qwen4_sm89_soa";    Sym = "kQwen4Sm89SoaPtx";    Required = $false },
        @{ Name = "qwen4_sm89_fused";  Sym = "kQwen4Sm89FusedPtx";  Required = $false },
        @{ Name = "qwen4_sm89_bf16tc"; Sym = "kQwen4Sm89Bf16TcPtx"; Required = $false }
    )

    Write-Host "[1/4] Compiling standalone sm_89 $outExt modules via WSL2 ($WslDistro) nvcc..."
    $EmbedArgs = @($PtxHdrFile)
    foreach ($spec in $CuSpecs) {
        $winCu = Join-Path $EngineDir ("kernels\" + $spec.Name + ".cu")
        if (-not (Test-Path $winCu)) {
            if ($spec.Required) { throw "Required CUDA source missing: $winCu" }
            continue
        }
        $wslCu   = "$WslEngine/kernels/$($spec.Name).cu"
        $winOut  = Join-Path $BuildDir ($spec.Name + "." + $outExt)
        $wslOut  = "$WslBuild/$($spec.Name).$outExt"
        $nvccFlags = @("-arch=sm_89", $nvccMode, "-O3", "-std=c++17", "-I$WslInc", $wslCu, "-o", $wslOut)
        if (-not $UseCubin) { $nvccFlags = @("-arch=sm_89", $nvccMode, "-O3", "-std=c++17", "-lineinfo", "-I$WslInc", $wslCu, "-o", $wslOut) }
        $wslArgs = @("-d", $WslDistro)
        if (-not [string]::IsNullOrWhiteSpace($WslUser)) { $wslArgs += @("-u", $WslUser) }
        $wslArgs += @("--", "nvcc") + $nvccFlags
        & wsl.exe @wslArgs
        if ($LASTEXITCODE -ne 0) {
            throw "WSL2 nvcc failed on $($spec.Name).cu with exit code $LASTEXITCODE"
        }
        if (-not (Test-Path $winOut)) {
            throw "Expected CUDA output missing: $winOut"
        }
        $ptxSize = (Get-Item $winOut).Length
        Write-Host ("      Generated {0} ({1:N0} bytes)" -f $winOut, $ptxSize)
        $EmbedArgs += "$($spec.Sym)=$winOut"
    }

    Write-Host "[2/4] Embedding sm_89 CUDA modules into C byte-array header ($PtxHdrFile)..."
    $pyCode = @"
import pathlib, sys
out = pathlib.Path(sys.argv[1])
specs = [arg.split('=', 1) for arg in sys.argv[2:]]
lines = [
    '#pragma once',
    '#include <cstdint>',
    '// Auto-generated standalone Ada sm_89 PTX/cubin modules (ZERO cudart/cublas DLLs)',
]
present = set()
for sym, path_str in specs:
    present.add(sym)
    ptx = pathlib.Path(path_str).read_bytes()
    lines.append(f'// {sym} ({len(ptx)} bytes)')
    lines.append(f'static const uint8_t {sym}Bytes[] = {{')
    data = ptx + b'\x00'
    for i in range(0, len(data), 16):
        lines.append('    ' + ', '.join(f'0x{b:02x}' for b in data[i:i+16]) + ',')
    lines.append('};')
    lines.append(f'static const char* const {sym} = reinterpret_cast<const char*>({sym}Bytes);')
for opt_sym in ('kQwen4Sm89SoaPtx', 'kQwen4Sm89FusedPtx', 'kQwen4Sm89Bf16TcPtx'):
    if opt_sym not in present:
        lines.append(f'static const char* const {opt_sym} = "";')
out.write_text('\n'.join(lines) + '\n', encoding='ascii')
"@
    & $PythonExe -c $pyCode @EmbedArgs
    if ($LASTEXITCODE -ne 0) {
        throw "PTX header embedding failed with exit code $LASTEXITCODE"
    }
    $ExtraDefs += "-DQ4_HAS_EMBEDDED_PTX"
} else {
    Write-Host "[1-2/4] Skipping CUDA PTX compilation (-SkipCuda set; CPU-only / external --ptx build)."
}

$CommonFlags = @(
    "-std=c++20",
    "-O3",
    "-static",
    "-march=alderlake",
    "-mavx2",
    "-mfma",
    "-mavxvnni",
    "-mbmi2",
    "-mf16c",
    "-pthread",
    "-Wall",
    "-Wextra",
    "-Wno-unused-parameter",
    "-I$EngineDir\include",
    "-I$BuildDir"
) + $ExtraDefs

$CoreSources = @(
    "$EngineDir\src\gguf.cpp",
    "$EngineDir\src\quant.cpp",
    "$EngineDir\src\tokenizer.cpp",
    "$EngineDir\src\ple_ngram.cpp",
    "$EngineDir\src\kv_cache.cpp",
    "$EngineDir\src\cuda_driver.cpp",
    "$EngineDir\src\ops_cpu.cpp",
    "$EngineDir\src\q4pack.cpp",
    "$EngineDir\src\cuda_graph.cpp",
    "$EngineDir\src\kv_cache_tiered.cpp",
    "$EngineDir\src\ple_ngram_iocp.cpp"
)
foreach ($optSrc in @("ops_cpu_avx2.cpp", "het_pool.cpp", "prefill_sched.cpp", "mtp_shortlist.cpp")) {
    $full = Join-Path $EngineDir ("src\" + $optSrc)
    if (Test-Path $full) { $CoreSources += $full }
}
$CoreSources += @(
    "$EngineDir\src\model.cpp",
    "$EngineDir\src\http_server.cpp"
)

$LinkFlags = @("-lws2_32", "-lkernel32", "-lpsapi")

$EngineExe = Join-Path $BuildDir "qwen4-native.exe"
Write-Host "[3/4] Compiling single-binary native engine -> $EngineExe"
$engineArgs = $CommonFlags + $CoreSources + @("$EngineDir\src\main.cpp", "-o", $EngineExe) + $LinkFlags
& $ClangExe @engineArgs
if ($LASTEXITCODE -ne 0) {
    throw "clang++ failed building qwen4-native.exe (exit $LASTEXITCODE)"
}

$exeItem = Get-Item $EngineExe
$exeHash = (Get-FileHash -Algorithm SHA256 $EngineExe).Hash.ToLowerInvariant()
Write-Host ("      Built {0} ({1:N0} bytes = {2:N2} MiB, SHA256={3})" -f $EngineExe, $exeItem.Length, ($exeItem.Length / 1MB), $exeHash)

$TestSpecs = @(
    @{ Name = "test_engine_unit"; Src = "$EngineDir\tests\test_engine_unit.cpp" },
    @{ Name = "test_q4pack";      Src = "$EngineDir\tests\test_q4pack.cpp" },
    @{ Name = "test_kv_tiered";   Src = "$EngineDir\tests\test_kv_tiered.cpp" },
    @{ Name = "test_het_pool";    Src = "$EngineDir\tests\test_het_pool.cpp" },
    @{ Name = "test_prefill_mtp"; Src = "$EngineDir\tests\test_prefill_mtp.cpp" }
)

$BuiltTests = @()
if (-not $SkipTests) {
    Write-Host "[4/4] Compiling offline C++20 unit test suites..."
    foreach ($ts in $TestSpecs) {
        if (-not (Test-Path $ts.Src)) { continue }
        $tExe = Join-Path $BuildDir ($ts.Name + ".exe")
        $tArgs = $CommonFlags + $CoreSources + @($ts.Src, "-o", $tExe) + $LinkFlags
        & $ClangExe @tArgs
        if ($LASTEXITCODE -ne 0) {
            throw "clang++ failed building $($ts.Name).exe (exit $LASTEXITCODE)"
        }
        Write-Host ("      Built {0} ({1:N0} bytes)" -f $tExe, (Get-Item $tExe).Length)
        $BuiltTests += $tExe
    }
}

if ($RunTests) {
    foreach ($tExe in $BuiltTests) {
        Write-Host "[TEST] Running $tExe..."
        & $tExe
        if ($LASTEXITCODE -ne 0) {
            throw "Unit test FAILED: $tExe (exit $LASTEXITCODE)"
        }
    }
    Write-Host "[TEST] ALL $($BuiltTests.Count) UNIT TEST SUITES PASSED!"
}
