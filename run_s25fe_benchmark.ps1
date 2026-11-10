param(
    [string]$Adb = "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe",
    [string]$Binary = "$PSScriptRoot\work\SaymTheon-android-arm64",
    [string]$Model = "$PSScriptRoot\model.gguf",
    [int]$Threads = 10,
    [int]$Context = 1024,
    [int]$Tokens = 128
)

$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath $Adb)) { throw "ADB not found: $Adb" }
if (-not (Test-Path -LiteralPath $Binary)) { throw "Binary not found: $Binary" }
if (-not (Test-Path -LiteralPath $Model)) { throw "Model not found: $Model" }

# Exynos 2400: CPUs 0-3 are A520 efficiency cores; CPUs 4-9 are A720/X4.
# Android's Toybox taskset expects a hexadecimal mask without a 0x prefix.
$performanceMask = '3f0'
& $Adb push $Binary /data/local/tmp/SaymTheon
& $Adb push $Model /data/local/tmp/model.gguf
& $Adb shell 'chmod 755 /data/local/tmp/SaymTheon'
& $Adb shell "taskset $performanceMask /data/local/tmp/SaymTheon /data/local/tmp/model.gguf --ctx $Context --threads $Threads --benchmark --max-tokens $Tokens"
