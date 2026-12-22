param([switch]$Finish, [switch]$Offline)
$ErrorActionPreference = "Stop"
$rev = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
$py = "..\venv-b\Scripts\python.exe"
$quant = ".\build-cpu\bin\Release\llama-quantize.exe"
$w = if ($env:B_WEIGHTS) { $env:B_WEIGHTS } else { "..\weights" }
$out = "..\course-data\results\B"
New-Item -ItemType Directory -Force -Path $w,$out | Out-Null
function Confirm-ModelStep {
    if ($LASTEXITCODE -ne 0) { throw "上一步失败，检查日志" }
}
function Get-ModelEntry($q,$file) {
    $item = Get-Item "$w\$file"
    [pscustomobject]@{
        quant=$q
        filename=$file
        model_sha256=(Get-FileHash $item.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        size_mib=($item.Length / 1MB).ToString("F6",[cultureinfo]::InvariantCulture)
        source_revision=$rev
    }
}
if (!$Finish) {
    if ((Test-Path "$w\f16.gguf") -or (Test-Path "$w\q4.gguf")) { throw "请用空的权重目录，勿覆盖已有模型" }
    if (!$Offline) {
        & "..\venv-b\Scripts\hf.exe" download Qwen/Qwen3-1.7B --revision $rev --local-dir "$w\hf"
        Confirm-ModelStep
    }
    & $py convert_hf_to_gguf.py "$w\hf" --outtype f16 --outfile "$w\f16.gguf"
    Confirm-ModelStep
    & $quant "$w\f16.gguf" "$w\q4.gguf" Q4_K_M
    Confirm-ModelStep
    $rows = @(Get-ModelEntry Q4_K_M q4.gguf; Get-ModelEntry F16 f16.gguf)
} else {
    $old = Import-Csv "$out\models.csv"
    $rows = @(Get-ModelEntry Q4_K_M q4.gguf; Get-ModelEntry F16 f16.gguf)
    foreach ($r in $rows) {
        $prev = @($old | Where-Object { $_.quant -eq $r.quant })
        if ($prev.Count -ne 1 -or $prev[0].source_revision -ne $rev -or $prev[0].model_sha256 -ne $r.model_sha256) { throw "清单不匹配" }
    }
    if (Test-Path "$w\q8.gguf") { throw "请检查已有 Q8，勿重复运行" }
    & $quant "$w\f16.gguf" "$w\q8.gguf" Q8_0
    Confirm-ModelStep
    $rows += Get-ModelEntry Q8_0 q8.gguf
}
$rows | Export-Csv "$out\models.csv" -NoTypeInformation -Encoding UTF8
Get-Content "$out\models.csv"
