<#
.SYNOPSIS
Run ChunkXRay end-to-end on the OrbitKV v2.4 synthetic demo corpus.

.PARAMETER MockEmbeddings
Use zero-download HashEmbedder instead of local ONNX embeddings.
#>
param(
    [switch]$MockEmbeddings
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$VenvExe = Join-Path $RepoRoot ".venv\Scripts\chunkxray.exe"
$ChunkXRay = if (Test-Path $VenvExe) { $VenvExe } else { "chunkxray" }

$DocsPath = ".\examples\demo_corpus\docs"
$EvalPath = ".\examples\demo_corpus\eval.yaml"
$JsonOut = ".\tmp\demo_report.json"
$HtmlOut = ".\tmp\xray_report.html"
$WebJsonOut = ".\web\public\demo-xray.json"

$ExtraFlags = @()
if ($MockEmbeddings) {
    $ExtraFlags += "--mock-embeddings"
}

Push-Location $RepoRoot
try {
    New-Item -ItemType Directory -Force -Path ".\tmp" | Out-Null
    New-Item -ItemType Directory -Force -Path ".\web\public" | Out-Null

    Write-Host "`n=== [1/4] Inspecting Synthetic Corpus (Markdown + PDF) ===" -ForegroundColor Cyan
    & $ChunkXRay inspect $DocsPath
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "`n=== [2/4] Auditing Structural Chunking Damage ===" -ForegroundColor Cyan
    & $ChunkXRay audit $DocsPath --chunk-size 320 --overlap 40 --show-events
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "`n=== [3/4] Diagnosing Naive Fixed + BM25 Failures ===" -ForegroundColor Cyan
    & $ChunkXRay diagnose $DocsPath $EvalPath `
        --strategy fixed `
        --retriever bm25 `
        --top-k 3 `
        --chunk-size 320 `
        --overlap 40 `
        @ExtraFlags
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "`n=== [4/4] Running 4x3 Chunker x Retriever Matrix + HTML X-Ray ===" -ForegroundColor Cyan
    & $ChunkXRay compare $DocsPath $EvalPath `
        --strategies fixed,recursive,sentence,structure `
        --retrievers bm25,dense,hybrid `
        --chunk-size 320 `
        --overlap 40 `
        --top-k 3 `
        --json-out $JsonOut `
        --html-out $HtmlOut `
        --web-json-out $WebJsonOut `
        @ExtraFlags
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    $ResolvedHtml = (Resolve-Path $HtmlOut).Path
    $ResolvedJson = (Resolve-Path $JsonOut).Path
    $ResolvedWebJson = (Resolve-Path $WebJsonOut).Path
    Write-Host "`nDemo completed cleanly!" -ForegroundColor Green
    Write-Host "JSON Report : $ResolvedJson"
    Write-Host "HTML X-Ray  : $ResolvedHtml"
    Write-Host "Web Bundle  : $ResolvedWebJson"
    Write-Host "Double-click xray_report.html in Explorer or open it in Chrome/Edge."
}
finally {
    Pop-Location
}
