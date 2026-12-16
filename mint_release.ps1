<#
.SYNOPSIS
    Safe local helper to export Project Glasswing into an isolated standalone Git
    repository ready for GitHub publishing and Zenodo DOI minting.
    NEVER pushes to GitHub or creates remote repositories automatically!
#>
param(
    [string]$TargetDir = "C:\glasswing-neural-crystallography",
    [string]$RepoName = "glasswing"
)

$ErrorActionPreference = "Stop"
$SourceDir = $PSScriptRoot

Write-Host "[1/4] Running full offline verification gate (verify_repo.py)..." -ForegroundColor Cyan
$env:PYTHONDONTWRITEBYTECODE = "1"
python -O -B (Join-Path $SourceDir "verify_repo.py")
if ($LASTEXITCODE -ne 0) {
    throw "verify_repo.py failed! Fix errors before exporting."
}

if (Test-Path $TargetDir) {
    throw "TargetDir '$TargetDir' already exists. Remove it or pass a different -TargetDir to avoid overwriting."
}

Write-Host "[2/4] Copying verified clean tree to $TargetDir ..." -ForegroundColor Cyan
Copy-Item -Path $SourceDir -Destination $TargetDir -Recurse -Force

Write-Host "[3/4] Initializing isolated local Git repository (branch: main)..." -ForegroundColor Cyan
Push-Location $TargetDir
try {
    git init -b main | Out-Null
    git add -A
    git commit -m "Project Glasswing v1.0.0: Neural Crystallography Across Five Paradigms (25M-763B)" | Out-Null
    git status -s
} finally {
    Pop-Location
}

Write-Host ""
Write-Host "[4/4] LOCAL STANDALONE REPO READY AT: $TargetDir" -ForegroundColor Green
Write-Host "Nothing has been pushed externally. When you are ready to publish & mint a Zenodo DOI:" -ForegroundColor Yellow
Write-Host ""
Write-Host "  cd $TargetDir"
Write-Host "  gh repo create $RepoName --public --source=. --remote=origin --push"
Write-Host "  # Enable Zenodo GitHub integration at https://zenodo.org/account/settings/github/"
Write-Host "  git tag -a v1.0.0 -m 'Project Glasswing v1.0.0 -- Neural Crystallography Across Five Paradigms'"
Write-Host "  git push origin v1.0.0"
Write-Host "  gh release create v1.0.0 paper/v3_0/glasswing_v3_0_preprint.pdf MANIFEST.sha256 --title 'Project Glasswing v1.0.0' --notes-file RELEASE_NOTES_v1_0_0.md"
Write-Host ""
