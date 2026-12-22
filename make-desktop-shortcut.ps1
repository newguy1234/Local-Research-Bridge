# Creates the "Foliowick" shortcut on the Desktop and in the Start Menu.
# No admin rights needed. Idempotent: run it again any time to repair the shortcut.
#   powershell -ExecutionPolicy Bypass -File make-desktop-shortcut.ps1 [-AppDir <folder>] [-Json]
param(
    [string]$AppDir = $PSScriptRoot,
    [switch]$Json
)
$ErrorActionPreference = 'Stop'
try {
    if (-not $AppDir) { $AppDir = (Get-Location).Path }
    $AppDir = (Resolve-Path $AppDir).Path
    $launcher = Join-Path $AppDir 'Local Research Bridge.vbs'
    if (-not (Test-Path $launcher)) { throw "launcher not found: $launcher" }
    $icon = Join-Path $AppDir 'muse.ico'
    $shell = New-Object -ComObject WScript.Shell
    $made = @()
    foreach ($folder in @([Environment]::GetFolderPath('Desktop'),
                          (Join-Path ([Environment]::GetFolderPath('Programs')) ''))) {
        if (-not $folder) { continue }
        $linkPath = Join-Path $folder 'Foliowick.lnk'
        $link = $shell.CreateShortcut($linkPath)
        $link.TargetPath = Join-Path $env:SystemRoot 'System32\wscript.exe'
        $link.Arguments = '"' + $launcher + '"'
        $link.WorkingDirectory = $AppDir
        $link.Description = 'Start Foliowick'
        if (Test-Path $icon) { $link.IconLocation = "$icon,0" }
        $link.Save()
        $made += $linkPath
    }
    if ($Json) {
        @{ ok = $true; path = $made[0]; shortcuts = $made } | ConvertTo-Json -Compress
    } else {
        $made | ForEach-Object { Write-Host "Shortcut created: $_" }
    }
} catch {
    if ($Json) {
        @{ ok = $false; error = $_.Exception.Message } | ConvertTo-Json -Compress
    } else {
        Write-Host "Could not create the shortcut: $($_.Exception.Message)"
    }
    exit 1
}
