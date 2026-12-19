<#
Installs or updates Sona on Windows for the current user, no administrator needed.

    powershell -ExecutionPolicy Bypass -File install-windows.ps1                 # latest release
    powershell -ExecutionPolicy Bypass -File install-windows.ps1 -Zip Sona.zip   # a downloaded zip
    powershell -ExecutionPolicy Bypass -File install-windows.ps1 -Version v0.2.7

It closes a running Sona, installs into %LOCALAPPDATA%\Programs\Sona, removes the
"downloaded from the internet" mark so SmartScreen does not block the bundled DLLs,
adds Start menu and desktop shortcuts, and runs the packaged smoke test.
#>
param(
    [string]$Zip = "",
    [string]$Version = "latest",
    [string]$Repo = "imbrahiam/narracut"
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$arch = if ($env:PROCESSOR_ARCHITECTURE -eq "ARM64") { "arm64" } else { "x64" }
$asset = "Sona-windows-$arch.zip"
$target = Join-Path $env:LOCALAPPDATA "Programs\Sona"
$work = Join-Path $env:TEMP ("sona-install-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $work | Out-Null

try {
    if (-not $Zip) {
        $Zip = Join-Path $work $asset
        $gh = Get-Command gh -ErrorAction SilentlyContinue
        if ($gh) {
            # The repository is private: gh carries the signed-in GitHub account.
            $tag = if ($Version -eq "latest") { @() } else { @($Version) }
            & gh release download @tag --repo $Repo --pattern $asset --dir $work --clobber
            if ($LASTEXITCODE -ne 0) { throw "No se pudo descargar $asset con gh (¿sesión de GitHub iniciada?)." }
        } else {
            $path = if ($Version -eq "latest") { "latest/download" } else { "download/$Version" }
            Invoke-WebRequest -Uri "https://github.com/$Repo/releases/$path/$asset" -OutFile $Zip
        }
    }
    if (-not (Test-Path $Zip)) { throw "No existe $Zip." }

    Write-Host "Cerrando Sona si está abierta..."
    Get-Process Sona -ErrorAction SilentlyContinue | ForEach-Object {
        $_.CloseMainWindow() | Out-Null
        if (-not $_.WaitForExit(8000)) { $_ | Stop-Process -Force }
    }

    Write-Host "Instalando en $target..."
    Expand-Archive -Path $Zip -DestinationPath $work -Force
    $fresh = Join-Path $work "Sona"
    if (-not (Test-Path (Join-Path $fresh "Sona.exe"))) { throw "El zip no contiene Sona\Sona.exe." }
    Get-ChildItem -Recurse -File $fresh | Unblock-File
    if (Test-Path $target) { Remove-Item -Recurse -Force $target }
    New-Item -ItemType Directory -Force -Path (Split-Path $target) | Out-Null
    Move-Item $fresh $target

    $exe = Join-Path $target "Sona.exe"
    $shell = New-Object -ComObject WScript.Shell
    foreach ($folder in @([Environment]::GetFolderPath("Programs"), [Environment]::GetFolderPath("Desktop"))) {
        $link = $shell.CreateShortcut((Join-Path $folder "Sona.lnk"))
        $link.TargetPath = $exe
        $link.WorkingDirectory = $target
        $link.IconLocation = "$exe,0"
        $link.Save()
    }

    $check = Start-Process -FilePath $exe -ArgumentList "--check" -Wait -PassThru -WindowStyle Hidden
    if ($check.ExitCode -ne 0) { throw "La prueba de arranque falló (código $($check.ExitCode))." }
    Write-Host "Sona instalada en $target. Ábrela desde Inicio o el escritorio."
} finally {
    Remove-Item -Recurse -Force $work -ErrorAction SilentlyContinue
}
