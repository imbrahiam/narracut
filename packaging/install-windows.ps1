<#
Installs or updates Sona on Windows for the current user, no administrator needed.

    powershell -ExecutionPolicy Bypass -File install-windows.ps1                 # latest release
    powershell -ExecutionPolicy Bypass -File install-windows.ps1 -Zip Sona.zip   # a downloaded zip
    powershell -ExecutionPolicy Bypass -File install-windows.ps1 -Version v0.2.7
    powershell -ExecutionPolicy Bypass -File install-windows.ps1 -Code "https://sona.brahiam.com#clave"

With -Code it downloads from the collaboration relay instead of GitHub (the code of
an invitation is enough, no GitHub account) and Sona later updates itself from there.

It closes a running Sona, installs into %LOCALAPPDATA%\Programs\Sona, removes the
"downloaded from the internet" mark so SmartScreen does not block the bundled DLLs,
adds Start menu and desktop shortcuts, and runs the packaged smoke test.
#>
param(
    [string]$Code = "",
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
    if (-not $Zip -and $Code) {
        $relay, $token = $Code.Trim().Split("#", 2)
        $relay = $relay.TrimEnd("/")
        $headers = @{ Authorization = "Bearer $token" }
        $manifest = Invoke-RestMethod -Uri "$relay/v1/app" -Headers $headers
        $entry = $manifest.files.$asset
        if (-not $entry) { throw "El servidor no tiene $asset." }
        Write-Host "Descargando Sona $($manifest.version)..."
        $Zip = Join-Path $work $asset
        Invoke-WebRequest -Uri "$relay/v1/app/$asset" -Headers $headers -OutFile $Zip
        if ((Get-FileHash -Algorithm SHA256 $Zip).Hash.ToLower() -ne $entry.sha256) { throw "La descarga no coincide con la del servidor." }
        # Sona updates itself from the same place afterwards.
        $home2 = Join-Path $env:USERPROFILE ".narracut\studio"
        New-Item -ItemType Directory -Force -Path $home2 | Out-Null
        [IO.File]::WriteAllText((Join-Path $home2 "actualizaciones.json"), (@{ url = $relay; token = $token } | ConvertTo-Json -Compress))
    }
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
    # WebEngine helpers outlive the main window and lock the installed DLLs.
    Get-Process QtWebEngineProcess -ErrorAction SilentlyContinue |
        Where-Object { $_.Path -and $_.Path.StartsWith($target) } |
        Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep -Milliseconds 400

    Write-Host "Instalando en $target..."
    Expand-Archive -Path $Zip -DestinationPath $work -Force
    $fresh = Join-Path $work "Sona"
    if (-not (Test-Path (Join-Path $fresh "Sona.exe"))) { throw "El zip no contiene Sona\Sona.exe." }
    Get-ChildItem -Recurse -File $fresh | Unblock-File
    $removed = $false
    for ($attempt = 0; $attempt -lt 16 -and -not $removed; $attempt++) {
        if (-not (Test-Path $target)) { $removed = $true; break }
        Remove-Item -Recurse -Force $target -ErrorAction SilentlyContinue
        if (-not (Test-Path $target)) { $removed = $true; break }
        Start-Sleep -Milliseconds 300
    }
    if (-not $removed) { throw "No se pudo borrar la instalación anterior de Sona. Cierra Sona por completo (también desde el Administrador de tareas) y vuelve a ejecutar." }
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

    # Register in Apps / Programs and Features so Sona can be uninstalled from Windows.
    $uninstallScript = @'
param([string]$Target = "")
$ErrorActionPreference = "SilentlyContinue"
$copy = Join-Path $env:TEMP "sona-uninstall.ps1"
if (-not $Target) { $Target = Split-Path $PSCommandPath }
if ($PSCommandPath -ne $copy) {
    Copy-Item $PSCommandPath $copy -Force
    Start-Process powershell.exe -ArgumentList "-NoProfile", "-ExecutionPolicy", "Bypass", "-WindowStyle", "Hidden", "-File", $copy, "-Target", $Target
    exit
}
Get-Process Sona, QtWebEngineProcess -ErrorAction SilentlyContinue |
    Where-Object { $_.Path -and $_.Path.StartsWith($Target) } |
    Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Milliseconds 400
foreach ($folder in @([Environment]::GetFolderPath("Programs"), [Environment]::GetFolderPath("Desktop"))) {
    Remove-Item (Join-Path (Join-Path $folder "Sona") "Sona.lnk") -Force -ErrorAction SilentlyContinue
    Remove-Item (Join-Path $folder "Sona.lnk") -Force -ErrorAction SilentlyContinue
}
Remove-Item (Join-Path [Environment]::GetFolderPath("Programs") "Sona") -Recurse -Force -ErrorAction SilentlyContinue
Remove-Item "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\Sona" -Recurse -Force -ErrorAction SilentlyContinue
for ($i = 0; $i -lt 16; $i++) {
    if (-not (Test-Path $Target)) { break }
    Remove-Item -Recurse -Force $Target -ErrorAction SilentlyContinue
    Start-Sleep -Milliseconds 300
}
Remove-Item $PSCommandPath -Force -ErrorAction SilentlyContinue
'@
    $uninstallPs1 = Join-Path $target "uninstall.ps1"
    [IO.File]::WriteAllText($uninstallPs1, $uninstallScript)
    $key = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\Sona"
    New-Item -Force -Path $key | Out-Null
    $stamp = Get-ChildItem -Recurse -File $target -Filter VERSION |
        Where-Object { $_.FullName -like "*narracut\studio\VERSION*" } | Select-Object -First 1
    $props = @{
        DisplayName     = "Sona"
        Publisher       = "Brahiam"
        InstallLocation = $target
        DisplayIcon     = $exe
        UninstallString = "powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$uninstallPs1`""
        EstimatedSize   = [int]((Get-ChildItem -Recurse -File $target | Measure-Object Length -Sum).Sum / 1KB)
        NoModify        = 1
        NoRepair        = 1
    }
    if ($stamp) { $props.DisplayVersion = (Get-Content $stamp.FullName -Raw).Trim() }
    foreach ($name in $props.Keys) { New-ItemProperty -Path $key -Name $name -Value $props[$name] -Force | Out-Null }

    Write-Host "Sona instalada en $target. Ábrela desde Inicio o el escritorio."
} finally {
    Remove-Item -Recurse -Force $work -ErrorAction SilentlyContinue
}
