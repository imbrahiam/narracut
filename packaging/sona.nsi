; Sona installer for Windows: per-user (no administrator), installs to
; %LOCALAPPDATA%\Programs\Sona, adds shortcuts and a Programs and Features
; entry with an uninstaller. Build from the repo root, after PyInstaller:
;   makensis /DARCH=x64 /DVERSION=0.2.20 /DVERSION4=0.2.20.0 /DROOT=<repo> packaging/sona.nsi

Unicode true

!ifndef ARCH
  !define ARCH "x64"
!endif
!ifndef VERSION
  !define VERSION "0.0.0"
!endif
!ifndef VERSION4
  !define VERSION4 "0.0.0.0"
!endif
!ifndef ROOT
  !define ROOT "."
!endif

Name "Sona"
OutFile "${ROOT}\Sona-Setup-windows-${ARCH}.exe"
InstallDir "$LOCALAPPDATA\Programs\Sona"
InstallDirRegKey HKCU "Software\Sona" "InstallDir"
RequestExecutionLevel user
ShowInstDetails show

VIProductVersion "${VERSION4}"
VIAddVersionKey "ProductName" "Sona"
VIAddVersionKey "CompanyName" "Brahiam"
VIAddVersionKey "FileDescription" "Instalador de Sona"
VIAddVersionKey "LegalCopyright" "Brahiam"
VIAddVersionKey "FileVersion" "${VERSION}"

!include "MUI2.nsh"
!include "FileFunc.nsh"

!define MUI_ABORTWARNING
!define MUI_ICON "${ROOT}\narracut\studio\ui\sona.ico"
!define MUI_UNICON "${ROOT}\narracut\studio\ui\sona.ico"
!define MUI_FINISHPAGE_RUN "$INSTDIR\Sona.exe"
!define MUI_FINISHPAGE_RUN_TEXT "Abrir Sona"

!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES

!insertmacro MUI_LANGUAGE "Spanish"
!insertmacro MUI_LANGUAGE "English"

Section "Sona" SecMain
    ; A running Sona (and its WebEngine helpers) locks the installed files.
    nsExec::ExecToLog 'taskkill /F /IM Sona.exe'
    nsExec::ExecToLog 'taskkill /F /IM QtWebEngineProcess.exe'
    Sleep 500

    SetOutPath "$INSTDIR"
    File /r "${ROOT}\dist\Sona\*.*"

    CreateDirectory "$SMPROGRAMS\Sona"
    CreateShortcut "$SMPROGRAMS\Sona\Sona.lnk" "$INSTDIR\Sona.exe" "" "$INSTDIR\Sona.exe" 0 SW_SHOWNORMAL "" "Sona"
    CreateShortcut "$DESKTOP\Sona.lnk" "$INSTDIR\Sona.exe" "" "$INSTDIR\Sona.exe" 0 SW_SHOWNORMAL "" "Sona"

    WriteUninstaller "$INSTDIR\uninstall.exe"

    ${GetSize} "$INSTDIR" "/S=0K" $0 $1 $2
    WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\Sona" "DisplayName" "Sona"
    WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\Sona" "DisplayVersion" "${VERSION}"
    WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\Sona" "Publisher" "Brahiam"
    WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\Sona" "InstallLocation" "$INSTDIR"
    WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\Sona" "DisplayIcon" "$INSTDIR\Sona.exe"
    WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\Sona" "UninstallString" '"$INSTDIR\uninstall.exe"'
    WriteRegDWORD HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\Sona" "EstimatedSize" $0
    WriteRegDWORD HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\Sona" "NoModify" 1
    WriteRegDWORD HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\Sona" "NoRepair" 1
    WriteRegStr HKCU "Software\Sona" "InstallDir" "$INSTDIR"
SectionEnd

Section "Uninstall"
    nsExec::ExecToLog 'taskkill /F /IM Sona.exe'
    nsExec::ExecToLog 'taskkill /F /IM QtWebEngineProcess.exe'
    Sleep 500

    Delete "$DESKTOP\Sona.lnk"
    Delete "$SMPROGRAMS\Sona\Sona.lnk"
    RMDir "$SMPROGRAMS\Sona"

    DeleteRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\Sona"
    DeleteRegKey HKCU "Software\Sona"

    RMDir /r "$INSTDIR"
SectionEnd
