Unicode True
RequestExecutionLevel user
ManifestSupportedOS all
!include MUI2.nsh
!include x64.nsh
!include Sections.nsh
!include WinMessages.nsh

!ifdef SMOKE
  !define KEY "Software\ArcaneSetupSmoke\App"
  !define RUN "Software\ArcaneSetupSmoke\Run"
!else
  !define KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\ArcaneEngine"
  !define RUN "Software\Microsoft\Windows\CurrentVersion\Run"
!endif
!define CHECK "ArcaneEngineUpdateCheck"
!define HELPER "ArcaneSetupHelper.exe"
!if "${TARGET}" == "b70"
  !define GPU "Intel Arc Pro B70"
!else
  !define GPU "Intel Xe-LPG (experimental)"
!endif
Name "Arcane ${VERSION} for ${GPU}"
VIProductVersion "${VERSION}.0"
VIAddVersionKey /LANG=1033 "FileDescription" "Arcane Engine Setup for ${GPU}"
VIAddVersionKey /LANG=1033 "ProductName" "Arcane Engine"
VIAddVersionKey /LANG=1033 "FileVersion" "${VERSION}"
VIAddVersionKey /LANG=1033 "LegalCopyright" "Copyright 2026 Steve Seguin"
OutFile "${OUTPUT}"
SetCompressor /SOLID lzma
AllowSkipFiles off
ShowInstDetails show
!define MUI_ABORTWARNING
!define MUI_COMPONENTSPAGE_TEXT_TOP "Install Arcane for ${GPU} in $INSTDIR. Choose your preferences below."
!insertmacro MUI_PAGE_COMPONENTS
!insertmacro MUI_PAGE_INSTFILES
!define MUI_FINISHPAGE_TEXT "Arcane is installed in $INSTDIR.$\r$\n$\r$\nOpen a new terminal in that folder and run .\arcane.exe --help. Models and the Intel graphics driver are separate.$\r$\n$\r$\nRun Setup again to change your preferences."
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "English"

Section "Arcane engine and tokenizer (x64)" Engine
  SectionIn RO
  SetOutPath "$INSTDIR"
  File "${BIN}\arcane.exe"
  File "${BIN}\arcane_tokenizer.exe"
  Delete "$INSTDIR\arcane-build-provenance.json"
  !if /FileExists "${BIN}\arcane-build-provenance.json"
    File "${BIN}\arcane-build-provenance.json"
  !endif
  File "${BIN}\libmmd.dll"
  File "${BIN}\sycl9.dll"
  File "${BIN}\ur_win_proxy_loader.dll"
  File "${BIN}\ur_adapter_level_zero.dll"
  File "${BIN}\ur_adapter_level_zero_v2.dll"
  File "${BIN}\umf.dll"
  File "${BIN}\libhwloc-15.dll"
  File "${HELPERFILE}"
  File /oname=LICENSE.txt "..\..\..\LICENSE"
  File "..\..\include\loaders\UNICODE-NFC-LICENSE.txt"
  File /oname=Intel-EULA.rtf "${INTELLICENSE}"
  WriteUninstaller "$INSTDIR\Uninstall.exe"
  WriteRegStr HKCU "${KEY}" "DisplayName" "Arcane Engine for ${GPU}"
  WriteRegStr HKCU "${KEY}" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "${KEY}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${KEY}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
  WriteRegStr HKCU "${KEY}" "Target" "${TARGET}"
  Delete "$INSTDIR\b70_engine.exe"
  System::Call 'kernel32::CreateHardLinkW(w "$INSTDIR\b70_engine.exe", w "$INSTDIR\arcane.exe", p 0) i.r0'
  ${If} $0 == 0
    MessageBox MB_ICONSTOP|MB_OK "Could not create the compatibility link. Use an NTFS installation folder." /SD IDOK
    Abort
  ${EndIf}
SectionEnd

Section "Add Arcane to my user PATH" AddPath
SectionEnd
Section "Check GitHub for updates when I sign in" Updates
SectionEnd

!insertmacro MUI_FUNCTION_DESCRIPTION_BEGIN
  !insertmacro MUI_DESCRIPTION_TEXT ${Engine} "Installs the command-line engine and native tokenizer for this Windows account."
  !insertmacro MUI_DESCRIPTION_TEXT ${AddPath} "Run arcane from any new terminal. Uninstall removes only the entry Setup added."
  !insertmacro MUI_DESCRIPTION_TEXT ${Updates} "Checks GitHub releases at sign-in for this build. You decide whether to open the download page. No automatic installation."
!insertmacro MUI_FUNCTION_DESCRIPTION_END

!macro SetPath VALUE
  ClearErrors
  ExecWait '"$INSTDIR\${HELPER}" path "${KEY}" ${VALUE}' $0
  ${If} ${Errors}
  ${OrIf} $0 != 0
    MessageBox MB_ICONSTOP|MB_OK "Could not update the user PATH. Close other setup windows and try again." /SD IDOK
    Abort
  ${EndIf}
  SendMessage ${HWND_BROADCAST} ${WM_SETTINGCHANGE} 0 "STR:Environment" /TIMEOUT=2000
!macroend

Section -Preferences
  ${If} ${SectionIsSelected} ${AddPath}
    !insertmacro SetPath 1
    WriteRegDWORD HKCU "${KEY}" "PathEnabled" 1
  ${Else}
    !insertmacro SetPath 0
    WriteRegDWORD HKCU "${KEY}" "PathEnabled" 0
  ${EndIf}
  ${If} ${SectionIsSelected} ${Updates}
    WriteRegStr HKCU "${RUN}" "${CHECK}" '"$INSTDIR\${HELPER}" check ${TARGET} ${VERSION}'
    WriteRegDWORD HKCU "${KEY}" "UpdatesEnabled" 1
  ${Else}
    DeleteRegValue HKCU "${RUN}" "${CHECK}"
    WriteRegDWORD HKCU "${KEY}" "UpdatesEnabled" 0
  ${EndIf}
SectionEnd

Function .onInit
  ${IfNot} ${RunningX64}
    MessageBox MB_ICONSTOP|MB_OK "Arcane requires 64-bit Windows." /SD IDOK
    Abort
  ${EndIf}
  SetRegView 64
  !ifdef SMOKE
    StrCpy $INSTDIR "${SMOKE}\Arcane"
  !else
    StrCpy $INSTDIR "$LOCALAPPDATA\Programs\Arcane"
  !endif
  ReadRegStr $0 HKCU "${KEY}" "Target"
  ${If} $0 == ""
    ${If} ${FileExists} "$INSTDIR\*.*"
      MessageBox MB_ICONSTOP|MB_OK "The folder $INSTDIR is already in use. Move it before installing Arcane." /SD IDOK
      Abort
    ${EndIf}
  ${ElseIf} $0 != "${TARGET}"
    MessageBox MB_ICONSTOP|MB_OK "Uninstall the $0 edition before switching to ${TARGET}." /SD IDOK
    Abort
  ${Else}
    ReadRegDWORD $0 HKCU "${KEY}" "PathEnabled"
    ${If} $0 == 0
      !insertmacro UnselectSection ${AddPath}
    ${EndIf}
    ReadRegDWORD $0 HKCU "${KEY}" "UpdatesEnabled"
    ${If} $0 == 0
      !insertmacro UnselectSection ${Updates}
    ${EndIf}
  ${EndIf}
FunctionEnd

Section Uninstall
  SetRegView 64
  ReadRegStr $0 HKCU "${KEY}" "InstallLocation"
  ${If} $0 != "$INSTDIR"
    Abort
  ${EndIf}
  ClearErrors
  Delete "$INSTDIR\arcane.exe"
  Delete "$INSTDIR\arcane_tokenizer.exe"
  Delete "$INSTDIR\arcane-build-provenance.json"
  ${If} ${Errors}
    MessageBox MB_OK|MB_ICONSTOP "Close Arcane and run uninstall again." /SD IDOK
    Abort
  ${EndIf}
  !insertmacro SetPath 0
  DeleteRegValue HKCU "${RUN}" "${CHECK}"
  DeleteRegKey HKCU "${KEY}"
  Delete "$INSTDIR\b70_engine.exe"
  Delete "$INSTDIR\libmmd.dll"
  Delete "$INSTDIR\sycl9.dll"
  Delete "$INSTDIR\ur_win_proxy_loader.dll"
  Delete "$INSTDIR\ur_adapter_level_zero.dll"
  Delete "$INSTDIR\ur_adapter_level_zero_v2.dll"
  Delete "$INSTDIR\umf.dll"
  Delete "$INSTDIR\libhwloc-15.dll"
  Delete "$INSTDIR\${HELPER}"
  Delete "$INSTDIR\LICENSE.txt"
  Delete "$INSTDIR\UNICODE-NFC-LICENSE.txt"
  Delete "$INSTDIR\Intel-EULA.rtf"
  Delete "$INSTDIR\Uninstall.exe"
  RMDir "$INSTDIR"
SectionEnd
