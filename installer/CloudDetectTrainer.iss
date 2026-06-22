; Inno Setup script for CloudDetectTrainer (Native Windows App).
; Per-user install, no administrator privileges required.
;
; Build inputs (must exist before ISCC runs):
;   ..\dist\CloudDetectTrainer\          PyInstaller one-dir output (Stream C, windows\launcher.spec)
;   .\MicrosoftEdgeWebview2Setup.exe     WebView2 Evergreen bootstrapper (CI downloads it)
;
; Version is supplied by CI with /DMyAppVersion=<x.y.z> (tag without leading "v").
; A local build without /D falls back to the default below.

#ifndef MyAppVersion
  #define MyAppVersion "0.0.0-dev"
#endif

#define MyAppName "CloudDetectTrainer"
#define MyAppExeName "CloudDetectTrainer.exe"
#define MyAppPublisher "simpleCloudDetect"
; AppId is the stable identity used by the uninstaller and for upgrade detection.
; It MUST stay constant across every release; changing it makes Windows treat a
; new version as a separate product instead of an upgrade.
#define MyAppId "{{B9F4B0E2-3C7A-4D8E-9A1F-2E6C5D4B7A30}"

[Setup]
AppId={#MyAppId}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
; Per-user install: no admin elevation, installs under the current user's profile.
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
DefaultDirName={localappdata}\Programs\CloudDetectTrainer
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
; Output a single installer exe to dist-installer\ at the repo root.
OutputDir=..\dist-installer
OutputBaseFilename=CloudDetectTrainer-Setup-{#MyAppVersion}
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
UninstallDisplayName={#MyAppName} {#MyAppVersion}

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
; PyInstaller one-dir output. The folder contains CloudDetectTrainer.exe plus the
; _internal\ payload (bundled uv.exe and src\ live inside per windows\launcher.spec).
Source: "..\dist\CloudDetectTrainer\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
; WebView2 Evergreen bootstrapper, executed conditionally by the [Run] section.
; Not copied into {app}: extracted to a temp dir and removed after install.
Source: "MicrosoftEdgeWebview2Setup.exe"; DestDir: "{tmp}"; Flags: deleteafterinstall

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\Uninstall {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{userdesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
; Install the WebView2 Evergreen runtime if it is not already present.
; pywebview requires the Microsoft Edge WebView2 runtime. It is preinstalled on
; current Windows 11 but may be absent on older Windows 10. The bootstrapper is a
; no-op when the runtime is already installed, so running it unconditionally is
; safe; the Check below skips it when detection succeeds to avoid the network call.
Filename: "{tmp}\MicrosoftEdgeWebview2Setup.exe"; Parameters: "/silent /install"; \
  StatusMsg: "Installing Microsoft Edge WebView2 runtime..."; \
  Check: WebView2Missing; Flags: waituntilterminated
; Offer to launch the app after install.
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#MyAppName}}"; \
  Flags: nowait postinstall skipifsilent

[UninstallDelete]
; Remove the per-user venv that the launcher creates on first run. This is build
; output, not user content, so it is safe to delete on uninstall.
Type: filesandordirs; Name: "{localappdata}\CloudDetectTrainer\venv"
; NOTE: The user's workspace data (default %USERPROFILE%\CloudDetectTrainer, or a
; custom path chosen in Settings) and the settings file under
; %APPDATA%\CloudDetectTrainer are intentionally preserved on uninstall so that
; labeled images, prepared datasets, and trained runs are never destroyed.

[Code]
{ Detect the WebView2 Evergreen runtime. Microsoft documents the presence of a
  non-empty "pv" (product version) value under the WebView2 client GUID key. The
  per-machine key lives under HKLM (32-bit view) and the per-user key under HKCU.
  Returns True when the runtime appears installed. }
function WebView2Installed: Boolean;
const
  ClientGuid = '{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}';
var
  Pv: String;
begin
  Result :=
    (RegQueryStringValue(HKLM, 'SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\' + ClientGuid, 'pv', Pv) and (Pv <> '') and (Pv <> '0.0.0.0')) or
    (RegQueryStringValue(HKLM, 'SOFTWARE\Microsoft\EdgeUpdate\Clients\' + ClientGuid, 'pv', Pv) and (Pv <> '') and (Pv <> '0.0.0.0')) or
    (RegQueryStringValue(HKCU, 'SOFTWARE\Microsoft\EdgeUpdate\Clients\' + ClientGuid, 'pv', Pv) and (Pv <> '') and (Pv <> '0.0.0.0'));
end;

{ [Run] Check wrapper: run the bootstrapper only when the runtime is not detected.
  If detection is unreliable on some host, the bootstrapper remains a safe no-op. }
function WebView2Missing: Boolean;
begin
  Result := not WebView2Installed;
end;
