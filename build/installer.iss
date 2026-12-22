; Inno Setup 6 script for the Persian ANPR engine.
; Built by build/build.py:  ISCC /DAppVersion=<ver> /DSourceDir=<path> installer.iss

#ifndef AppVersion
  #define AppVersion "1.0.0"
#endif
#ifndef SourceDir
  #define SourceDir "..\dist\PersianANPR"
#endif

[Setup]
; Keep the AppId stable across releases so upgrades replace the old install.
AppId={{6F1C7B52-9A34-4B7E-9E4C-1F3A8C2D5B10}
AppName=Persian ANPR Engine
AppVerName=Persian ANPR Engine {#AppVersion}
AppVersion={#AppVersion}
AppPublisher=triborg34
DefaultDirName={localappdata}\Programs\PersianANPR
DefaultGroupName=Persian ANPR
DisableProgramGroupPage=yes
; Per-user install: the engine writes log.txt, hostname.json and PocketBase's
; pb_data/ into its own folder, which fails under Program Files without admin.
PrivilegesRequired=lowest
OutputDir=..\dist
OutputBaseFilename=PersianANPR-Setup-{#AppVersion}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64
ArchitecturesInstallIn64BitMode=x64
UninstallDisplayIcon={app}\starter.exe
CloseApplications=yes
RestartApplications=no
SetupLogging=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Persian ANPR"; Filename: "{app}\starter.exe"; WorkingDir: "{app}"
Name: "{group}\{cm:UninstallProgram,Persian ANPR}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\Persian ANPR"; Filename: "{app}\starter.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\starter.exe"; WorkingDir: "{app}"; Description: "{cm:LaunchProgram,Persian ANPR}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; Runtime leftovers only; pb_data/ is deliberately kept on uninstall because
; it holds the plate database and settings.
Type: files; Name: "{app}\log.txt"
Type: files; Name: "{app}\crash.log"
Type: files; Name: "{app}\hostname.json"
