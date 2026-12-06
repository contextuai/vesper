; Vesper — NSIS installer hooks
; Terminates running sidecar/inference processes before install/uninstall to prevent
; DLL/file lock errors (e.g. sidecar\_internal\MSVCP140_1.dll), and manages
; Windows Firewall rules for the app and its Python sidecar.

!macro NSIS_HOOK_PREINSTALL
  ; Kill any running sidecar or inference processes locking $INSTDIR\sidecar\_internal\*
  ; (including legacy contextuai-solo-backend.exe when upgrading from v1.3.2 or earlier).
  nsExec::ExecToLog 'taskkill /F /T /IM vesper-backend.exe'
  nsExec::ExecToLog 'taskkill /F /T /IM contextuai-solo-backend.exe'
  nsExec::ExecToLog 'taskkill /F /T /IM llama-server.exe'
  Sleep 1000
!macroend

!macro NSIS_HOOK_POSTINSTALL
  ; Allow the main app through Windows Firewall
  nsExec::ExecToLog 'netsh advfirewall firewall add rule name="Vesper" dir=out action=allow program="$INSTDIR\Vesper.exe" enable=yes profile=any'

  ; Remove any stale "Vesper Backend" rule (e.g. pointing to contextuai-solo-backend.exe
  ; from v1.3.2 or earlier) before adding the rule for vesper-backend.exe.
  nsExec::ExecToLog 'netsh advfirewall firewall delete rule name="Vesper Backend"'

  ; Allow the Python sidecar (backend) through Windows Firewall
  ; This is the process that downloads models from huggingface.co
  nsExec::ExecToLog 'netsh advfirewall firewall add rule name="Vesper Backend" dir=out action=allow program="$INSTDIR\sidecar\vesper-backend.exe" enable=yes profile=any'
!macroend

!macro NSIS_HOOK_PREUNINSTALL
  ; Kill any running sidecar or inference processes before uninstalling files.
  nsExec::ExecToLog 'taskkill /F /T /IM vesper-backend.exe'
  nsExec::ExecToLog 'taskkill /F /T /IM contextuai-solo-backend.exe'
  nsExec::ExecToLog 'taskkill /F /T /IM llama-server.exe'
  Sleep 1000
!macroend

!macro NSIS_HOOK_POSTUNINSTALL
  ; Clean up firewall rules on uninstall
  nsExec::ExecToLog 'netsh advfirewall firewall delete rule name="Vesper"'
  nsExec::ExecToLog 'netsh advfirewall firewall delete rule name="Vesper Backend"'
!macroend
