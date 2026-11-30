# Vesper Release Signing, OTA Updater & Package Manager Setup

This guide documents all GitHub Actions secrets required for signed Vesper releases, Tauri v2 OTA auto-updates (`latest.json`), and post-release submissions to Homebrew, Winget, Flathub, and the AUR.

> **Graceful Degradation:** `.github/workflows/release.yml` runs Apple codesigning/notarization only when `APPLE_CERTIFICATE` is non-empty, and Windows Authenticode signing only when `WINDOWS_CERTIFICATE` is non-empty. Unsigned builds continue to succeed cleanly until certificates are configured.

---

## 1. GitHub Repository Secrets

Configure these under **Settings → Secrets and variables → Actions** in `contextuai/vesper`:

### Tauri v2 OTA Updater Signing (Required for `latest.json` auto-updates)
| Secret | Description |
| --- | --- |
| `TAURI_SIGNING_PRIVATE_KEY` | Minisign private key matching `plugins.updater.pubkey` in `frontend/src-tauri/tauri.conf.json`. Generate with `npx @tauri-apps/cli signer generate`. |
| `TAURI_SIGNING_PRIVATE_KEY_PASSWORD` | Passphrase protecting `TAURI_SIGNING_PRIVATE_KEY` (leave empty string or unset if key has no password). |

### macOS Developer ID Codesigning & Apple Notarization (Optional until Apple Developer account ready)
| Secret | Description |
| --- | --- |
| `APPLE_CERTIFICATE` | Base64-encoded `.p12` export of your **Developer ID Application** certificate (`base64 -i cert.p12 \| pbcopy`). |
| `APPLE_CERTIFICATE_PASSWORD` | Password used when exporting the `.p12` certificate. |
| `APPLE_SIGNING_IDENTITY` | Optional explicit identity string (e.g., `Developer ID Application: ContextuAI Inc (TEAMID)`). Auto-detected from the imported `.p12` if omitted. |
| `APPLE_API_KEY` | App Store Connect API `.p8` private key (raw PEM or base64-encoded) for `xcrun notarytool`. |
| `APPLE_API_KEY_ID` | App Store Connect API Key ID (10-character ID). |
| `APPLE_API_ISSUER` | App Store Connect Issuer UUID. |
| `APPLE_ID` | *(Alternative to API Key)* Apple ID email for `xcrun notarytool` if `APPLE_API_KEY` is not set. |
| `APPLE_PASSWORD` | *(Alternative to API Key)* App-specific password generated at `appleid.apple.com`. |
| `APPLE_TEAM_ID` | *(Alternative to API Key)* 10-character Apple Developer Team ID. |

> **Hardened Runtime Entitlements:** `frontend/src-tauri/entitlements.plist` grants `allow-jit`, `allow-unsigned-executable-memory`, and `disable-library-validation` for the PyInstaller Python sidecar and Metal `llama-server` dylibs. All Mach-O files inside `frontend/src-tauri/sidecar/` are recursively signed before `tauri build`.

### Windows Authenticode Signing (Optional until EV/OV Code Signing cert ready)
| Secret | Description |
| --- | --- |
| `WINDOWS_CERTIFICATE` | Base64-encoded `.pfx` Windows Code Signing certificate (`[Convert]::ToBase64String([IO.File]::ReadAllBytes("cert.pfx"))`). |
| `WINDOWS_CERTIFICATE_PASSWORD` | Password protecting the `.pfx` file. |

---

## 2. Verifying a Release Before Package Submissions

Once a release tag (e.g., `v1.3.0`) finishes in `.github/workflows/release.yml`, verify the GitHub Release contains:
- `Vesper_<version>_x64-setup.exe` + `.sig`
- `Vesper_<version>_x64_en-US.msi` + `.sig`
- `Vesper_<version>_aarch64.dmg`
- `Vesper.app.tar.gz` + `.sig`
- `Vesper_<version>_amd64.deb`
- `Vesper-<version>-1.x86_64.rpm`
- `Vesper_<version>_amd64.AppImage` + `.sig`
- `latest.json` (containing `windows-x86_64`, `darwin-aarch64`, and `linux-x86_64` entries with valid signatures)

Download the checksums locally:
```bash
VERSION=1.3.0
gh release download "v${VERSION}" -R contextuai/vesper \
  -p "Vesper_${VERSION}_aarch64.dmg" \
  -p "Vesper_${VERSION}_x64-setup.exe" \
  -p "Vesper_${VERSION}_amd64.deb"
sha256sum Vesper_${VERSION}_*
```

---

## 3. Post-Release Package Manager Submissions

### A. Homebrew Cask (`packaging/homebrew/vesper.rb`)
1. Copy `packaging/homebrew/vesper.rb` into your tap (`contextuai/homebrew-tap` under `Casks/vesper.rb`) or open a PR against `Homebrew/homebrew-cask`.
2. Update `version` and replace `<REPLACE_WITH_DMG_SHA256>` with the SHA-256 of `Vesper_<version>_aarch64.dmg`.
3. Audit locally on macOS before pushing:
   ```bash
   brew audit --cask --online Casks/vesper.rb
   brew style Casks/vesper.rb
   ```

### B. Windows Package Manager / Winget (`packaging/winget/`)
1. Update `PackageVersion` and `ReleaseDate` in:
   - `ContextuAI.Vesper.yaml`
   - `ContextuAI.Vesper.installer.yaml` (replace `<REPLACE_WITH_EXE_SHA256>` with uppercase SHA-256 of `Vesper_<version>_x64-setup.exe`)
   - `ContextuAI.Vesper.locale.en-US.yaml`
2. Validate and submit a PR to `microsoft/winget-pkgs` under `manifests/c/ContextuAI/Vesper/<version>/` (or automate via `wingetcreate submit`):
   ```powershell
   winget validate --manifest packaging\winget\
   ```

### C. Flathub (`packaging/flathub/`)
1. Update `v1.3.0` and `<REPLACE_WITH_DEB_SHA256>` in `packaging/flathub/com.contextuai.vesper.yml`, and update `<release>` in `packaging/flathub/com.contextuai.vesper.metainfo.xml`.
2. Test local Flatpak build + AppStream validation:
   ```bash
   flatpak run org.freedesktop.appstream.cli validate packaging/flathub/com.contextuai.vesper.metainfo.xml
   flatpak-builder --force-clean build-dir packaging/flathub/com.contextuai.vesper.yml
   ```
3. Submit via PR to `flathub/flathub` (initial submission) or push to `flathub/com.contextuai.vesper`.

### D. Arch User Repository / AUR (`packaging/aur/PKGBUILD`)
1. Clone `ssh://aur@aur.archlinux.org/vesper-bin.git` into a temporary directory.
2. Copy `packaging/aur/PKGBUILD`, set `pkgver`, and regenerate checksums + `.SRCINFO`:
   ```bash
   updpkgsums
   makepkg --printsrcinfo > .SRCINFO
   namcap PKGBUILD
   git add PKGBUILD .SRCINFO && git commit -m "vesper-bin ${pkgver}-1" && git push
   ```
