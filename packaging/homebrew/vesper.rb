cask "vesper" do
  version "1.3.0"
  sha256 "<REPLACE_WITH_DMG_SHA256>"

  url "https://github.com/contextuai/vesper/releases/download/v#{version}/Vesper_#{version}_aarch64.dmg",
      verified: "github.com/contextuai/vesper/"
  name "Vesper"
  desc "Open-source private local AI desktop workstation with RAG, vision, and MCP tools"
  homepage "https://contextuai.com/vesper"

  livecheck do
    url :url
    strategy :github_latest
  end

  depends_on arch: :arm64
  depends_on macos: ">= :monterey"

  app "Vesper.app"

  zap trash: [
    "~/Library/Application Support/com.contextuai.solo",
    "~/Library/Caches/com.contextuai.solo",
    "~/Library/Preferences/com.contextuai.solo.plist",
    "~/Library/Saved Application State/com.contextuai.solo.savedState",
    "~/.contextuai-solo",
  ]
end
