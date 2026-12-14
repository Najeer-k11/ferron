#!/usr/bin/env bash
# Packages the extension as target/ferron-coder-<version>.vsix without npm
# or vsce (a .vsix is a zip with two manifest files), then optionally
# installs it:
#
#   coder/vscode/build_vsix.sh [--install]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
version="$(sed -n 's/^  "version": "\(.*\)",$/\1/p' "$here/package.json")"
out="$root/target/ferron-coder-$version.vsix"
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT

mkdir -p "$stage/extension" "$root/target"
cp "$here"/{package.json,extension.js,logic.js,README.md} "$stage/extension/"
cat > "$stage/extension.vsixmanifest" <<XML
<?xml version="1.0" encoding="utf-8"?>
<PackageManifest Version="2.0.0" xmlns="http://schemas.microsoft.com/developer/vsx-schema/2011" xmlns:d="http://schemas.microsoft.com/developer/vsx-schema-design/2011">
  <Metadata>
    <Identity Language="en-US" Id="ferron-coder" Version="$version" Publisher="ferron" />
    <DisplayName>Ferron Coder</DisplayName>
    <Description xml:space="preserve">Inline Dart completions from a small model trained on your own code, running locally with Ferron.</Description>
    <Categories>Programming Languages,Machine Learning</Categories>
    <Properties>
      <Property Id="Microsoft.VisualStudio.Code.Engine" Value="^1.80.0" />
    </Properties>
  </Metadata>
  <Installation>
    <InstallationTarget Id="Microsoft.VisualStudio.Code" />
  </Installation>
  <Dependencies />
  <Assets>
    <Asset Type="Microsoft.VisualStudio.Code.Manifest" Path="extension/package.json" Addressable="true" />
    <Asset Type="Microsoft.VisualStudio.Services.Content.Details" Path="extension/README.md" Addressable="true" />
  </Assets>
</PackageManifest>
XML
cat > "$stage/[Content_Types].xml" <<'XML'
<?xml version="1.0" encoding="utf-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension=".json" ContentType="application/json" />
  <Default Extension=".js" ContentType="application/javascript" />
  <Default Extension=".md" ContentType="text/markdown" />
  <Default Extension=".vsixmanifest" ContentType="text/xml" />
</Types>
XML
rm -f "$out"
(cd "$stage" && zip -qr "$out" "[Content_Types].xml" extension.vsixmanifest extension)
echo "built $out"
if [[ "${1:-}" == "--install" ]]; then
    code --install-extension "$out" --force
fi
