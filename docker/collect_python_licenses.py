"""Collect license metadata and texts for everything Python-related in the image.

Writes to DESTINATION:
  PACKAGE-LICENSES.md   every installed distribution in ENVIRONMENT_ROOT (all venvs)
  <name>-<version>/     its license files (relative paths kept) and SBOMs
  BUNDLED-LIBRARIES.md  native libraries vendored into <package>.libs/
  CPython-<version>/    the interpreter's license plus, with --runtime-licenses,
                        those of the libraries compiled into it
  spdx/                 SPDX texts referenced by fallbacks and bundled libraries

The build fails (exit 1) when a distribution ships no license file and its
declared license cannot be mapped to a vendored SPDX text, or when a wheel
vendors a native library missing from the bundled-libraries map.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import re
import shutil
import sys
import sysconfig
from email.parser import Parser
from pathlib import Path

# LICENSE, LICENCE, COPYING, NOTICE, optionally followed by a suffix such as
# ".txt", "-MIT", "_BSD" (LICENSE-APACHE, LICENCE.md, COPYING.LESSER, ...).
LICENSE_NAME = re.compile(r"(?i)^(licen[cs]e|copying|notice)([._-]|$)")
# Source modules such as license.py or notice_utils.py are code, not notices.
CODE_SUFFIXES = {".py", ".pyc", ".pyi", ".pyd", ".so", ".dll", ".dylib", ".c", ".h"}
# Longer License header values (often a full license text) go to a file.
MAX_INLINE_LICENSE = 120
# Declared licenses that are not SPDX identifiers, and license classifiers.
LICENSE_ALIASES = {
    "mit": "MIT",
    "mit license": "MIT",
    "apache 2.0": "Apache-2.0",
    "apache-2.0": "Apache-2.0",
    "apache license 2.0": "Apache-2.0",
    "apache software license": "Apache-2.0",
    "bsd": "BSD-3-Clause",
    "bsd license": "BSD-3-Clause",
    "bsd-3-clause": "BSD-3-Clause",
    "bsd-2-clause": "BSD-2-Clause",
    "isc": "ISC",
    "isc license (iscl)": "ISC",
    "mozilla public license 2.0 (mpl 2.0)": "MPL-2.0",
}
LICENSE_SPLIT = re.compile(r"\s+(?:AND|OR|WITH)\s+|[()]")


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._") or "package"


def is_license_file(path: Path) -> bool:
    return bool(LICENSE_NAME.match(path.name)) and path.suffix.lower() not in CODE_SUFFIXES


def license_ids(expression: str) -> list[str]:
    return [part.strip() for part in LICENSE_SPLIT.split(expression) if part.strip()]


def fallback_ids(metadata) -> list[str]:
    """SPDX IDs for a distribution's declared license, or [] if unmappable."""
    declared = metadata.get("License-Expression")
    if declared:
        return license_ids(declared)
    candidates = [metadata.get("License") or ""]
    candidates += [c.rsplit("::", 1)[-1] for c in metadata.get_all("Classifier") or [] if c.startswith("License ::")]
    for candidate in candidates:
        spdx = LICENSE_ALIASES.get(candidate.strip().lower())
        if spdx:
            return [spdx]
    return []


class Collector:
    def __init__(self, destination: Path, spdx_dir: Path) -> None:
        self.destination = destination
        self.spdx_dir = spdx_dir
        self.errors: list[str] = []
        destination.mkdir(parents=True, exist_ok=True)

    def spdx_text(self, license_id: str) -> str | None:
        """Copy a vendored SPDX text into spdx/ and return its relative path."""
        source = self.spdx_dir / f"{license_id}.txt"
        if not source.is_file():
            return None
        target = self.destination / "spdx" / source.name
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(source, target)
        return f"spdx/{source.name}"

    def distributions(self, environment_root: Path) -> list[str]:
        found: dict[tuple[str, str], Path] = {}
        for metadata_file in sorted(environment_root.glob("**/*.dist-info/METADATA")):
            metadata = Parser().parsestr(metadata_file.read_text(encoding="utf-8", errors="replace"))
            key = (metadata.get("Name", metadata_file.parent.name), metadata.get("Version", "unknown"))
            found.setdefault(key, metadata_file)

        lines = []
        for (name, version), metadata_file in sorted(found.items(), key=lambda item: item[0][0].lower()):
            lines.append(self.distribution(name, version, metadata_file))
        return lines

    def distribution(self, name: str, version: str, metadata_file: Path) -> str:
        metadata = Parser().parsestr(metadata_file.read_text(encoding="utf-8", errors="replace"))
        dist_info = metadata_file.parent
        site_packages = dist_info.parent
        package_dir = self.destination / f"{safe_name(name)}-{safe_name(version)}"
        # (source, path inside package_dir): relative paths are kept so nested
        # notices (numpy/linalg/lapack_lite/LICENSE.txt) stay attributable.
        files: dict[Path, Path] = {}
        # A meta-package (e.g. NVIDIA's cuda-toolkit) installs nothing but its
        # own dist-info; its dependencies are inventoried on their own.
        installs_files = False

        record = dist_info / "RECORD"
        if record.is_file():
            try:
                with record.open(newline="", encoding="utf-8", errors="replace") as stream:
                    for row in csv.reader(stream):
                        if not row:
                            continue
                        if Path(row[0]).parts[0] != dist_info.name:
                            installs_files = True
                        if not is_license_file(Path(row[0])):
                            continue
                        candidate = (site_packages / row[0]).resolve()
                        if candidate.is_file() and candidate.is_relative_to(site_packages.resolve()):
                            relative = Path(row[0])
                            if relative.parts[0] == dist_info.name:
                                relative = relative.relative_to(dist_info.name)
                            files.setdefault(candidate, relative)
            except (OSError, csv.Error):
                installs_files = True
        else:
            installs_files = True

        licenses_dir = dist_info / "licenses"
        for candidate in sorted(licenses_dir.glob("**/*")):
            if candidate.is_file() and "__pycache__" not in candidate.parts and candidate.suffix != ".pyc":
                files.setdefault(candidate.resolve(), Path("licenses") / candidate.relative_to(licenses_dir))

        for sbom in sorted((dist_info / "sboms").glob("*")):
            if sbom.is_file():
                files.setdefault(sbom.resolve(), Path("sboms") / sbom.name)
                self.sbom_texts(sbom)

        declared_raw = metadata.get("License-Expression") or metadata.get("License") or "not declared"
        declared = " ".join(declared_raw.split())
        if "\n" in declared_raw.strip() or len(declared) > MAX_INLINE_LICENSE:
            # A full license text in the License header would break the Markdown list.
            package_dir.mkdir(parents=True, exist_ok=True)
            (package_dir / "METADATA-License.txt").write_text(declared_raw.strip() + "\n", encoding="utf-8")
            declared = f"see `{package_dir.name}/METADATA-License.txt`"

        for source, relative in files.items():
            target = package_dir / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)

        notes = []
        has_sbom = any(rel.parts[0] == "sboms" for rel in files.values())
        if any(rel.parts[0] != "sboms" for rel in files.values()):
            notes.append(f"license text copied to `{package_dir.name}/`")
        elif not installs_files:
            notes.append("meta-package: installs no files of its own (its dependencies are listed separately)")
        else:
            texts = [self.spdx_text(license_id) for license_id in fallback_ids(metadata)]
            if texts and all(texts):
                notes.append(
                    "the distribution ships no license file; standard text: "
                    + ", ".join(f"`{text}`" for text in texts)
                )
            else:
                self.errors.append(f"{name} {version}: no license file and no SPDX text for '{declared}'")
        if has_sbom:
            notes.append(f"bundled components listed in `{package_dir.name}/sboms/`")
        return f"- **{name} {version}** — {declared}; " + "; ".join(notes) + "."

    def sbom_texts(self, sbom: Path) -> None:
        """Copy SPDX texts for licenses of components listed in a CycloneDX SBOM."""
        try:
            document = json.loads(sbom.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        for component in document.get("components", []):
            for entry in component.get("licenses") or []:
                expression = entry.get("expression") or (entry.get("license") or {}).get("id") or ""
                for license_id in license_ids(expression):
                    if not license_id.startswith("LicenseRef-") and not self.spdx_text(license_id):
                        print(f"warning: no SPDX text for {license_id} ({sbom.parent.parent.name})", file=sys.stderr)

    def bundled_libraries(self, environment_root: Path, bundled_map: dict) -> list[str]:
        lines = []
        seen: set[tuple[str, str]] = set()
        for libs_dir in sorted(environment_root.glob("**/site-packages/*.libs")):
            for library in sorted(p for p in libs_dir.iterdir() if p.is_file()):
                key = re.split(r"-[0-9a-f]{8}|\.so", library.name, maxsplit=1)[0]
                if (libs_dir.name, library.name) in seen:
                    continue
                seen.add((libs_dir.name, library.name))
                info = bundled_map.get(key)
                if info is None:
                    self.errors.append(f"{libs_dir.name}/{library.name}: not in bundled-libraries.json")
                    continue
                texts = []
                for license_id in license_ids(info["license"]):
                    text = self.spdx_text(license_id)
                    if text is None:
                        self.errors.append(f"{library.name}: no SPDX text for {license_id}")
                    else:
                        texts.append(f"`{text}`")
                version = library.name.split(".so.", 1)[1] if ".so." in library.name else ""
                lines.append(
                    f"- `{libs_dir.name}/{library.name}` — {info['component']}"
                    + (f" (soname version {version})" if version else "")
                    + f"; {info['license']}; texts: {', '.join(texts)}; source: <{info['source']}>."
                )
        return lines

    def runtime(self, runtime_licenses: Path | None) -> str:
        version = platform.python_version()
        runtime_dir = self.destination / f"CPython-{safe_name(version)}"
        runtime_dir.mkdir(parents=True, exist_ok=True)
        license_file = Path(sysconfig.get_path("stdlib")) / "LICENSE.txt"
        if license_file.is_file():
            shutil.copyfile(license_file, runtime_dir / "LICENSE.txt")
        else:
            self.errors.append(f"CPython license not found at {license_file}")
        extra = ""
        if runtime_licenses is not None:
            names = sorted(p.name for p in runtime_licenses.glob("LICENSE.*.txt"))
            if not names:
                self.errors.append(f"no runtime license files in {runtime_licenses}")
            for name in names:
                shutil.copyfile(runtime_licenses / name, runtime_dir / name)
            extra = (
                " The interpreter is a python-build-standalone build; the licenses of the libraries"
                " compiled into it (" + ", ".join(n.removeprefix("LICENSE.").removesuffix(".txt") for n in names)
                + ") are in the same directory."
            )
        return f"- **CPython {version}** (interpreter, `{sys.base_prefix}`) — PSF-2.0; license text in `{runtime_dir.name}/`.{extra}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("environment_root", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--spdx", type=Path, required=True, help="directory of vendored SPDX texts")
    parser.add_argument("--bundled", type=Path, required=True, help="bundled-libraries.json")
    parser.add_argument("--runtime-licenses", type=Path, help="python-build-standalone licenses/ directory")
    args = parser.parse_args()

    collector = Collector(args.destination, args.spdx)
    bundled_map = {k: v for k, v in json.loads(args.bundled.read_text(encoding="utf-8")).items() if not k.startswith("_")}

    lines = [
        "# Installed Python packages",
        "",
        "Generated from installed package metadata during image build. Native libraries that",
        "wheels bundle are listed in `BUNDLED-LIBRARIES.md`.",
        "",
        collector.runtime(args.runtime_licenses),
        *collector.distributions(args.environment_root),
    ]
    (args.destination / "PACKAGE-LICENSES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    bundled = [
        "# Native libraries bundled in Python wheels",
        "",
        "Shared libraries vendored into `<package>.libs/` directories (auditwheel). Licenses are the",
        "upstream projects' declared licenses; standard texts are in `spdx/`. Corresponding source",
        "is available from each listed project at the version shown.",
        "",
        *collector.bundled_libraries(args.environment_root, bundled_map),
    ]
    (args.destination / "BUNDLED-LIBRARIES.md").write_text("\n".join(bundled) + "\n", encoding="utf-8")

    if collector.errors:
        print("License collection failed:", *collector.errors, sep="\n  ", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
