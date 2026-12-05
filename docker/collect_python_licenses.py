"""Collect installed Python package license metadata and texts for the image."""

from __future__ import annotations

import csv
import re
import shutil
import sys
from email.parser import Parser
from pathlib import Path


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._") or "package"


def main(environment_root: Path, destination: Path) -> None:
    distributions: dict[tuple[str, str], tuple[str, list[Path]]] = {}
    for metadata_file in environment_root.glob("**/*.dist-info/METADATA"):
        metadata = Parser().parsestr(metadata_file.read_text(encoding="utf-8", errors="replace"))
        name = metadata.get("Name", metadata_file.parent.name)
        version = metadata.get("Version", "unknown")
        license_text = metadata.get("License-Expression") or metadata.get("License") or "not declared"
        site_packages = metadata_file.parent.parent
        candidates: list[Path] = []

        record = metadata_file.parent / "RECORD"
        if record.is_file():
            try:
                with record.open(newline="", encoding="utf-8", errors="replace") as stream:
                    for row in csv.reader(stream):
                        if not row:
                            continue
                        relative = Path(row[0])
                        if re.match(r"(?i)^(license|copying|notice)(\.|$)", relative.name):
                            candidate = (site_packages / relative).resolve()
                            if candidate.is_file() and candidate.is_relative_to(site_packages.resolve()):
                                candidates.append(candidate)
            except (OSError, csv.Error):
                pass

        for candidate in (metadata_file.parent / "licenses").glob("**/*"):
            if candidate.is_file():
                candidates.append(candidate)

        distributions[(name, version)] = (license_text, sorted(set(candidates)))

    destination.mkdir(parents=True, exist_ok=True)
    lines = ["# Installed Python packages", "", "Generated from installed package metadata during image build.", ""]
    for (name, version), (license_text, files) in sorted(distributions.items(), key=lambda item: item[0][0].lower()):
        package_dir = destination / f"{safe_name(name)}-{safe_name(version)}"
        if files:
            package_dir.mkdir(parents=True, exist_ok=True)
            for index, source in enumerate(files, start=1):
                filename = safe_name(source.name)
                if (package_dir / filename).exists():
                    filename = f"{index}-{filename}"
                shutil.copyfile(source, package_dir / filename)
            file_note = "; license text copied to `" + package_dir.name + "/`"
        else:
            file_note = "; no license text file found in the installed distribution"
        lines.append(f"- **{name} {version}** — {license_text}{file_note}.")

    (destination / "PACKAGE-LICENSES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: collect_python_licenses.py ENVIRONMENT_ROOT DESTINATION")
    main(Path(sys.argv[1]), Path(sys.argv[2]))
