# Third-party notices

The original lyric-transcriber application source is licensed under MIT; the
complete notice is in `LICENSE` and at
`/usr/share/licenses/lyric-transcriber/LICENSE` in the published image.

The image also contains Python packages, native libraries bundled in those
packages, the Python interpreter, and operating-system packages under separate
licenses. At image build time the following are generated under
`/usr/share/licenses/lyric-transcriber/`:

- `python/PACKAGE-LICENSES.md`: every installed Python distribution (all
  virtual environments of the image variant) with its declared license and
  its license files and SBOMs in `python/<name>-<version>/`. A distribution
  that ships no license file is mapped to the standard SPDX text in
  `python/spdx/`.
- `python/BUNDLED-LIBRARIES.md`: native libraries that wheels vendor into
  `<package>.libs/` (for example PyAV's FFmpeg and codec libraries, NumPy's
  OpenBLAS), with upstream project, license and source.
- `python/CPython-<version>/`: the license of the uv-managed CPython
  interpreter (a python-build-standalone build) and of the libraries compiled
  into it (OpenSSL, SQLite, libffi, expat, mpdecimal, ncurses, Tcl/Tk, zlib,
  zstd and others).
- `system/`: copyright notices of every installed operating-system package,
  and their versions in `system/PACKAGES.txt`.
- `ffmpeg-build.txt`: version and build configuration of the system FFmpeg and
  of the FFmpeg bundled in PyAV.

Retain these files when copying or redistributing an image.

## Components requiring particular attention

- **Mutagen** is used to read audio metadata and is licensed under GPL-2.0 or
  later. Its corresponding source is available from
  <https://github.com/quodlibet/mutagen>; use the version in
  `python/PACKAGE-LICENSES.md` to identify the matching release.
- **OpenAI Whisper** code and its own published model weights are MIT-licensed.
  The faster-whisper package can download converted checkpoints from another
  publisher; check that checkpoint repository's terms as well as the package
  license before copying or redistributing one. See
  <https://github.com/openai/whisper> and
  <https://github.com/SYSTRAN/faster-whisper>.
- **Demucs** source code is MIT-licensed. The application downloads pretrained
  checkpoints at runtime; this repository does not bundle those files and
  does not assert that the code license separately grants rights to redistribute
  checkpoint files. Check the terms for the specific checkpoint before copying
  or redistributing one. See <https://github.com/facebookresearch/demucs>.
- **PyTorch and GPU runtime components** vary by image variant. Their package
  license files are in the generated Python inventory. NVIDIA CUDA components
  are subject to NVIDIA's applicable license terms at
  <https://docs.nvidia.com/cuda/eula/index.html>; do not redistribute any
  component outside the rights those terms grant.
- **FFmpeg (system package)** is installed from the image's Debian or Ubuntu
  package repository and is built with `--enable-gpl` (GPL-2.0 or later).
  FFmpeg's licensing guidance is at <https://ffmpeg.org/legal.html>; Debian
  source packages are published at <https://sources.debian.org/> and Ubuntu
  source packages at <https://launchpad.net/ubuntu/+source/ffmpeg>. Use the
  exact version recorded in `ffmpeg-build.txt` to identify corresponding
  source.
- **FFmpeg bundled in PyAV.** The `av` package (used by faster-whisper to
  decode audio) ships its own FFmpeg build in `av.libs/`. FFmpeg itself is
  built as LGPL-3.0 or later (`--enable-version3`) and statically includes
  LAME (LGPL-2.0 or later); it links x264 and x265, which are GPL-2.0 or
  later, and GnuTLS, Nettle, GMP and other libraries listed with their
  licenses in `python/BUNDLED-LIBRARIES.md`. The build configuration is in
  `ffmpeg-build.txt`; the build recipes and sources are published at
  <https://github.com/PyAV-Org/pyav-ffmpeg>.
- For Intel images, operating-system copyright notices include the installed
  Intel runtime package notices. The Intel graphics PPA is documented at
  <https://dgpu-docs.intel.com/installation-guides/installing-packages-from-the-intel-ppa.html>.

This summary supplements, and does not replace, the individual package
licenses and notices included in the image.
