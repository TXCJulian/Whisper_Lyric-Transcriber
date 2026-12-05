# Third-party notices

The original lyric-transcriber application source is licensed under MIT; the
complete notice is in `LICENSE` and at
`/usr/share/licenses/lyric-transcriber/LICENSE` in the published image.

The image also contains Python packages and operating-system packages under
separate licenses. At image build time, available Python license files and
package metadata are copied to
`/usr/share/licenses/lyric-transcriber/python/`; operating-system copyright
notices are copied to `/usr/share/licenses/lyric-transcriber/system/`. The
actual FFmpeg version is recorded in
`/usr/share/licenses/lyric-transcriber/ffmpeg-build.txt`, and installed OS
package versions are in `system/PACKAGES.txt`. Retain these files
when copying or redistributing an image.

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
- **FFmpeg** is installed from the image's Debian or Ubuntu package repository. Its
  license depends on the package build and enabled components. FFmpeg's
  licensing guidance is at <https://ffmpeg.org/legal.html>; Debian source
  packages are published at <https://sources.debian.org/> and Ubuntu source
  packages at <https://launchpad.net/ubuntu/+source/ffmpeg>. Use the exact
  version recorded in `ffmpeg-build.txt` to identify corresponding source.
- For Intel images, operating-system copyright notices include the installed
  Intel runtime package notices. The Intel graphics PPA is documented at
  <https://dgpu-docs.intel.com/installation-guides/installing-packages-from-the-intel-ppa.html>.

This summary supplements, and does not replace, the individual package
licenses and notices included in the image.
