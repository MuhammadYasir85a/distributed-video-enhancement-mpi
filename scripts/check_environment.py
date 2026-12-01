"""Report the local video inspection and MPI tools."""

import platform
import subprocess
from importlib.metadata import PackageNotFoundError, version


def _run(*command: str) -> tuple[str | None, str | None]:
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True)
    except FileNotFoundError:
        return None, "not found on PATH"
    except subprocess.CalledProcessError as exc:
        return None, exc.stderr.strip() or f"exit status {exc.returncode}"
    except OSError as exc:
        return None, str(exc)
    return result.stdout.strip() or result.stderr.strip(), None


def _report(label: str, *command: str, optional: bool = False) -> bool:
    output, error = _run(*command)
    if error is not None:
        print(f"{label}: {error}{' (optional)' if optional else ''}")
        return False
    summary = output.splitlines()[0] if output else "available (version not reported)"
    if optional and "open mpi" not in (output or "").lower():
        print(f"{label}: {summary} (Open MPI not identified)")
    else:
        print(f"{label}: {summary}")
    return True


def main() -> int:
    print(f"Python: {platform.python_version()}")
    ffmpeg_ok = _report("FFmpeg", "ffmpeg", "-version")
    ffprobe_ok = _report("FFprobe", "ffprobe", "-version")
    _report("Open MPI (mpirun)", "mpirun", "--version", optional=True)

    try:
        print(f"mpi4py: {version('mpi4py')} (installed)")
    except PackageNotFoundError:
        print("mpi4py: not installed (optional)")

    if ffmpeg_ok:
        encoders, error = _run("ffmpeg", "-hide_banner", "-encoders")
        if error is None:
            has_x264 = any(line.split()[1:2] == ["libx264"] for line in encoders.splitlines())
            print(f"FFmpeg libx264: {'available' if has_x264 else 'not available (optional for Phase 1)'}")
        else:
            print(f"FFmpeg libx264: could not check ({error})")
    else:
        print("FFmpeg libx264: could not check (FFmpeg unavailable)")
    return 0 if ffmpeg_ok and ffprobe_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
