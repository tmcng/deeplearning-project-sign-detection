"""
FFmpeg RTSP stream-copy publisher for local and Kaggle simulation.
Loops an MP4 file in real time (-re) over RTSP/TCP without re-encoding video.

Usage:
    python -m streaming.rtsp_publisher --input data/DashCam/video_da_cat.mp4
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional


def build_ffmpeg_command(
    input_path: Path,
    rtsp_url: str = "rtsp://127.0.0.1:8554/live/traffic",
    loop: bool = True,
    ffmpeg_bin: str = "ffmpeg",
) -> List[str]:
    """Build an FFmpeg H.264 stream-copy command for RTSP/TCP publishing."""
    cmd = [ffmpeg_bin, "-re"]
    if loop:
        cmd.extend(["-stream_loop", "-1"])
    cmd.extend([
        "-i", str(input_path),
        "-map", "0:v:0",
        "-an",
        "-c:v", "copy",
        "-f", "rtsp",
        "-rtsp_transport", "tcp",
        rtsp_url,
    ])
    return cmd


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m streaming.rtsp_publisher",
        description="Publish a local video file to an RTSP server using FFmpeg stream copy.",
    )
    p.add_argument("--input", type=Path, required=True, help="Path to source video file (.mp4)")
    p.add_argument(
        "--url",
        default="rtsp://127.0.0.1:8554/live/traffic",
        help="Target RTSP publish URL (default: rtsp://127.0.0.1:8554/live/traffic)",
    )
    p.add_argument("--no-loop", action="store_true", help="Publish once instead of looping infinitely")
    p.add_argument("--ffmpeg", default="ffmpeg", help="Path to ffmpeg executable")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if not args.input.is_file():
        parser.error(f"Input video does not exist: {args.input}")

    if shutil.which(args.ffmpeg) is None:
        parser.error(f"FFmpeg executable not found on PATH: {args.ffmpeg}")

    cmd = build_ffmpeg_command(
        input_path=args.input,
        rtsp_url=args.url,
        loop=not args.no_loop,
        ffmpeg_bin=args.ffmpeg,
    )
    print("Running:", " ".join(cmd))
    try:
        return subprocess.run(cmd).returncode
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
