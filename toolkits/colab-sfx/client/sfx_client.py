"""
Local CLI for the bundled colab-sfx toolkit (toolkits/colab-sfx).

Subcommands:
  sync-runtime       Upload colab/*.py scripts to /content/colab-sfx/colab/ on a Colab runtime.
  upload             Upload a local file (such as sfx_jobs.json) to a Colab runtime via proxy HTTP.
  download           Download a single file from a Colab runtime via proxy HTTP.
  download-manifest  Download a Colab raw manifest and all referenced raw WAV clips locally.
  process            Auto-trim leading/trailing silence and convert local audio files to Godot 16-bit PCM WAV.
  pull-and-process   Download Colab raw outputs from a remote manifest and immediately run local Godot WAV processing.
  init-manifest      Copy a starter SFX job manifest template to a target path.
"""

from __future__ import annotations

import argparse
import base64
import json
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

CLIENT_DIR = Path(__file__).resolve().parent
ROOT_DIR = CLIENT_DIR.parent
COLAB_DIR = ROOT_DIR / "colab"
MANIFESTS_DIR = ROOT_DIR / "manifests"

if str(CLIENT_DIR) not in sys.path:
    sys.path.insert(0, str(CLIENT_DIR))

import audio_processor as ap  # noqa: E402


def colab_ensure_dir(colab_url: str, token: str, remote_dir: str) -> None:
    """Ensure a nested directory exists on Colab via Jupyter Contents API (one level per PUT)."""
    parts = [p for p in remote_dir.strip("/").split("/") if p]
    cur = ""
    for part in parts:
        cur = f"{cur}/{part}" if cur else part
        url = f"{colab_url.rstrip('/')}/api/contents/{cur}"
        req = urllib.request.Request(
            url,
            data=json.dumps({"type": "directory"}).encode("utf-8"),
            method="PUT",
            headers={"X-Colab-Runtime-Proxy-Token": token, "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=30):
                pass
        except urllib.error.HTTPError as exc:
            if exc.code not in (409, 200, 201):
                raise


def colab_upload(colab_url: str, token: str, local_path: Path, remote_path: str) -> dict[str, Any]:
    remote = remote_path.lstrip("/")
    parent = "/".join(remote.split("/")[:-1])
    if parent:
        colab_ensure_dir(colab_url, token, parent)
    raw = local_path.read_bytes()
    body = json.dumps({
        "type": "file",
        "format": "base64",
        "content": base64.b64encode(raw).decode("ascii"),
    }).encode("utf-8")
    url = f"{colab_url.rstrip('/')}/api/contents/{remote}"
    req = urllib.request.Request(
        url,
        data=body,
        method="PUT",
        headers={"X-Colab-Runtime-Proxy-Token": token, "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    return {
        "name": res.get("name", Path(remote).name),
        "path": res.get("path", remote),
        "size": len(raw),
    }


def colab_download(colab_url: str, token: str, remote_path: str, local_path: Path) -> int:
    remote = remote_path.lstrip("/")
    url = f"{colab_url.rstrip('/')}/files/{remote}"
    req = urllib.request.Request(url, headers={"X-Colab-Runtime-Proxy-Token": token})
    local_path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = resp.read()
    local_path.write_bytes(data)
    return len(data)


def cmd_sync_runtime(args: argparse.Namespace) -> dict[str, Any]:
    uploaded: list[str] = []
    remote_root = args.remote_root.strip("/")
    for f in sorted(COLAB_DIR.iterdir()):
        if f.is_file() and f.suffix == ".py":
            remote = f"{remote_root}/colab/{f.name}"
            colab_upload(args.colab_url, args.token, f, remote)
            uploaded.append(remote)
    return {"ok": True, "remote_root": remote_root, "count": len(uploaded), "files": uploaded}


def cmd_upload(args: argparse.Namespace) -> dict[str, Any]:
    res = colab_upload(args.colab_url, args.token, args.local, args.remote)
    return {"ok": True, **res}


def cmd_download(args: argparse.Namespace) -> dict[str, Any]:
    size = colab_download(args.colab_url, args.token, args.remote, args.local)
    return {"ok": True, "remote": args.remote, "local": str(args.local), "size": size}


def download_manifest_clips(colab_url: str, token: str, remote_manifest: str, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    local_manifest = out_dir / Path(remote_manifest).name
    colab_download(colab_url, token, remote_manifest, local_manifest)
    manifest = json.loads(local_manifest.read_text(encoding="utf-8-sig"))

    downloaded: list[str] = []
    for clip in manifest.get("clips", []):
        remote_clip = clip.get("remote_path")
        if not remote_clip:
            continue
        local_clip = out_dir / Path(remote_clip).name
        colab_download(colab_url, token, remote_clip, local_clip)
        downloaded.append(str(local_clip))

    return {
        "ok": True,
        "manifest_local": str(local_manifest),
        "downloaded_count": len(downloaded),
        "files": downloaded,
    }


def _build_process_config(args: argparse.Namespace) -> ap.ProcessConfig:
    return ap.ProcessConfig(
        profile=args.profile,
        channels=args.channels,
        sample_rate=args.sample_rate,
        keep_sample_rate=args.keep_sample_rate,
        target_peak_db=args.target_peak_db,
        highpass_hz=args.highpass_hz,
        start_rel_db=args.start_rel_db,
        end_rel_db=args.end_rel_db,
        abs_floor_db=args.abs_floor_db,
        pre_pad_ms=args.pre_pad_ms,
        post_pad_ms=args.post_pad_ms,
        fade_in_ms=args.fade_in_ms,
        fade_out_ms=args.fade_out_ms,
        max_duration_sec=args.max_duration_sec,
        no_trim=args.no_trim,
    )


def cmd_process(args: argparse.Namespace) -> dict[str, Any]:
    cfg = _build_process_config(args)
    if args.in_file:
        out_file = args.out_file or (args.out_dir / args.in_file.with_suffix(".wav").name if args.out_dir else None)
        if out_file is None:
            raise ValueError("When using --in-file, specify --out-file or --out-dir.")
        rec = ap.process_file(args.in_file, out_file, cfg)
        return {"ok": True, "processed_count": 1, "clip": rec}

    if not args.in_dir or not args.out_dir:
        raise ValueError("Specify either (--in-dir and --out-dir) or (--in-file and --out-file).")

    return ap.process_directory(
        in_dir=args.in_dir,
        out_dir=args.out_dir,
        base_cfg=cfg,
        manifest_path=args.manifest,
        recursive=args.recursive,
        force_profile=args.force_profile,
    )


def cmd_pull_and_process(args: argparse.Namespace) -> dict[str, Any]:
    dl = download_manifest_clips(args.colab_url, args.token, args.remote_manifest, args.raw_dir)
    manifest_for_process = args.manifest or Path(dl["manifest_local"])
    cfg = _build_process_config(args)
    proc = ap.process_directory(
        in_dir=args.raw_dir,
        out_dir=args.out_dir,
        base_cfg=cfg,
        manifest_path=manifest_for_process,
        recursive=False,
        force_profile=args.force_profile,
    )
    return {
        "ok": True,
        "download": dl,
        "process": proc,
    }


def cmd_init_manifest(args: argparse.Namespace) -> dict[str, Any]:
    src = MANIFESTS_DIR / f"{args.template}.json"
    if not src.is_file():
        available = sorted(p.stem for p in MANIFESTS_DIR.glob("*.json"))
        raise FileNotFoundError(f"Unknown template {args.template!r}. Available: {available}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, args.out)
    return {"ok": True, "template": args.template, "out": str(args.out)}


def _add_colab_auth_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--colab-url", required=True, help="Colab runtime connectionInfo.url")
    parser.add_argument("--token", required=True, help="Colab runtime connectionInfo.token")


def _add_dsp_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--profile", choices=("sfx_3d", "sfx_2d"), default="sfx_3d", help="sfx_3d=Mono, sfx_2d=keep Stereo.")
    parser.add_argument("--force-profile", action="store_true", help="Ignore manifest per-job profile overrides.")
    parser.add_argument("--channels", type=int, choices=(1, 2), default=None, help="Explicit output channel override.")
    parser.add_argument("--sample-rate", type=int, default=48000, help="Target sample rate in Hz (default: 48000).")
    parser.add_argument("--keep-sample-rate", action="store_true", help="Preserve source sample rate (e.g. native 44100 Hz).")
    parser.add_argument("--target-peak-db", type=float, default=-1.0, help="Peak normalization target in dBFS (default: -1.0).")
    parser.add_argument("--highpass-hz", type=float, default=25.0, help="High-pass cutoff Hz to strip sub-rumble (0 disables).")
    parser.add_argument("--start-rel-db", type=float, default=-38.0, help="Leading trim threshold relative to peak (dB).")
    parser.add_argument("--end-rel-db", type=float, default=-45.0, help="Trailing trim threshold relative to peak (dB).")
    parser.add_argument("--abs-floor-db", type=float, default=-58.0, help="Absolute noise-floor guard (dBFS).")
    parser.add_argument("--pre-pad-ms", type=float, default=3.0, help="Pre-onset safety pad in ms (default: 3.0).")
    parser.add_argument("--post-pad-ms", type=float, default=40.0, help="Post-offset decay pad in ms (default: 40.0).")
    parser.add_argument("--fade-in-ms", type=float, default=2.0, help="Anti-click raised-cosine fade-in in ms.")
    parser.add_argument("--fade-out-ms", type=float, default=20.0, help="Anti-click raised-cosine fade-out in ms.")
    parser.add_argument("--max-duration-sec", type=float, default=None, help="Optional hard cap duration with smooth fade-out.")
    parser.add_argument("--no-trim", action="store_true", help="Skip silence trimming (still converts format/SR/channels/gain).")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="colab-sfx local CLI for Colab SFX generation & Godot WAV cleanup.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_sync = sub.add_parser("sync-runtime", help="Upload colab/*.py scripts to a Colab runtime.")
    _add_colab_auth_args(p_sync)
    p_sync.add_argument("--remote-root", default="content/colab-sfx", help="Remote directory root on Colab.")

    p_up = sub.add_parser("upload", help="Upload a local file to Colab.")
    _add_colab_auth_args(p_up)
    p_up.add_argument("--local", type=Path, required=True)
    p_up.add_argument("--remote", required=True)

    p_dl = sub.add_parser("download", help="Download a single file from Colab.")
    _add_colab_auth_args(p_dl)
    p_dl.add_argument("--remote", required=True)
    p_dl.add_argument("--local", type=Path, required=True)

    p_dlm = sub.add_parser("download-manifest", help="Download a raw manifest and all WAV clips from Colab.")
    _add_colab_auth_args(p_dlm)
    p_dlm.add_argument("--remote-manifest", required=True)
    p_dlm.add_argument("--out-dir", type=Path, required=True)

    p_proc = sub.add_parser("process", help="Auto-trim silence and convert local audio to Godot 16-bit PCM WAV.")
    p_proc.add_argument("--in-dir", type=Path, default=None, help="Input directory containing WAV/FLAC/OGG files.")
    p_proc.add_argument("--out-dir", type=Path, default=None, help="Output directory for Godot-ready WAVs.")
    p_proc.add_argument("--in-file", type=Path, default=None, help="Process a single input file instead of a directory.")
    p_proc.add_argument("--out-file", type=Path, default=None, help="Output path when using --in-file.")
    p_proc.add_argument("--manifest", type=Path, default=None, help="Optional jobs/raw manifest for per-clip overrides.")
    p_proc.add_argument("--recursive", action="store_true", help="Recursively process nested subdirectories.")
    _add_dsp_args(p_proc)

    p_pull = sub.add_parser("pull-and-process", help="Download Colab raw WAVs and run local Godot WAV processing.")
    _add_colab_auth_args(p_pull)
    p_pull.add_argument("--remote-manifest", required=True)
    p_pull.add_argument("--raw-dir", type=Path, required=True, help="Local directory to archive raw Colab WAVs.")
    p_pull.add_argument("--out-dir", type=Path, required=True, help="Local directory for processed Godot WAVs.")
    p_pull.add_argument("--manifest", type=Path, default=None, help="Optional override manifest (defaults to downloaded raw manifest).")
    _add_dsp_args(p_pull)

    p_init = sub.add_parser("init-manifest", help="Copy a starter SFX job manifest template.")
    p_init.add_argument("--out", type=Path, required=True)
    p_init.add_argument("--template", default="rpg_combat_starter")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    dispatch = {
        "sync-runtime": cmd_sync_runtime,
        "upload": cmd_upload,
        "download": cmd_download,
        "download-manifest": lambda a: download_manifest_clips(a.colab_url, a.token, a.remote_manifest, a.out_dir),
        "process": cmd_process,
        "pull-and-process": cmd_pull_and_process,
        "init-manifest": cmd_init_manifest,
    }
    result = dispatch[args.command](args)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
