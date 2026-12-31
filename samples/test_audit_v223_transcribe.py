# -*- coding: utf-8 -*-
"""v2.23 稳定性审计回归（transcribe）：ensure_wav 超时 + 原子转码、write_outputs 原子写。

要求「旧代码失败、新代码通过」。离线、临时目录、假 ffmpeg，不加载模型。
运行：python samples/test_audit_v223_transcribe.py
"""
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

import transcribe as T            # noqa: E402

PASS = []


def ok(name, cond, extra=""):
    PASS.append((name, bool(cond)))
    print(f"  {'✓' if cond else '✗'} {name}{(' — ' + str(extra)) if extra and not cond else ''}")


def _fake_ffmpeg(monkey_exe="ffmpeg"):
    import imageio_ffmpeg
    return imageio_ffmpeg, monkey_exe


def t_ensure_wav_timeout_kwarg(tmp):
    print("[ensure_wav] 转码带超时上限（损坏输入不再永久挂死队列线程）")
    src = tmp / "a.mp3"
    src.write_bytes(b"not really audio")
    outdir = tmp / "out"
    outdir.mkdir()
    import imageio_ffmpeg
    real_exe = imageio_ffmpeg.get_ffmpeg_exe
    real_run = T.subprocess.run
    imageio_ffmpeg.get_ffmpeg_exe = lambda: "ffmpeg"
    captured = {}

    def fake_run(cmd, **kw):
        captured.update(kw)
        captured["cmd"] = cmd
        Path(cmd[-1]).write_bytes(b"RIFFxxxxWAVEfmt ")   # 写一个占位 wav
        return types.SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

    T.subprocess.run = fake_run
    try:
        T.ensure_wav(src, outdir, stem="a")
        ok("subprocess.run 收到 timeout 参数", "timeout" in captured, captured.keys())
        ok("timeout 取 FFMPEG_TIMEOUT 常量", captured.get("timeout") == T.FFMPEG_TIMEOUT,
           captured.get("timeout"))
    except Exception as exc:
        ok("subprocess.run 收到 timeout 参数", False, repr(exc))
    finally:
        imageio_ffmpeg.get_ffmpeg_exe = real_exe
        T.subprocess.run = real_run


def t_ensure_wav_atomic_on_timeout(tmp):
    print("[ensure_wav] 转码中途超时：不留半截 wav（旧实现直接写 dst 会复用截断音频）")
    src = tmp / "b.mp3"
    src.write_bytes(b"x")
    outdir = tmp / "out2"
    outdir.mkdir()
    dst = outdir / "b.16k.wav"
    import imageio_ffmpeg
    real_exe = imageio_ffmpeg.get_ffmpeg_exe
    real_run = T.subprocess.run
    imageio_ffmpeg.get_ffmpeg_exe = lambda: "ffmpeg"

    def fake_run(cmd, **kw):
        # 模拟 ffmpeg 已写出半截文件后卡死被超时 kill
        Path(cmd[-1]).write_bytes(b"RIFF-half-written")
        raise subprocess.TimeoutExpired(cmd, kw.get("timeout", 1))

    T.subprocess.run = fake_run
    try:
        try:
            T.ensure_wav(src, outdir, stem="b")
        except Exception:
            pass
        ok("超时后目标 wav 不存在（半截临时文件已清）", not dst.exists(),
           "dst 仍存在=%s" % dst.exists())
    finally:
        imageio_ffmpeg.get_ffmpeg_exe = real_exe
        T.subprocess.run = real_run


def t_ensure_wav_atomic_on_fail(tmp):
    print("[ensure_wav] 转码失败（returncode!=0）：同样不留半截 wav")
    src = tmp / "c.mp3"
    src.write_bytes(b"x")
    outdir = tmp / "out3"
    outdir.mkdir()
    dst = outdir / "c.16k.wav"
    import imageio_ffmpeg
    real_exe = imageio_ffmpeg.get_ffmpeg_exe
    real_run = T.subprocess.run
    imageio_ffmpeg.get_ffmpeg_exe = lambda: "ffmpeg"

    def fake_run(cmd, **kw):
        Path(cmd[-1]).write_bytes(b"RIFF-half")
        return types.SimpleNamespace(returncode=1, stdout=b"", stderr=b"boom")

    T.subprocess.run = fake_run
    try:
        try:
            T.ensure_wav(src, outdir, stem="c")
        except Exception:
            pass
        ok("失败后目标 wav 不存在", not dst.exists(), "dst 仍存在=%s" % dst.exists())
    finally:
        imageio_ffmpeg.get_ffmpeg_exe = real_exe
        T.subprocess.run = real_run


def t_write_outputs_atomic(tmp):
    print("[write_outputs] 替换失败时原产物不被半截覆盖（原子写）")
    outdir = tmp / "wo"
    outdir.mkdir()
    stem = "lesson"
    raw_txt = outdir / f"{stem}.raw.txt"
    raw_txt.write_text("ORIGINAL", encoding="utf-8")
    item = {"text": "你好世界。",
            "sentence_info": [{"text": "你好世界。", "start": 0, "end": 400}],
            "timestamp": [[0, 80], [80, 160], [160, 240], [240, 320], [320, 400]]}
    meta = {"duration_ms": 400}
    real_replace = os.replace

    def fail_replace(src, dst):
        raise OSError("simulated replace failure")

    os.replace = fail_replace
    try:
        try:
            T.write_outputs(item, stem, outdir, meta)
        except Exception:
            pass
        ok("替换失败后 raw.txt 仍为原内容", raw_txt.read_text(encoding="utf-8") == "ORIGINAL",
           raw_txt.read_text(encoding="utf-8"))
        leftovers = list(outdir.glob("*.tmp"))
        ok("失败不留临时垃圾", not leftovers, leftovers)
    finally:
        os.replace = real_replace


def main():
    tmp = Path(tempfile.mkdtemp(prefix="v223t_"))
    t_ensure_wav_timeout_kwarg(tmp)
    t_ensure_wav_atomic_on_timeout(tmp)
    t_ensure_wav_atomic_on_fail(tmp)
    t_write_outputs_atomic(tmp)
    bad = [n for n, c in PASS if not c]
    print(f"\n{len(PASS) - len(bad)}/{len(PASS)} 通过")
    if bad:
        print("失败：" + "、".join(bad))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())