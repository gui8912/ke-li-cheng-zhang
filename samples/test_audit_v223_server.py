# -*- coding: utf-8 -*-
"""v2.23 稳定性审计回归（server）：阻塞型 async 端点、api_audio 越权、device 选项、
skip_done 全局污染、save_terms 并发丢更新、peaks 坏缓存、_load_jobs 缺 logs。

要求「旧代码失败、新代码通过」。导入 server 会启动后台线程（与正常启动一致），
测试用临时目录替换 OUT/JOBS/PEAKS/RULES 等全局量，不污染真实产物。
运行：python samples/test_audit_v223_server.py
"""
import asyncio
import inspect
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

import server as S                # noqa: E402

PASS = []


def ok(name, cond, extra=""):
    PASS.append((name, bool(cond)))
    print(f"  {'✓' if cond else '✗'} {name}{(' — ' + str(extra)) if extra and not cond else ''}")


def t_sync_endpoints():
    print("[server] 阻塞型端点改同步 def（不再卡死事件循环）")
    for fn in ("api_link", "task_status", "get_draft", "api_revise",
               "api_revise_export", "api_revise_versions"):
        f = getattr(S, fn)
        ok(f"{fn} 非协程（进线程池）", not inspect.iscoroutinefunction(f),
           "仍是 async def" if inspect.iscoroutinefunction(f) else "")


def t_api_audio_whitelist(tmp):
    print("[server] /api/audio 只服务 TTS 产物，内部文件不再被读走")
    out = tmp / "out_audio"
    (out / "_jobs").mkdir(parents=True)
    secret = out / "_jobs" / "secret.json"
    secret.write_text(json.dumps({"path": "C:/private", "opts": {}}), encoding="utf-8")
    tts = out / "_tts_ok.mp3"
    tts.write_bytes(b"ID3fake-mp3")
    old_out = S.OUT
    S.OUT = out
    try:
        r = asyncio.run(S.api_audio("_jobs/secret.json"))
        ok("内部 job 文件被拒（404）", getattr(r, "status_code", 200) == 404,
           getattr(r, "status_code", "FileResponse(200)"))
        r2 = asyncio.run(S.api_audio("_tts_ok.mp3"))
        ok("合法 TTS 产物仍可播放", getattr(r2, "status_code", 200) == 200,
           getattr(r2, "status_code", None))
        r3 = asyncio.run(S.api_audio("../../server.py"))
        ok("路径穿越仍被拒", getattr(r3, "status_code", 200) == 404,
           getattr(r3, "status_code", None))
    finally:
        S.OUT = old_out


class _StubQ:
    def put(self, *a, **k):
        pass

    def push_front(self, *a, **k):
        pass

    def snapshot(self):
        return []

    def task_done(self):
        pass


def t_device_option(tmp):
    print("[server] 批量入队 device 选项不再被静默丢弃")
    media = tmp / "media_dev"
    media.mkdir()
    f = media / "x.mp3"
    f.write_bytes(b"x" * 64)
    old = (S.UPLOADS, S.TASKS, S.JOB_Q, S.MEDIA)
    S.UPLOADS = {"fid": {"name": "x.mp3", "path": str(f), "kind": "audio"}}
    S.TASKS = {}
    S.JOB_Q = _StubQ()
    S.MEDIA = media
    old_skip = S.QSTATE.get("skip_done")
    S.QSTATE["skip_done"] = False
    try:
        tid, err = S._enqueue_upload("fid", {"device": "cpu", "clean": True})
        ok("入队成功", tid is not None, err)
        ok("device=cpu 写进任务", tid and S.TASKS[tid].get("device") == "cpu",
           S.TASKS.get(tid, {}).get("device", "<缺失>"))
        ok("入队不改全局 skip_done", S.QSTATE.get("skip_done") is False,
           S.QSTATE.get("skip_done"))
        # skip_done 按本次请求透传：全局 True 时本次显式 False 仍应入队
        S.QSTATE["skip_done"] = True
        try:
            tid2, err2 = S._enqueue_upload("fid", {"device": "auto"}, skip_done=False)
            ok("skip_done 透传生效（不污染全局）", tid2 is not None, err2)
        except TypeError as exc:
            ok("skip_done 透传生效（不污染全局）", False, repr(exc))
        ok("全局 skip_done 未被本次请求改写", S.QSTATE.get("skip_done") is True,
           S.QSTATE.get("skip_done"))
    finally:
        S.UPLOADS, S.TASKS, S.JOB_Q, S.MEDIA = old
        S.QSTATE["skip_done"] = old_skip


def t_save_terms_concurrent(tmp):
    print("[server] 并发保存词表不丢更新（读-改-写串行）")
    rules = tmp / "filler.json"
    rules.write_text(json.dumps({"groups": {
        "语气词": {"words": ["嗯"], "mode": "a"},
        "句首填充": {"words": ["那个"], "mode": "b"},
    }}, ensure_ascii=False), encoding="utf-8")
    old_rules, old_aw = S.RULES, S._atomic_write
    S.RULES = rules
    real_aw = old_aw

    def slow_aw(p, text):
        time.sleep(0.01)              # 放大旧代码无锁读-改-写窗口
        return real_aw(p, text)

    S._atomic_write = slow_aw
    try:
        errs = []

        def wa():
            try:
                S.save_terms({"groups": {"语气词": ["嗯", "啊"]}})
            except Exception as exc:
                errs.append(repr(exc))

        def wb():
            try:
                S.save_terms({"groups": {"句首填充": ["那个", "这个"]}})
            except Exception as exc:
                errs.append(repr(exc))
        ta, tb = threading.Thread(target=wa), threading.Thread(target=wb)
        ta.start(); tb.start(); ta.join(); tb.join()
        cfg = json.loads(rules.read_text(encoding="utf-8"))
        g = cfg["groups"]
        ok("并发保存无异常", not errs, errs[:2])
        ok("语气词更新保留", g["语气词"]["words"] == ["嗯", "啊"], g["语气词"]["words"])
        ok("句首填充更新保留", g["句首填充"]["words"] == ["那个", "这个"], g["句首填充"]["words"])
        ok("规则字段 mode 未被误改", g["语气词"]["mode"] == "a" and g["句首填充"]["mode"] == "b")
    finally:
        S.RULES, S._atomic_write = old_rules, old_aw


def t_peaks_bad_cache(tmp):
    print("[server] 波形坏缓存（缺 maxs/duration）自动重建，不再 KeyError 500")
    out = tmp / "out_peaks"
    peaks = out / "_peaks"
    peaks.mkdir(parents=True)
    wav = out / "les.16k.wav"
    wav.write_bytes(b"RIFFxxxxWAVEfmt ")
    (peaks / "les.json").write_text(json.dumps({"mins": [0.1, 0.2]}), encoding="utf-8")
    old = (S.OUT, S.PEAKS, S._compute_peaks)
    S.OUT, S.PEAKS = out, peaks
    S._compute_peaks = lambda src: {"duration": 1.0, "bucket_ms": 100,
                                    "mins": [0.1, 0.2], "maxs": [0.3, 0.4]}
    try:
        try:
            r = S.api_peaks(stem="les", n=100)
            good = isinstance(r, dict) and "duration" in r and "maxs" in r
            ok("坏缓存被重建而非 500", good, getattr(r, "status_code", r))
        except Exception as exc:
            ok("坏缓存被重建而非 500", False, repr(exc))
    finally:
        S.OUT, S.PEAKS, S._compute_peaks = old


def t_load_jobs_logs(tmp):
    print("[server] 恢复缺 logs 键的任务文件不再 KeyError")
    jobs = tmp / "jobs"
    jobs.mkdir()
    (jobs / "j1.json").write_text(json.dumps(
        {"id": "j1", "status": "done", "name": "x.mp3"}), encoding="utf-8")
    old_jobs, old_tasks = S.JOBS, S.TASKS
    S.JOBS, S.TASKS = jobs, {}
    try:
        S._load_jobs()
        t = S.TASKS.get("j1")
        ok("任务被恢复", t is not None, list(S.TASKS))
        ok("logs 被补齐为列表", t is not None and isinstance(t.get("logs"), list),
           t.get("logs", "<缺失>") if t else None)
    finally:
        S.JOBS, S.TASKS = old_jobs, old_tasks


def main():
    tmp = Path(tempfile.mkdtemp(prefix="v223s_"))
    t_sync_endpoints()
    t_api_audio_whitelist(tmp)
    t_device_option(tmp)
    t_save_terms_concurrent(tmp)
    t_peaks_bad_cache(tmp)
    t_load_jobs_logs(tmp)
    bad = [n for n, c in PASS if not c]
    print(f"\n{len(PASS) - len(bad)}/{len(PASS)} 通过")
    if bad:
        print("失败：" + "、".join(bad))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())