# -*- coding: utf-8 -*-
"""v2.23 稳定性审计回归（模块层）：queue_state / cloud_llm / clean_transcript /
learn / device_auto / slice_cache。

每项都针对一个已修根因，要求「旧代码失败、新代码通过」。全部离线、自带临时目录，
不碰真实 config / terms / out。运行：python samples/test_audit_v223.py
"""
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

import queue_state as QS          # noqa: E402
import cloud_llm as CL            # noqa: E402
import clean_transcript as CT     # noqa: E402
import learn as LN                # noqa: E402
import device_auto as DA          # noqa: E402
import slice_cache as SC          # noqa: E402

PASS = []


def ok(name, cond, extra=""):
    PASS.append((name, bool(cond)))
    print(f"  {'✓' if cond else '✗'} {name}{(' — ' + str(extra)) if extra and not cond else ''}")


# ─────────────────────── queue_state ───────────────────────

def t_queue_load_coerce(tmp):
    print("[queue] 损坏配置的类型净化（启动期 float / 监控线程 int 不再崩）")
    cfg = tmp / "queue.json"
    cfg.write_text(json.dumps({
        "start_at": "abc", "auto_retry": "x", "watch_interval": "y",
        "paused": "yes", "watch": 1, "skip_done": "no",
    }), encoding="utf-8")
    old = QS.CONFIG
    QS.CONFIG = cfg
    try:
        st = QS.load()
        ok("start_at 坏值回落 None", st["start_at"] is None, st["start_at"])
        try:
            v = float(st["start_at"]) if st["start_at"] is not None else 0.0
            ok("start_at 可被 float() 安全消费（server 启动期同款调用）", v == 0.0, v)
        except Exception as exc:
            ok("start_at 可被 float() 安全消费（server 启动期同款调用）", False, repr(exc))
        ok("auto_retry 坏值回落整数默认", isinstance(st["auto_retry"], int), st["auto_retry"])
        ok("watch_interval 坏值回落整数默认",
           isinstance(st["watch_interval"], int) and st["watch_interval"] >= 10,
           st["watch_interval"])
        ok("布尔字段被净化为 bool", isinstance(st["paused"], bool) and isinstance(st["skip_done"], bool))
        # 合法值不被误改
        cfg.write_text(json.dumps({"start_at": 123.5, "auto_retry": 3, "watch_interval": 90}),
                       encoding="utf-8")
        st2 = QS.load()
        ok("合法 start_at 保留", st2["start_at"] == 123.5, st2["start_at"])
        ok("合法 auto_retry 保留", st2["auto_retry"] == 3, st2["auto_retry"])
    finally:
        QS.CONFIG = old


def t_queue_save_atomic(tmp):
    print("[queue] 并发 save：uuid 临时名 + 串行，不再 FileNotFoundError")
    cfg = tmp / "queue_save.json"
    old = QS.CONFIG
    QS.CONFIG = cfg
    seen, errs = [], []
    real_replace = os.replace

    def spy(src, dst):
        seen.append(Path(src).name)
        time.sleep(0.002)             # 放大旧代码固定临时名的碰撞窗口
        return real_replace(src, dst)

    os.replace = spy
    try:
        def worker(i):
            try:
                for _ in range(8):
                    QS.save({"paused": bool(i % 2), "auto_retry": i % 5})
            except Exception as exc:
                errs.append(repr(exc))
        ths = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        ok("并发 save 无异常", not errs, errs[:3])
        ok("临时名互不相同（uuid，非固定 PID 名）", len(seen) == len(set(seen)),
           f"{len(seen)} 次替换 / {len(set(seen))} 个不同临时名")
        ok("最终配置是合法 JSON", isinstance(json.loads(cfg.read_text(encoding="utf-8")), dict))
    finally:
        os.replace = real_replace
        QS.CONFIG = old


# ─────────────────────── cloud_llm ───────────────────────

def t_cloud_load_coerce(tmp):
    print("[cloud] 损坏配置数值净化：润色末段 cost_cny 不再 ValueError 丢整稿")
    cfg = tmp / "cloud_llm.json"
    cfg.write_text(json.dumps({
        "preset": "glm-4-flash", "price_in": "abc", "price_out": None,
        "timeout": "x", "max_tokens": "y", "enabled": True,
    }), encoding="utf-8")
    old = CL.CONFIG
    CL.CONFIG = cfg
    try:
        c = CL.load_config()
        ok("price_in 坏值回落 float", isinstance(c["price_in"], float), c["price_in"])
        ok("timeout 坏值回落整数", isinstance(c["timeout"], int), c["timeout"])
        ok("max_tokens 坏值回落整数", isinstance(c["max_tokens"], int), c["max_tokens"])
        try:
            v = CL.cost_cny({"prompt_tokens": 1000, "completion_tokens": 500})
            ok("cost_cny 不再抛 ValueError", isinstance(v, (int, float)), v)
        except Exception as exc:
            ok("cost_cny 不再抛 ValueError", False, repr(exc))
    finally:
        CL.CONFIG = old


def t_cloud_save_atomic(tmp):
    print("[cloud] 并发 save_config：uuid 临时名 + 串行锁")
    cfg = tmp / "cloud_save.json"
    old = CL.CONFIG
    CL.CONFIG = cfg
    seen, errs = [], []
    real_replace = os.replace

    def spy(src, dst):
        seen.append(Path(src).name)
        time.sleep(0.002)
        return real_replace(src, dst)

    os.replace = spy
    try:
        def worker(i):
            try:
                for _ in range(6):
                    CL.save_config({"preset": "glm-4-flash", "enabled": False,
                                    "price_in": i, "price_out": 0})
            except Exception as exc:
                errs.append(repr(exc))
        ths = [threading.Thread(target=worker, args=(i,)) for i in range(5)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        ok("并发 save_config 无异常", not errs, errs[:3])
        ok("临时名互不相同（uuid）", len(seen) == len(set(seen)),
           f"{len(seen)}/{len(set(seen))}")
    finally:
        os.replace = real_replace
        CL.CONFIG = old


# ─────────────────────── clean_transcript.hotword_echo ───────────────────────

def t_hotword_escape():
    print("[clean] 热词含正则元字符：不再 re.error 崩溃 / 不再误匹配")
    # 含 ** 的词在旧实现里让 re.compile 抛 re.error（nothing to repeat）
    bad = ["药品经营质量管理规范", "GSP+认证", "测试**词", "维生素C(片)"]
    try:
        r = CT.hotword_echo("这是一段正常的讲课内容，没有任何热词。", bad)
        ok("含元字符热词不抛 re.error", isinstance(r, list), r)
    except Exception as exc:
        ok("含元字符热词不抛 re.error", False, repr(exc))
    # 字面匹配：带括号的词只匹配字面，不应把无括号文本误判
    words = ["质量管理规范", "药品经营质量管理规范", "ABC(药品)"]
    r2 = CT.hotword_echo("ABC药品 ABC药品 ABC药品", words)
    ok("括号词按字面匹配（不误吞无括号文本）", r2 == [], r2)


# ─────────────────────── learn ───────────────────────

def t_learn_concurrent_accept(tmp):
    print("[learn] 并发采纳：读-改-写串行，采纳标记不丢")
    stats = tmp / "stats.json"
    corr = tmp / "corrections.txt"
    ali = tmp / "aliases.txt"
    stats.write_text(json.dumps({
        "管里=>管理": {"n": 3, "kind": "correction", "stems": ["s"], "ignored": False},
        "质量规范=>质量管理规范": {"n": 3, "kind": "correction", "stems": ["s"], "ignored": False},
    }), encoding="utf-8")
    olds = (LN.STATS, LN.CORRECTIONS, LN.ALIASES)
    LN.STATS, LN.CORRECTIONS, LN.ALIASES = stats, corr, ali
    real_load = LN._load

    def slow_load():
        d = real_load()
        time.sleep(0.01)              # 放大旧代码无锁读-改-写的丢更新窗口
        return d

    LN._load = slow_load
    try:
        errs = []

        def worker(k):
            try:
                LN.accept(k)
            except Exception as exc:
                errs.append(repr(exc))
        ths = [threading.Thread(target=worker, args=(k,))
               for k in ("管里=>管理", "质量规范=>质量管理规范")]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        d = json.loads(stats.read_text(encoding="utf-8"))
        ok("并发采纳无异常", not errs, errs[:2])
        ok("两条候选都被标记 accepted",
           d["管里=>管理"].get("accepted") and d["质量规范=>质量管理规范"].get("accepted"),
           {k: v.get("accepted") for k, v in d.items()})
        lines = corr.read_text(encoding="utf-8").splitlines() if corr.exists() else []
        ok("两条都写进词表", "管里=>管理" in lines and "质量规范=>质量管理规范" in lines, lines)
    finally:
        LN._load = real_load
        LN.STATS, LN.CORRECTIONS, LN.ALIASES = olds


# ─────────────────────── device_auto ───────────────────────

def t_device_state_corrupt(tmp):
    print("[device] 损坏的冷却 / 哨兵文件不再让 import 期崩溃")
    sf = tmp / "device_state.json"
    inf = tmp / "device_inflight.json"
    sf.write_text(json.dumps({"bad": {"xpu:0": {"until": "abc", "reason": "x"}},
                              "hits": {"xpu:0": 2}}), encoding="utf-8")
    inf.write_text(json.dumps({"asr": {"pid": "not-a-number"}}), encoding="utf-8")
    olds = (DA.STATE_FILE, DA.INFLIGHT_FILE)
    DA.STATE_FILE, DA.INFLIGHT_FILE = sf, inf
    try:
        try:
            DA._load_state()
            ok("_load_state 遇坏 until 不崩", True)
        except Exception as exc:
            ok("_load_state 遇坏 until 不崩", False, repr(exc))
        try:
            DA._recover_inflight()
            ok("_recover_inflight 遇坏 pid 不崩", True)
        except Exception as exc:
            ok("_recover_inflight 遇坏 pid 不崩", False, repr(exc))
    finally:
        DA.STATE_FILE, DA.INFLIGHT_FILE = olds
        DA._BAD.clear()
        DA._CRASH_HITS.clear()


# ─────────────────────── slice_cache ───────────────────────

def t_slice_put_retry(tmp):
    print("[slice] put 遇 Windows 瞬时占用重试，不再丢片")
    root = tmp / "slices"
    c = SC.SliceCache(root, "k1")
    real_replace = os.replace
    calls = {"n": 0}

    def flaky(src, dst):
        calls["n"] += 1
        if calls["n"] <= 2:           # 前两次撞占用，第三次成功
            raise PermissionError("simulated lock")
        return real_replace(src, dst)

    os.replace = flaky
    try:
        try:
            c.put(0, {"text": "你好", "timestamp": [[0, 100]], "sents": []})
            got = c.get(0)
            ok("瞬时占用后重试成功落盘", got is not None and got["text"] == "你好", got)
        except Exception as exc:
            ok("瞬时占用后重试成功落盘", False, repr(exc))
    finally:
        os.replace = real_replace


def t_slice_list_stat_guard(tmp):
    print("[slice] list_caches 排序期间目录被删不再 500")
    root = tmp / "slices2"
    root.mkdir(parents=True, exist_ok=True)
    c = SC.SliceCache(root, "k2")
    c.put(0, {"text": "x", "timestamp": [], "sents": []})
    real_iterdir = Path.iterdir

    def racing_iterdir(self):
        items = list(real_iterdir(self))
        # 模拟并发清理：列举后把目录删掉，旧代码排序键 x.stat() 会抛 OSError
        for d in items:
            if d.is_dir():
                import shutil
                shutil.rmtree(d, ignore_errors=True)
        return iter(items)

    Path.iterdir = racing_iterdir
    try:
        try:
            out = SC.list_caches(root)
            ok("目录被并发删除时 list_caches 不抛", isinstance(out, list), out)
        except Exception as exc:
            ok("目录被并发删除时 list_caches 不抛", False, repr(exc))
    finally:
        Path.iterdir = real_iterdir


def main():
    tmp = Path(tempfile.mkdtemp(prefix="v223_"))
    t_queue_load_coerce(tmp)
    t_queue_save_atomic(tmp)
    t_cloud_load_coerce(tmp)
    t_cloud_save_atomic(tmp)
    t_hotword_escape()
    t_learn_concurrent_accept(tmp)
    t_device_state_corrupt(tmp)
    t_slice_put_retry(tmp)
    t_slice_list_stat_guard(tmp)
    bad = [n for n, c in PASS if not c]
    print(f"\n{len(PASS) - len(bad)}/{len(PASS)} 通过")
    if bad:
        print("失败：" + "、".join(bad))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())