# -*- coding: utf-8 -*-
"""v2.23 自证探针：主动用异常 / 超大 / 重复 / 中途失败输入去弄坏刚修的功能，
报告「试了什么、看到了什么」。不是合格门槛，而是改动后的抗压自证。
运行：python samples/test_audit_v223_adversarial.py
"""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

import queue_state as QS          # noqa: E402
import cloud_llm as CL            # noqa: E402
import clean_transcript as CT     # noqa: E402
import learn as LN                # noqa: E402
import slice_cache as SC          # noqa: E402
import transcribe as T            # noqa: E402


def note(s):
    print("  • " + s, flush=True)


def p_ensure_wav_corrupt(tmp):
    print("[异常输入] 损坏音频转码")
    src = tmp / "bad.mp3"
    src.write_bytes(os.urandom(4096))      # 纯随机字节，不是合法音频
    out = tmp / "wavout"
    out.mkdir()
    try:
        T.ensure_wav(src, out, stem="bad")
        note("意外：损坏音频竟转码成功")
    except RuntimeError as exc:
        note(f"按预期抛 RuntimeError：{str(exc)[:60]}…")
    dst = out / "bad.16k.wav"
    leftovers = list(out.glob("*.tmp")) + list(out.glob("*.wav"))
    note(f"目标 wav 存在={dst.exists()}；目录残留文件={[p.name for p in leftovers]}（应无半截 wav）")


def p_ensure_wav_twice(tmp):
    print("[重复操作] 同一文件连续转码两遍")
    import wave
    src = tmp / "tone.wav"
    with wave.open(str(src), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 16000)
    out = tmp / "wavout2"; out.mkdir()
    d1 = T.ensure_wav(src, out, stem="tone")
    m1 = d1.stat().st_mtime_ns
    d2 = T.ensure_wav(src, out, stem="tone")
    note(f"两次返回同一文件={d1 == d2}；第二次复用未重转（mtime 不变={d2.stat().st_mtime_ns == m1}）")


def p_hotword_huge(tmp):
    print("[超大输入] 热词回声判定遇超长文本 / 元字符热词")
    huge = "药品经营质量管理规范" * 20000      # ~20 万字
    t0 = time.time()
    r = CT.hotword_echo(huge, ["药品经营质量管理规范", "GSP+认证", "测试**词"])
    note(f"20 万字文本返回={r}（超阈值应直接 []），耗时 {time.time() - t0:.3f}s（应秒级）")
    r2 = CT.hotword_echo("正常讲课", ["a**b", "c++d", "e??f", "(g)"])
    note(f"全元字符热词不崩溃，返回={r2}")


def p_config_extreme(tmp):
    print("[异常输入] 队列配置 NaN / Inf / 嵌套坏值")
    cfg = tmp / "q.json"
    cfg.write_text(json.dumps({"start_at": float("inf"), "auto_retry": 999,
                               "watch_interval": -5}), encoding="utf-8")
    old = QS.CONFIG; QS.CONFIG = cfg
    try:
        st = QS.load()
        note(f"Inf start_at → {st['start_at']}（应 None）；auto_retry 999 → {st['auto_retry']}（夹到 5）；"
             f"watch_interval -5 → {st['watch_interval']}（夹到 ≥10）")
    finally:
        QS.CONFIG = old


def p_accept_twice(tmp):
    print("[重复操作] 同一候选连续采纳两遍")
    stats = tmp / "s.json"; corr = tmp / "c.txt"
    stats.write_text(json.dumps({"管里=>管理": {"n": 3, "kind": "correction",
                                              "stems": ["s"], "ignored": False}}),
                     encoding="utf-8")
    olds = (LN.STATS, LN.CORRECTIONS, LN.ALIASES)
    LN.STATS, LN.CORRECTIONS, LN.ALIASES = stats, corr, tmp / "a.txt"
    try:
        ok1, msg1 = LN.accept("管里=>管理")
        ok2, msg2 = LN.accept("管里=>管理")
        lines = corr.read_text(encoding="utf-8").splitlines()
        note(f"第一次写入={ok1}；第二次={ok2}（应 False，提示已有）；词表行数={len(lines)}（应 1，不重复）")
        note(f"第二次提示：{msg2}")
    finally:
        LN.STATS, LN.CORRECTIONS, LN.ALIASES = olds


def p_slice_put_twice(tmp):
    print("[重复操作 + 中途失败] 同一分片连续写两遍 / 替换中途失败")
    c = SC.SliceCache(tmp / "sl", "k")
    c.put(0, {"text": "第一版", "timestamp": [[0, 100]], "sents": []})
    c.put(0, {"text": "第二版", "timestamp": [[0, 200]], "sents": []})
    note(f"同片写两遍后读回={c.get(0)['text']}（应第二版，无损坏）")
    real = os.replace
    def boom(s, d):
        raise OSError("mid-write failure")
    os.replace = boom
    try:
        try:
            c.put(1, {"text": "第三版", "timestamp": [], "sents": []})
        except OSError:
            pass
        note(f"替换失败后第 1 片存在={c.get(1) is not None}（应 False）；"
             f"临时垃圾={list((tmp / 'sl' / 'k').glob('*.tmp'))}（应空）；"
             f"第 0 片完好={c.get(0)['text'] == '第二版'}")
    finally:
        os.replace = real


def p_write_outputs_empty(tmp):
    print("[边界输入] 空文本识别结果落盘")
    out = tmp / "wo"; out.mkdir()
    item = {"text": "", "sentence_info": [], "timestamp": []}
    try:
        r = T.write_outputs(item, "empty", out, {"duration_ms": 0})
        note(f"空稿落盘成功 cues={r['cues']} chars={r['chars']}；"
             f"raw.txt 存在={(out / 'empty.raw.txt').exists()}")
    except Exception as exc:
        note(f"空稿落盘抛错：{repr(exc)}")


def main():
    tmp = Path(tempfile.mkdtemp(prefix="v223adv_"))
    p_ensure_wav_corrupt(tmp)
    p_ensure_wav_twice(tmp)
    p_hotword_huge(tmp)
    p_config_extreme(tmp)
    p_accept_twice(tmp)
    p_slice_put_twice(tmp)
    p_write_outputs_empty(tmp)
    print("\n自证探针运行完毕（观察项见上）。")
    return 0


if __name__ == "__main__":
    sys.exit(main())