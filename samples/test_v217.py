# -*- coding: utf-8 -*-
"""v2.17 专项：清理规则补强 + 热词回声守卫 + 空闲卸载 + 模型哈希校验。

本轮落地（2026-12-12 按用户「按推荐落地」的授权，来自 Voxt 调研）：
  1. 自我更正规则：「X，不对，是 Y」→「Y」，X 前的「是/看一下」等前缀保留；
     保守阈值（被更正项 ≤12 字、不含「的」），长定语与否定句不误伤。
  2. 思考过程词：我想想 / 让我想想 / 我想一下 / 我想一想 进「口头冗余」组；
     「我看看」保留（语料里都带实际动作）。
  3. 热词回声守卫：无语音片段会把整张热词表当内容吐出来；
     讲稿轨剔除，字幕轨不动；判据 3 个不同热词 + 覆盖 ≥85% + ≤60 字。
  4. 本地润色模型空闲 10 分钟自动卸载。
  5. model-catalog 登记 SHA-256，自检只在 --hash 时校验。

红线：「我们 / 咱们」仍无条件删；terms/ rules/ prompts/ 只做了词表新增，
未删任何既有词与规则；字幕轨仍只存识别原文。
"""
import json
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

import clean_transcript as CT   # noqa: E402
import llm_polish as LP         # noqa: E402

PASS = FAIL = 0


def ok(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name}  {detail}")


def _cleaner(off_self=False):
    rules = CT.load_rules(BASE / "rules" / "filler_words.json")
    if off_self:
        rules = json.loads(json.dumps(rules))
        rules["self_correction"] = {"enabled": False}
    return CT.Cleaner(rules, CT.load_corrections(BASE / "terms" / "corrections.txt"),
                      itn=True, termfix=True, termfix_auto=True)


def _hotwords():
    out = []
    for line in (BASE / "terms" / "hotwords.txt").read_text(encoding="utf-8-sig").splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            w = s.split("|", 1)[0].strip()
            if w:
                out.append(w)
    return out


def main():
    web = (BASE / "web/index.html").read_text(encoding="utf-8")
    srv = (BASE / "server.py").read_text(encoding="utf-8")
    tr = (BASE / "transcribe.py").read_text(encoding="utf-8")
    cl = (BASE / "clean_transcript.py").read_text(encoding="utf-8")
    lp = (BASE / "llm_polish.py").read_text(encoding="utf-8")

    # ─────────────────────── 红线 ───────────────────────
    print("\n[红线] 用户硬命令与既有策略")
    rules = json.loads((BASE / "rules/filler_words.json").read_text(encoding="utf-8-sig"))
    words = rules["groups"]["语气词"]["words"]
    ok("「我们」仍无条件删除", "我们" in words)
    ok("「咱们」仍无条件删除", "咱们" in words)
    ok("语气词 mode=always", rules["groups"]["语气词"].get("mode") == "always")
    ok("没有删掉既有语气词", all(w in words for w in ("呃", "嗯", "啊", "然后")))
    ok("提示词目录未动", (BASE / "prompts").is_dir())
    ok("SYSTEM 提示词未改", "熟悉药品、医疗器械、化妆品监管工作的文字编辑" in lp)
    ok("字幕轨不改写（只在讲稿轨剔除回声）", "字幕轨保留" in tr)

    # ─────────────────── 自我更正 ───────────────────
    print("\n[自我更正] 保留改口后的那一半")
    c = _cleaner()
    cases = [
        ("第一百二十条，不对，是一百二十一条", "121条", "一百二十条"),
        ("三百五十万，哦不是，是三百五十块", "三百五十块", "三百五十万"),
        ("这个文件是医疗器械注册管理办法，不对，是医疗器械生产监督管理办法",
         "这个文件是医疗器械生产监督管理办法", "注册管理办法"),
        ("看一下第五款，不对，是第六款", "看一下第六款", "第五款"),
    ]
    for src, want, gone in cases:
        out, ch, _ = c.clean(src)
        ok(f"改口：{src[:14]}…", want in out and gone not in out, out)

    neg = "这个问题不是我们造成的，是我们监管不到位"
    out, _, _ = c.clean(neg)
    ok("否定句不误伤", "不是造成的" in out and "监管不到位" in out, out)

    long = "刚才讲到的那一整套质量管理体系核查的流程和具体要求，不对，是我们下一节课要讲的内容"
    out, _, _ = c.clean(long)
    ok("长定语不误伤（不删半句）", "质量管理体系核查的流程和具体要求" in out, out)

    off = _cleaner(off_self=True)
    out, _, _ = off.clean("一百二十条，不对，是一百二十一条")
    # 关掉后不再合并改口：原句两半都在（数字会被 ITN 规整，不能拿中文串比）
    ok("开关可关（enabled=false）", "不对" in out and "120条" in out and "121条" in out, out)

    ok("变更记录写明改口", any(a == "自我更正" for a, _b, _n in
                              c.clean("第五款，不对，是第六款")[1]))

    # ─────────────────── 思考过程词 ───────────────────
    print("\n[思考过程] 只删明确无信息量的")
    out, _, _ = c.clean("我想想，这个应该是二零二三年发布的。")
    ok("删「我想想」", "我想想" not in out and "2023年" in out, out)
    out, _, _ = c.clean("让我想想，第一百二十七条是怎么规定的。")
    ok("删「让我想想」", "让我想想" not in out and "第一百二十七条" in out, out)
    out, _, _ = c.clean("我看看这个问题，医疗器械相关专业怎么理解。")
    ok("保留有动作含义的「我看看」", "我看看这个问题" in out, out)
    ok("新词进了口头冗余组",
       all(w in rules["groups"]["口头冗余"]["words"]
           for w in ("我想想", "让我想想", "我想一下", "我想一想")))

    # ─────────────────── 热词回声 ───────────────────
    print("\n[热词回声] 只认纯热词列表，不误伤正常引用")
    hw = _hotwords()
    ok("热词表可读（≥100）", len(hw) >= 100, len(hw))
    echo = "医疗器械注册质量管理体系核查指南，医疗器械生产质量管理规范，医疗器械经营质量管理规范"
    ok("纯热词串命中", len(CT.hotword_echo(echo, hw)) >= 3, CT.hotword_echo(echo, hw))
    normal = "按照医疗器械生产质量管理规范、医疗器械经营质量管理规范的要求开展检查"
    ok("正常引用不命中", CT.hotword_echo(normal, hw) == [], CT.hotword_echo(normal, hw))
    ok("两个热词不命中",
       CT.hotword_echo("医疗器械生产质量管理规范和医疗器械经营质量管理规范", hw) == [])
    ok("长句不命中", CT.hotword_echo(normal * 2, hw) == [])
    ok("少于 3 个热词直接放过", CT.hotword_echo(echo, hw[:2]) == [])
    ok("流水线接入讲稿轨", "hits = ct.hotword_echo(ln, echo_words)" in tr)
    ok("报告里有热词回声段", "## 热词回声（讲稿轨已剔除，字幕轨保留）" in tr)
    ok("返回 echo_dropped", '"echo_dropped": echo_dropped' in tr)

    # ─────────────────── 空闲卸载 ───────────────────
    print("\n[空闲卸载] 10 分钟不用就放内存")
    old_llm, old_used = LP._LLM, LP._LAST_USED
    try:
        LP._LLM = object()
        LP._LAST_USED = time.monotonic() - 700
        ok("空闲 700s → 释放", LP.maybe_release_idle(600) and LP._LLM is None)
        LP._LLM = object()
        LP._LAST_USED = time.monotonic()
        ok("刚用过 → 不释放", (not LP.maybe_release_idle(600)) and LP._LLM is not None)
        LP._LAST_USED = time.monotonic() - 700
        ok("阈值 0 → 关闭", not LP.maybe_release_idle(0))
        ok("默认 600 秒", LP.IDLE_RELEASE_SEC == 600)
        ok("服务有后台巡检线程", "_llm_idle_loop" in srv and "llm-idle" in srv)
        ok("每块刷新空闲计时", lp.count("mark_used()") >= 3)
    finally:
        LP._LLM, LP._LAST_USED = old_llm, old_used

    # ─────────────────── 哈希登记 ───────────────────
    print("\n[模型校验] catalog 已登记 SHA-256")
    cat = json.loads((BASE / "assets/model-catalog.json").read_text(encoding="utf-8"))
    byid = {it["id"]: it for it in cat["items"]}
    for i in ("asr-qwen3-1.7b", "asr-qwen3-aligner-0.6b", "asr-funasr-paraformer",
              "llm-qwen3-4b-gguf"):
        ok(f"{i} 已登记", bool(byid.get(i, {}).get("sha256")), byid.get(i, {}).get("sha256"))
    ok("哈希为 64 位十六进制",
       all(len(h) == 64 and all(ch in "0123456789abcdef" for ch in h)
           for it in cat["items"] for h in (it.get("sha256") or {}).values()))
    sc = (BASE / "tools" / "selfcheck.py").read_text(encoding="utf-8")
    ok("自检只在 --hash 时校验", "if do_hash and item.get(\"sha256\")" in sc)

    # ─────────────────── 评测脚本 ───────────────────
    print("\n[评测] 规则改动有数据可依")
    sys.path.insert(0, str(BASE / "samples"))
    import eval_clean  # noqa: E402
    r = eval_clean.run(verbose=False)
    ok("评测用例全过", r["passed"] == r["total"], f"{r['passed']}/{r['total']}")
    ok("语气词残留为 0", r["filler_left"] == 0, r["filler_left"])
    ok("用例覆盖改口与反例", any("改口" in x["id"] for x in r["rows"])
       and any("反例" in x["id"] for x in r["rows"]))

    print(f"\n{'='*60}\n{PASS} passed, {FAIL} failed")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
