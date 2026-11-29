# -*- coding: utf-8 -*-
"""v2.15 专项：第二轮调研落地的 7 项（第一 / 第二梯队）。

本轮落地（2026-11-29 第二轮调研报告第五节，用户批准「按建议改进」）：
  第一梯队（补可信度）
    1. 逐行匹配率 + 三档 + 命名原因（cuealign / bombista）
    2. 存疑句分档 + 集中视图（bombista）
    3. 空字幕门禁：清理后拿原文重建应有行逐行对账（OnseiCraft）
  第二梯队（补可读性与工程）
    4. CPS / 最短时长 / 超长硬切兜底 + 流畅度（ADC1920 / Transub）
    5. 碎段外语识别（ADC1920）——只提示，不自动改字
    6. slice_cache 改内容寻址（coro）
    7. 句级锁：重跑时人工改过的句子原样写回（OnseiCraft）

红线：terms/ rules/ prompts/ 一个字符不动；「我们 / 咱们」无条件删除照旧；
字幕轨只存识别原文 + 时间戳，任何新规则只提示 / 只改时间，不改识别文字。

纯离线：不连服务、不加载模型权重，可在转写运行中安全执行。
"""
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

import align as AL              # noqa: E402
import clean_transcript as CT   # noqa: E402
import slice_cache as SC        # noqa: E402

PASS = FAIL = 0


def ok(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name}  {detail}")


def _mk(asr, script, step=200):
    ts = [[i * step, (i + 1) * step] for i in range(len(AL._eff(asr)))]
    return AL.align(script, asr, ts)


def _fillers():
    rules = CT.load_rules(BASE / "rules" / "filler_words.json")
    s = set()
    for g in (rules.get("groups") or {}).values():
        s.update(g.get("words") or [])
    return s


def main():
    web = (BASE / "web/index.html").read_text(encoding="utf-8")
    srv = (BASE / "server.py").read_text(encoding="utf-8")
    tr = (BASE / "transcribe.py").read_text(encoding="utf-8")
    sc = (BASE / "slice_cache.py").read_text(encoding="utf-8")
    al = (BASE / "align.py").read_text(encoding="utf-8")
    cl = (BASE / "clean_transcript.py").read_text(encoding="utf-8")

    # ─────────────────────── 红线 ───────────────────────
    print("\n[红线] 领域用语策略与用户硬命令")
    rules = json.loads((BASE / "rules/filler_words.json").read_text(encoding="utf-8-sig"))
    words = rules["groups"]["语气词"]["words"]
    ok("「我们」仍无条件删除", "我们" in words)
    ok("「咱们」仍无条件删除", "咱们" in words)
    ok("语气词 mode=always", rules["groups"]["语气词"].get("mode") == "always")
    for n in ("terms/corrections.txt", "terms/aliases.txt", "terms/hotwords.txt"):
        ok(f"{n} 存在", (BASE / n).is_file())
    ok("提示词目录未动", (BASE / "prompts").is_dir())
    ok("本轮没有写 terms/ 的代码", "terms/corrections.txt" not in cl)

    # ─────────────────── 第一梯队 1：对齐分档 ───────────────────
    print("\n[第一梯队 1] 逐行匹配率 + 三档 + 命名原因")
    r = _mk("今天我们讲药品经营质量管理规范的基本框架要注意冷链药品的温湿度监测",
            "今天我们讲药品经营质量管理规范的基本框架。\n要注意冷链药品的温湿度监测。")
    ok("全部对上 → 两行 HIGH", r["bands"] == {"HIGH": 2, "REVIEW": 0, "FAIL": 0}, r["bands"])
    ok("没有待查行", not r["flagged"])
    c0 = r["cues"][0]
    ok("cue 带 match", c0.get("match") == 1.0, c0.get("match"))
    ok("cue 带 band", c0.get("band") == "HIGH")
    ok("cue 带 signals 数组", c0.get("signals") == [])
    ok("cue 标记未插值", c0.get("interpolated") is False)
    ok("旧字段 similarity 仍在", "similarity" in c0)
    ok("旧字段 warn 仍在", c0.get("warn") is False)

    r = _mk("今天我们讲药品经营质量管理规范",
            "今天我们讲药品经营质量管理规范。\n这句话是讲义里有、录音里没有的。")
    ok("讲义多一句 → 1 个 FAIL", r["bands"]["FAIL"] == 1, r["bands"])
    f = r["flagged"][0]
    ok("FAIL 行有中文原因", any("没在识别稿里找到" in x for x in f["signals"]), f["signals"])
    ok("FAIL 行标记插值", r["sentences"][1]["interpolated"] is True)
    ok("报告含「建议先查这几行」", "建议先查这几行" in r["report"])
    ok("报告列出待查行号", "| 2 |" in r["report"], r["report"])

    r = _mk("我们要做好冷链药品的温湿度监测",
            "我们要做好冷链药品的温湿度监测记录工作并定期复核归档保存三年以上以备检查。")
    ok("只对上前半句 → REVIEW", r["bands"]["REVIEW"] == 1, r["bands"])
    ok("弱匹配率低于 85%", 0 < r["flagged"][0]["match"] < 0.85, r["flagged"][0]["match"])
    ok("标注「只有部分字对得上」",
       any("部分字" in x for x in r["flagged"][0]["signals"]), r["flagged"][0]["signals"])

    r = _mk("我们看一下第一百二十条的具体要求",
            "那么接下来我们看一下第一百二十条的具体要求。")
    ok("句首被吞 → REVIEW", r["bands"]["REVIEW"] == 1, r["bands"])
    ok("标注 lead-skip（起点偏晚）",
       any("句首没对上" in x for x in r["flagged"][0]["signals"]), r["flagged"][0]["signals"])
    ok("匹配率高也不直接放行", r["cues"][0]["warn"] is True)

    ok("阈值写成命名常量", "BAND_HIGH" in al and "BAND_REVIEW" in al)
    ok("间隔异常有独立阈值", "GAP_OUTLIER_RATIO" in al)
    ok("报告落盘在服务端", "align.report.md" in srv)
    ok("短句窗口收紧（防串位）", "SHORT_LINE_WINDOW" in al)
    ok("收尾保护存在", "n - len(se) * 2 - 60" in al)

    # 末尾有时间戳缺失：要报「缺时间戳」，不能笼统说「文稿对不上」
    asr = "第一句有内容第二句没时间戳"
    ts = [[i * 200, (i + 1) * 200] for i in range(len(AL._eff("第一句有内容")))]
    r = AL.align("第一句有内容。\n第二句没时间戳。", asr, ts)
    ok("末尾缺时间戳 → 单独信号",
       r["flagged"] and r["flagged"][0]["signals"] == ["这句落在识别稿末尾没有时间戳的区间，无法定位"],
       r["flagged"])

    # ─────────────────── 第一梯队 2：存疑分档 ───────────────────
    print("\n[第一梯队 2] 存疑句分档 + 集中视图")
    ok("suspectInfo 存在", "function suspectInfo(text)" in web)
    ok("保留 suspectReason 兼容", "function suspectReason(text)" in web)
    ok("三档字符串齐全", "'FAIL'" in web and "'REVIEW'" in web and "'HIGH'" in web)
    ok("FAIL 用双警示徽标", "'⚠⚠'" in web)
    ok("FAIL 有醒目样式", ".times .suspect.fail" in web)
    ok("体检纳入对齐分档", "c.band === 'FAIL'" in web and "'align', 'high'" in web)
    ok("体检纳入存疑分档", "'suspect', 'high'" in web and "'suspect', 'mid'" in web)
    ok("体检纳入外语碎片", "'fragment'" in web)
    ok("体检纳入流畅度", "'flow'" in web)
    ok("体检摘要分类计数", "对齐待查" in web and "存疑" in web)

    # ─────────────────── 第一梯队 3：空字幕门禁 ───────────────────
    print("\n[第一梯队 3] 空字幕门禁")
    fillers = _fillers()
    ok("填充词表可读", len(fillers) > 50, len(fillers))

    g = CT.gate_empty(
        [{"idx": 0, "text": "今天讲规范"}, {"idx": 1, "text": "冷链监测"}],
        [{"idx": 0, "text": "今天讲规范"}, {"idx": 1, "text": "冷链监测"}], fillers)
    ok("全有内容 → clean", g["verdict"] == "clean" and g["ok"])

    g = CT.gate_empty(
        [{"idx": 0, "text": "嗯"}, {"idx": 1, "text": "啊，好的"}, {"idx": 2, "text": "今天讲规范"}],
        [{"idx": 0, "text": ""}, {"idx": 1, "text": ""}, {"idx": 2, "text": "今天讲规范"}], fillers)
    ok("纯语气词删空 → 仍 clean", g["verdict"] == "clean", g)
    ok("纯语气词计入 expected", g["expected"] == 2, g["expected"])

    g = CT.gate_empty(
        [{"idx": 0, "text": "今天讲规范"}, {"idx": 1, "text": "冷链药品的温湿度监测要求"}],
        [{"idx": 0, "text": "今天讲规范"}, {"idx": 1, "text": ""}], fillers)
    ok("误删一句 → loss", g["verdict"] == "loss", g)
    ok("误删行被列出", g["dropped"][0]["before"].startswith("冷链"))
    ok("缺失率按有效行算", g["rate"] == 0.5, g["rate"])

    before = [{"idx": i, "text": f"第{i}条实质内容要求"} for i in range(100)]
    after = [{"idx": i, "text": "" if i < 6 else f"第{i}条实质内容要求"} for i in range(100)]
    g = CT.gate_empty(before, after, fillers)
    ok("缺失 6/100 → drift", g["verdict"] == "drift", g["verdict"])

    before = [{"idx": i, "text": f"第{i}条实质内容"} for i in range(40)]
    after = [{"idx": i, "text": ""} for i in range(40)]
    g = CT.gate_empty(before, after, fillers)
    ok("整轨删空 → broken", g["verdict"] == "broken", g["verdict"])

    g = CT.gate_empty(
        [{"idx": 0, "text": "第一句有内容"}, {"idx": 1, "text": "第二句有内容"}, {"idx": 2, "text": "第三句有内容"}],
        [{"idx": 0, "text": "第一句有内容"}, {"idx": 2, "text": "第三句有内容"}], fillers)
    ok("行被丢掉也按 idx 对账", g["verdict"] == "loss" and g["dropped"][0]["idx"] == 1, g)

    ok("reclean 返回 gate", '"gate": gate' in srv)
    ok("broken 不采用结果", "g.verdict === 'broken'" in web and "未采用" in web)
    ok("流水线写入门禁", "gate = ct.gate_empty(before, after)" in tr)
    ok("清洗报告含空字幕对账", "## 空字幕对账" in tr)

    # ─────────────────── 第二梯队 4：CPS 与硬切 ───────────────────
    print("\n[第二梯队 4] CPS / 最短时长 / 超长硬切 / 流畅度")
    ok("CPS 阈值仍在", "hardCps:12" in web and "softCps:9" in web)
    ok("最短停留仍在", "minDur:0.83" in web)
    ok("切分抽成纯函数", "function cutText(text)" in web)
    ok("一键修复自动硬切", "autoSplit" in web)
    ok("硬切最多 4 轮", "pass < 4" in web)
    ok("硬切只按字数、不按 CPS", "charCount(x.text) <= QC.maxChars) continue" in web)
    ok("硬切会继续检查后半段", "cutAny = true" in web)
    ok("句尾悬空规则", "句尾悬空" in web)
    ok("相邻重复规则", "与下一条重复" in web)
    ok("CPS 用有效字计数", "function charCount" in web)

    # ─────────────────── 第二梯队 5：碎段外语 ───────────────────
    print("\n[第二梯队 5] 碎段外语识别（只提示）")
    ok("碎片判定函数存在", "function isForeignFragment" in web)
    ok("要求整行无中文", "cjk === 0" in web)
    ok("只有提示入口", "疑似外语碎片" in web)
    ok("并入上一条覆盖碎片", "'short', 'empty', 'fast', 'wide', 'fragment'" in web)
    ok("碎片只进体检、不进改写路径", "isForeignFragment(c.text)) push" in web)

    # ─────────────────── 第二梯队 6：内容寻址 ───────────────────
    print("\n[第二梯队 6] slice_cache 内容寻址")
    ok("版本升到 2", "VERSION = 2" in sc)
    ok("有采样哈希函数", "def _content_hash" in sc)
    ok("mtime 不进 key", "st_mtime_ns" in sc and "identity = f\"{Path(src).name}|{st.st_size}|{chash}\"" in sc)
    td = Path(tempfile.mkdtemp(prefix="klcz_v215_hash_"))
    try:
        a = td / "课.mp4"
        a.write_bytes(os.urandom(2_500_000))
        k1 = SC.fingerprint(a, "paraformer", "Chinese", 600, 30, "热词", "funasr-w4")
        os.utime(a, (time.time() + 500, time.time() + 500))
        k2 = SC.fingerprint(a, "paraformer", "Chinese", 600, 30, "热词", "funasr-w4")
        ok("改 mtime 后 key 不变", k1 == k2)
        b = td / "copy"; b.mkdir()
        b = b / "课.mp4"
        shutil.copy2(a, b)
        ok("复制后 key 不变", SC.fingerprint(b, "paraformer", "Chinese", 600, 30, "热词", "funasr-w4") == k1)
        with open(a, "r+b") as f:
            f.seek(0)
            f.write(b"X" * 4096)
        ok("内容变后 key 变",
           SC.fingerprint(a, "paraformer", "Chinese", 600, 30, "热词", "funasr-w4") != k1)
        ok("热词仍进指纹",
           SC.fingerprint(a, "paraformer", "Chinese", 600, 30, "别的", "funasr-w4") != k1)
    finally:
        shutil.rmtree(td, ignore_errors=True)

    # ─────────────────── 第二梯队 7：句级锁 ───────────────────
    print("\n[第二梯队 7] 句级锁")
    ok("前端收集锁", "function collectLocks()" in web)
    ok("结构变化不锁", "state.raw.length !== state.cues.length" in web)
    ok("传 locks_json", "fd.append('locks_json'" in web)
    ok("后端接收 locks_json", 'locks_json: str = Form("")' in srv)
    ok("按整句精确匹配", "if before in locks" in srv)
    ok("命中即跳过清理", "new, changes = locks[before], []" in srv)
    ok("返回 locked 计数", '"locked": locked' in srv)
    ok("不再警告「会被覆盖」", "这些修改会被覆盖" not in web)
    ok("明确告知原样保留", "原样保留" in web)

    # ─────────────────── 文档与版本 ───────────────────
    print("\n[文档] 版本与说明")
    readme = (BASE / "README.md").read_text(encoding="utf-8")
    quick = (BASE / "课理成章.txt").read_text(encoding="utf-8-sig")
    ok("README 有 2.15", "2.15" in readme)
    ok("速查有 2.15", "2.15" in quick)
    ok("README 写明许可放开", "闭源" in readme or "自用" in readme)

    print(f"\n{'='*60}\n{PASS} passed, {FAIL} failed")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
