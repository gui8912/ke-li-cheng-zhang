# -*- coding: utf-8 -*-
"""清理质量评测：改规则前后跑同一套用例，用数据判断有没有变好。

借鉴 Voxt 的 `internal/eval`（917 条基准 + 150 条抽样、分项打分）：
他们的结论是「语气词 54%、自我更正 64% 是主要丢分点」，据此加规则后
总分 74.7 → 80.6。这里做一个精简版，样本少但覆盖同一批缺陷类型。

用法
----
    python samples/eval_clean.py            # 跑全部用例，打印表格
    python samples/eval_clean.py --json     # 只输出 JSON，便于前后对比

判定口径（机械可判，不靠人工写标准答案）
--------------------------------------
- 必须包含（expect）：改口后保留的那一半、不能丢的术语/数字
- 禁止包含（forbid）：被取消的旧值、应当删掉的填充词
- 数字保留：原文里的数字集合必须都在输出里（改口场景除外，单独标注）
- 长度比：输出/输入，落在 0.3~1.05 之外记一条提示
"""
import json
import re
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

import clean_transcript as CT   # noqa: E402

# 只认阿拉伯数字与「第X条/款」结构：中文数字会被 ITN 转成阿拉伯数字，
# 拿中文串去比会误判「丢数字」（2023年 vs 二零二三）。
NUM_RE = re.compile(r"\d+(?:\.\d+)?%?|第[一二三四五六七八九十百千零两\d]+[条款项章节]")
FILLERS = ("呃", "嗯", "啊", "哦", "喔", "唉", "呀", "诶", "哎")


def _cleaner():
    return CT.Cleaner(CT.load_rules(BASE / "rules" / "filler_words.json"),
                      CT.load_corrections(BASE / "terms" / "corrections.txt"),
                      itn=True, termfix=True, termfix_auto=True)


# 用例：src 是输入；expect/forbid 是必须出现/不得出现的子串；
# keep_numbers=False 表示这是改口场景（旧数字本来就该消失）。
CASES = [
    # ── 自我更正 ────────────────────────────────────────────
    {"id": "改口·条款号", "src": "我们看一下第一百二十条，不对，是一百二十一条的规定。",
     "expect": ["121条"], "forbid": ["一百二十条", "不对"], "keep_numbers": False},
    {"id": "改口·数字", "src": "这个罚款是三百五十万，哦不是，是三百五十块。",
     "expect": ["三百五十块"], "forbid": ["三百五十万", "哦不是"], "keep_numbers": False},
    {"id": "改口·名称", "src": "这个文件是医疗器械注册管理办法，不对，是医疗器械生产监督管理办法。",
     "expect": ["生产监督管理办法"], "forbid": ["注册管理办法"], "keep_numbers": False},
    {"id": "改口·混合语气词", "src": "呃，我们看一下第五款，嗯，不对，是第六款的内容。",
     "expect": ["第六款"], "forbid": ["第五款", "不对"], "keep_numbers": False},
    # ── 反例：「不是」作否定，不得误删 ───────────────────────
    {"id": "反例·不是作否定", "src": "这个问题不是我们造成的，是我们监管不到位。",
     # 「我们」是用户固定命令，无条件删；这里只验证否定句不被改口规则误伤
     "expect": ["这个问题", "不是造成的", "监管不到位"], "forbid": [], "keep_numbers": True},
    {"id": "反例·长句不触发", "src": "刚才讲到的那一整套质量管理体系核查的流程和具体要求，"
                            "不对，是我们下一节课要讲的内容。",
     "expect": ["质量管理体系核查的流程"], "forbid": [], "keep_numbers": True},
    # ── 思考过程 ────────────────────────────────────────────
    {"id": "思考·我想想", "src": "我想想，这个应该是二零二三年发布的。",
     "expect": ["2023年"], "forbid": ["我想想"], "keep_numbers": True},
    {"id": "思考·让我想想", "src": "让我想想，第一百二十七条是怎么规定的。",
     "expect": ["第一百二十七条"], "forbid": ["让我想想"], "keep_numbers": True},
    {"id": "反例·我看看带动作", "src": "我看看这个问题，医疗器械相关专业怎么理解。",
     "expect": ["我看看这个问题"], "forbid": [], "keep_numbers": True},
    # ── 硬命令与常规 ────────────────────────────────────────
    {"id": "硬命令·我们", "src": "我们今天的课程主要讲三个部分。",
     "expect": ["今天的课程主要讲三个部分"], "forbid": ["我们"], "keep_numbers": True},
    {"id": "硬命令·咱们", "src": "咱们看一下这个条款。",
     "expect": ["看一下"], "forbid": ["咱们"], "keep_numbers": True},
    {"id": "术语保留", "src": "这个指南是医疗器械注册质量管理体系核查指南。",
     "expect": ["医疗器械注册质量管理体系核查指南"], "forbid": [], "keep_numbers": True},
    {"id": "数字规整", "src": "合格率要达到百分之九十八点五以上。",
     "expect": ["98.5%"], "forbid": [], "keep_numbers": True},
    {"id": "指代·这个要保留", "src": "这个条款规定得很明确。",
     "expect": ["这个条款"], "forbid": [], "keep_numbers": True},
    {"id": "填充·这个要删", "src": "这个，我们看一下冷链药品的温湿度监测。",
     "expect": ["冷链药品的温湿度监测"], "forbid": ["这个"], "keep_numbers": True},
    {"id": "纯语气词删空", "src": "嗯，啊，哦。",
     "expect": [], "forbid": ["嗯", "啊", "哦"], "keep_numbers": True},
    {"id": "重复合并", "src": "冷链冷链药品的温湿度监测很重要。",
     "expect": ["冷链药品"], "forbid": ["冷链冷链"], "keep_numbers": True},
]


def numbers_of(t: str) -> set:
    return set(NUM_RE.findall(t or ""))


def run(cases=None, verbose=True):
    c = _cleaner()
    rows = []
    for case in (cases or CASES):
        src = case["src"]
        out, changes, warns = c.clean(src)
        miss = [w for w in case["expect"] if w not in out]
        bad = [w for w in case["forbid"] if w in out]
        lost_nums = []
        if case.get("keep_numbers", True):
            lost_nums = sorted(numbers_of(src) - numbers_of(out))
        ratio = len(out) / max(1, len(src))
        ok = not miss and not bad and not lost_nums
        rows.append({"id": case["id"], "src": src, "out": out, "ok": ok,
                     "miss": miss, "bad": bad, "lost_numbers": lost_nums,
                     "ratio": round(ratio, 2),
                     "changes": [f"{a}·{b}" for a, b, _ in changes]})
        if verbose:
            mark = "PASS" if ok else "FAIL"
            print(f"  {mark} {case['id']:<18} {src[:34]:<34} -> {out[:40]}")
            if not ok:
                if miss:
                    print(f"       缺少：{miss}")
                if bad:
                    print(f"       残留：{bad}")
                if lost_nums:
                    print(f"       丢数字：{lost_nums}")
    passed = sum(1 for r in rows if r["ok"])
    fill_left = sum(sum(r["out"].count(w) for w in FILLERS) for r in rows)
    return {"rows": rows, "passed": passed, "total": len(rows),
            "filler_left": fill_left,
            "filler_src": sum(sum(r["src"].count(w) for w in FILLERS) for r in rows)}


def main():
    as_json = "--json" in sys.argv
    if as_json:
        print(json.dumps(run(verbose=False), ensure_ascii=False, indent=1))
        return 0
    print("清理质量评测 · 规则改动前后跑同一套用例\n")
    r = run()
    print(f"\n{'='*64}")
    print(f"用例 {r['passed']}/{r['total']} 通过 | "
          f"语气词残留 {r['filler_left']}（原文 {r['filler_src']}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
