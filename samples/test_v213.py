# -*- coding: utf-8 -*-
"""v2.13 专项：GitHub 同类项目调研后的第一批落地回归。

本轮落地（按 2026-11-29 调研报告的第一 / 第二梯队）：
  1. 出处核验门        —— vsum「摘要每条都要能回查原文」按顺滑改写场景适配，
                            只标记不删改，防「凭空新增数字 / 条款号 / 整句」。
  2. 按新词表重跑当前稿 —— sublocal「词表改动后重应用已有稿」，从 state.cues
                            出发而非 state.raw，手工校对不丢。
  3. 存疑句标记        —— vsum 低置信 ⚠ + video-digest 幻觉短语；本项目 ASR
                            不返回概率，改用确定性规则，只提示不改字。
  4. 编辑态不抢占 / 冲突保留 —— video-parser「完成任务不抢占正在阅读的内容」
                            + fedeblock「拒绝合并但保留文本供复制」（Alt+Z 取回）。
  5. 累计用量看板      —— video-parser 用量看板；新增 usage_ledger 模块。

红线：rules/filler_words.json 里「我们 / 咱们」无条件删除、用户固定提示词、
terms/ 词表，本轮一个字符都没动，下面逐项钉死。

纯离线：不连服务、不跑模型、不建任务，可在转写运行中安全执行。
"""
import json
import py_compile
import sys
import tempfile
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

import llm_polish as LP       # noqa: E402
import usage_ledger as UL     # noqa: E402

PASS = FAIL = 0


def ok(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name}  {detail}")


def main():
    web = (BASE / "web/index.html").read_text(encoding="utf-8")
    srv = (BASE / "server.py").read_text(encoding="utf-8")
    lp = (BASE / "llm_polish.py").read_text(encoding="utf-8")
    rules = json.loads((BASE / "rules/filler_words.json").read_text(encoding="utf-8-sig"))

    print("[出处核验门 · vsum 思路按改写场景适配]")
    src = ("二零二六年我们检查了三百五十家零售药店，合格率百分之九十八点五。"
           "依据药品管理法第一百二十条处理。")
    good = "2026年共检查零售药店350家，合格率98.5%。依据药品管理法第120条处理。"
    bad = ("2026年共检查零售药店500家，合格率98.5%。依据药品管理法第999条处理。"
           "另外补充一项未提及的新规定。")
    pg, pb = LP.provenance(src, good), LP.provenance(src, bad)
    ok("中文数字→阿拉伯不算新增", not pg["added_numbers"], pg["added_numbers"])
    ok("正常改写无未核验句", pg["unverified_count"] == 0, pg)
    ok("凭空新增的数字被抓", "500" in pb["added_numbers"], pb["added_numbers"])
    ok("凭空新增的条款号被抓", "第999条" in pb["added_clauses"], pb["added_clauses"])
    ok("整句编造被抓", any("补充" in s for s in pb["unverified"]), pb["unverified"])
    ag = LP.audit(src, good)["出处核验（防新增）"]
    ab = LP.audit(src, bad)["出处核验（防新增）"]
    ok("正常稿该项通过且为参考级", ag["pass"] and ag["level"] == "info", ag)
    ok("编造稿待复核但不阻断采用",
       (not ab["pass"]) and ab["level"] == "warn" and ab["hard"] is False, ab)
    ok("audit 新增项存在", "出处核验（防新增）" in lp)
    ok("polish 结果带 provenance 明细", '"provenance": provenance(text, out)' in lp)
    ok("前端 diff 区标出无依据句", "suspicious" in web and "出处核验：" in web)

    print("[按新词表重跑当前稿 · sublocal 思路]")
    ok("新增按钮存在", 'id="btnReapplyTerms"' in web)
    ok("两个入口共用 runReclean", "async function runReclean(fromCurrent)" in web)
    ok("当前稿模式从 state.cues 出发",
       "const source = fromCurrent ? state.cues : state.raw;" in web)
    ok("重新清理仍绑旧行为", "$('#btnReclean').onclick = ()=>runReclean(false);" in web)
    ok("新按钮绑当前稿", "$('#btnReapplyTerms').onclick = ()=>runReclean(true);" in web)
    ok("结果载入时启用新按钮", "$('#btnReapplyTerms').disabled = false;" in web)
    ok("实时预览时禁用新按钮", "'btnReapplyTerms'" in web)
    ok("后端 /api/reclean 未改动（仍只处理传入 cues）",
       "cues = json.loads(cues_json)" in srv)

    print("[存疑句 · 无模型概率时的确定性替代]")
    ok("suspectReason 存在", "function suspectReason(text)" in web)
    ok("幻觉短语规则", "谢谢观看" in web and "字幕由" in web)
    ok("繁体字表避开简繁同形字", "可量系" not in web)
    ok("drawCues 挂提示徽标", "s.className = 'suspect'" in web)
    ok("明确声明不改文字", "（仅提示，未改动文字）" in web)
    ok("CSS 复用差异徽标样式", ".times .diff,.times .suspect" in web)

    print("[编辑态不抢占 / 冲突不丢稿]")
    ok("恢复时有 dirty 保护",
       "if(state.dirty && !cuesSame(src.cues, state.cues))" in web)
    ok("保护分支不覆盖当前稿", "已保留你正在编辑的内容" in web)
    ok("conflict 取消分支先备份", "asrEditDiscarded:" in web)
    ok("备份同时复制纯文本", "navigator.clipboard.writeText" in web)
    ok("Alt+Z 取回", "recoverDiscardedEdit" in web and "e.altKey" in web)
    ok("确认框写明可备份", "按 Alt+Z 可取回" in web)

    print("[累计用量看板]")
    ok("usage_ledger 模块存在", (BASE / "usage_ledger.py").exists())
    ok("polish 记账并返回累计", "UL.record(" in lp and '"usage_total": usage_total' in lp)
    ok("只给云端记账", "backend=\"cloud\"" in lp)
    ok("记账失败不影响润色", "usage_total = None" in lp)
    ok("/api/usage 端点", '@app.get("/api/usage")' in srv)
    ok("前端显示累计与本月", "llmState.usageTotal" in web and "本月 ¥" in web)
    with tempfile.TemporaryDirectory() as td:
        old = UL.FILE
        UL.FILE = Path(td) / "usage.json"
        try:
            UL.record({"prompt_tokens": 100, "completion_tokens": 50,
                       "total_tokens": 150}, cost_cny=0.012,
                      model="glm-4-flash", preset="glm-4-flash", calls=3)
            UL.record({"prompt_tokens": 80, "completion_tokens": 20,
                       "total_tokens": 100}, cost_cny=0.008,
                      model="glm-4-flash", preset="glm-4-flash", calls=2)
            s = UL.summary()
            ok("累计记录数", s["records"] == 2, s)
            ok("累计 token", s["total_tokens"] == 250, s)
            ok("累计费用", abs(s["cost_cny"] - 0.02) < 1e-6, s)
            ok("按模型汇总", "glm-4-flash" in s["by_model"], s["by_model"])
            raw = UL.FILE.read_text(encoding="utf-8")
            ok("账本不含正文 / 密钥字段",
               "transcript" not in raw and "api_key" not in raw)
        finally:
            UL.FILE = old
    ok("真实账本未被测试污染", UL.FILE == BASE / "config" / "usage.json")

    print("[红线：领域用语策略一个字都没动]")
    words = rules["groups"]["语气词"]["words"]
    ok("「我们 / 咱们」仍在语气词组", "我们" in words and "咱们" in words, words)
    ok("语气词组仍是 mode=always",
       rules["groups"]["语气词"]["mode"] == "always",
       rules["groups"]["语气词"].get("mode"))
    ok("用户固定提示词未被改",
       "专业术语、法规名称、文件名称及文号、条款号、数字、人名、机构名必须原样保留"
       in lp)
    ok("提示词第 3 条仍在", "原文每一句的信息都必须保留" in lp)
    ok("队列重启自愈仍在（本轮未改）",
       "重启后 queued 任务自动续跑" in srv)

    print("[语法]")
    for name in ("llm_polish.py", "usage_ledger.py", "server.py",
                 "clean_transcript.py"):
        try:
            py_compile.compile(str(BASE / name), doraise=True)
            ok(f"{name} 可编译", True)
        except Exception as exc:
            ok(f"{name} 可编译", False, str(exc))

    print(f"\n{PASS} passed, {FAIL} failed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
