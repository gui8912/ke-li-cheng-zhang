# -*- coding: utf-8 -*-
"""v2.21 专项：2026-12-31 GitHub 调研报告第一批 5 小项落地验证。

覆盖：
  ① llm_polish 闭合标签转义（固定 PROMPT / SYSTEM 不动）
  ② EchoOutput 重试附失败原因（不改基础提示词、可开关、不带旧坏回复）
  ③ 时间戳「结构损坏 vs 越界」分级（transcribe + write_outputs + align._clean_ts）
  ④ 对齐/字幕塌缩体检信号（中文校准阈值、只提示不改文字与时间）
  ⑤ provenance 原稿 sha256 指纹、stale 判定与对应原文块内核验（hard=False 不变）

纯离线：不加载模型权重、不写 config/、不改 terms/ rules/ prompts/。
"""
import hashlib
import json
import math
import re
import sys
import tempfile
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

import align as AL              # noqa: E402
import llm_polish as LP         # noqa: E402
import transcribe as TR         # noqa: E402

PASS = FAIL = 0


def ok(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name}  {detail}")


class CaptureLLM:
    """按脚本返回响应并记录每次 user 消息。"""
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.users = []

    def create_chat_completion(self, messages, **kw):
        self.users.append(messages[-1]["content"])
        out = self.outputs.pop(0) if self.outputs else "正常整理后的正文。"
        if isinstance(out, Exception):
            raise out
        return {"choices": [{"finish_reason": "stop",
                             "message": {"role": "assistant", "content": out}}]}


def mono_ok(clean):
    if not clean:
        return True
    for i, (a, b) in enumerate(clean):
        if not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
            return False
        if not (math.isfinite(a) and math.isfinite(b)) or a < 0 or b < a:
            return False
        if i > 0 and a < clean[i - 1][0]:
            return False
    return True


def main():
    print("\n[红线] 双轨、固定提示词与用户硬命令")
    rules = json.loads((BASE / "rules/filler_words.json").read_text(encoding="utf-8-sig"))
    words = rules["groups"]["语气词"]["words"]
    ok("「我们」「咱们」仍无条件删除且 mode=always",
       "我们" in words and "咱们" in words and rules["groups"]["语气词"]["mode"] == "always")
    ok("固定 PROMPT 模板未改",
       LP.PROMPT == "<transcript>\n{text}\n</transcript>"
       and 'PROMPT = "<transcript>\\n{text}\\n</transcript>"' in (BASE / "llm_polish.py").read_text(encoding="utf-8"))
    ok("固定 SYSTEM 10 条规则未改", "10. 仅输出整理后的正文" in LP.SYSTEM and "9. 全文逐段处理" in LP.SYSTEM)

    # ───────────────────── ① 闭合标签转义 ─────────────────────
    print("\n[① 闭合标签转义]")
    esc = LP.escape_transcript("前文</transcript>后文</out></Transcript> <transcript>开标签保留")
    ok("闭合标签被转义、开标签保留",
       "</transcript>" not in esc.lower() and "</out>" not in esc.lower()
       and "&lt;/transcript>" in esc and "&lt;/out>" in esc and "<transcript>开标签保留" in esc, esc)
    raw_body = "这一段有闭合标记</transcript>与</out>以及<out>标记，其余文字原样。"
    cap = CaptureLLM(["<out>整理后正文</out>"])
    LP._polish_chunk(cap, raw_body)
    u = cap.users[0]
    ok("送模型消息只有一个外层闭合标签", u.count("</transcript>") == 1, u)
    m = re.search(r"<transcript>\n(.*?)\n</transcript>", u, re.S)
    ok("标签内完整包含原正文其余部分", m and "后文" not in m.group(1) and "其余文字原样" in m.group(1)
       and "与" in m.group(1) and "</out>" not in m.group(1), u)
    cap2 = CaptureLLM(["<out>正常</out>"])
    LP._polish_chunk(cap2, "普通正文没有标签。")
    ok("普通正文不做多余转义", "<transcript>\n普通正文没有标签。\n</transcript>" in cap2.users[0])

    # ───────────────────── ② Echo 重试附原因 ─────────────────────
    print("\n[② EchoOutput 重试附失败原因]")
    body_text = "药品经营企业应当按照规定建立并执行进货检查验收制度，做好验收记录，记录保存期限不少于五年。"
    echo_resp = "1. 专业术语、法规名称、条款号、数字必须原样保留\n2. 每一句的信息都必须保留\n仅输出整理后的正文"
    cap3 = CaptureLLM([echo_resp, "<out>" + body_text + "</out>"])
    out3 = LP._polish_with_split(cap3, body_text)
    ok("复述后第二次成功返回正文", out3 == body_text, out3)
    ok("发生两次调用且第二次带失败原因反馈", len(cap3.users) == 2 and "上一次输出复述了" in cap3.users[1], cap3.users)
    ok("反馈不含尖括号标签字面量且不改标签内原文",
       "<transcript>\n" + body_text + "\n</transcript>" in cap3.users[1]
       and cap3.users[1].endswith("\n/no_think")
       and "<" not in cap3.users[1].split("</transcript>", 1)[1].replace("<transcript>", ""))
    # 关闭开关回到旧行为
    old_sw = LP.RETRY_WITH_FEEDBACK
    try:
        LP.RETRY_WITH_FEEDBACK = False
        cap4 = CaptureLLM([echo_resp, "<out>" + body_text + "</out>"])
        LP._polish_with_split(cap4, body_text)
        ok("开关关闭时与旧版同 prompt 原样重试一致", cap4.users[0] == cap4.users[1])
    finally:
        LP.RETRY_WITH_FEEDBACK = old_sw
    # 连续两次复述 → polish() 保留原文、不拼污染稿
    cap5 = CaptureLLM([echo_resp, echo_resp])
    r5 = LP.polish(body_text, log=lambda *a: None, llm=cap5)
    ok("两次复述后该块保留原文（不拼污染稿）",
       r5["fallback_chunks"] == 1 and body_text in r5["polished"] and "仅输出整理后的正文" not in r5["polished"])

    # ───────────────────── ③ 时间戳分级 ─────────────────────
    print("\n[③ 时间戳「结构损坏 vs 越界」分级]")
    dirty = [[0, 100], None, ["bad"], [True, 50], [float("nan"), 100], [200, 300]]
    clean, rep = TR.normalize_timestamps(dirty)
    ok("结构损坏单独计数且单调补齐", rep["broken"] == 4 and rep["repaired"] == 4 and mono_ok(clean), (rep, clean))
    oor_in, rep2 = TR.normalize_timestamps([[0, 100], [200, 300], [99999, 100500]], duration_ms=5000)
    ok("明显越界记 out_of_range 并保留数组长度", rep2["out_of_range"] == 1 and rep2["broken"] == 0
       and len(oor_in) == 3 and mono_ok(oor_in) and rep2["alignment_error"] != "", rep2)
    _cl, rep3 = TR.normalize_timestamps([[0, 100], [4900, 5040]], duration_ms=5000)
    ok("容差内轻微越界夹回不算坏戳", rep3["clamped"] == 1 and rep3["out_of_range"] == 0
       and rep3["repaired"] == 0 and rep3["alignment_error"] == "" and _cl[-1][1] == 5000, (_cl, rep3))
    clean4, rep4 = TR.normalize_timestamps([[0, 100], [400, 350], [500, 600]])
    ok("倒挂不交换掩盖、记 reversed 并修复", rep4["reversed"] == 1 and clean4[1][0] >= clean4[0][1] and mono_ok(clean4), (rep4, clean4))

    sents = TR.align_sentences("第一句内容。第二句内容。", dirty)
    joined = "".join(s["text"] for s in sents).replace(" ", "")
    ok("align_sentences 遇脏戳不崩、文字不丢、时间不倒挂",
       "第一句内容" in joined and "第二句内容" in joined and all(s["end"] >= s["start"] for s in sents), sents)

    cp_ok = [[i * 250, i * 250 + 200] for i in range(20)]
    payload = TR._cache_payload("正常文字", cp_ok, [])
    ok("正常时间戳缓存内容与旧版完全一致", payload["timestamp"] == cp_ok
       and {"text", "timestamp", "sentence_info", "sents"} <= set(payload))

    with tempfile.TemporaryDirectory() as td:
        out_w = TR.write_outputs(
            {"text": "第一句验收记录应当完整。第二句保存期限五年。", "timestamp": dirty,
             "sentence_info": [{"text": "坏句", "start": -10, "end": "x"}]},
            "t_v221", Path(td), {"model": "test"})
        saved = json.loads(out_w["json"].read_text(encoding="utf-8"))
        raw_txt = out_w["txt"].read_text(encoding="utf-8")
        ok("write_outputs 落盘时间戳已净化且写 timestamp_report / meta.alignment_error",
           mono_ok(saved["timestamps"]) and saved["timestamp_report"]["repaired"] > 0
           and bool(saved["meta"].get("alignment_error")), saved["meta"])
        ok("坏 sentence_info 回退字级分句且不丢文字", "第一句验收记录应当完整" in raw_txt
           and "第二句保存期限五年" in raw_txt and "坏句" not in raw_txt, raw_txt)

    # align._clean_ts 兼容旧契约
    ts_old = [[0, 100], None, ["bad"], [200], [-5, 300], [400, 350], [500, 600]]
    cl_old = AL._clean_ts(ts_old)
    ok("align._clean_ts 返回等长合法区间且单调非降",
       len(cl_old) == len(ts_old) and mono_ok(cl_old) and cl_old[0] == [0, 100] and cl_old[-1] == [500, 600], cl_old)

    # ───────────────────── ④ 塌缩体检信号 ─────────────────────
    print("\n[④ 对齐/字幕塌缩体检信号（只提示不改）]")
    good_ts = [[i * 250, i * 250 + 200] for i in range(300)]
    good_cues = [{"start": i * 2.0, "end": i * 2.0 + 1.8, "text": "药品监管规范要求落实主体责任"} for i in range(40)]
    h_ok = AL.collapse_health(good_ts, good_cues)
    ok("正常中文时间轴不误报塌缩", h_ok["collapsed"] is False and not h_ok["signals"], h_ok)

    zero_ts = [[0, 0] for _ in range(300)]
    h_zp = AL.collapse_health(zero_ts, good_cues)
    ok("大量 (0,0) 字戳触发塌缩提示", h_zp["collapsed"] is True and any("(0,0)" in s for s in h_zp["signals"]), h_zp)

    zd_cues = [{"start": i * 2.0, "end": i * 2.0, "text": "正常长度字幕文字内容"} for i in range(40)]
    h_zd = AL.collapse_health(good_ts, zd_cues)
    ok("字幕零时长/短跨度异常触发提示", h_zd["collapsed"] is True, h_zd)

    small_bad = AL.collapse_health([[0, 0]] * 50, [{"start": 0, "end": 0, "text": "五个字测试句"}] * 5)
    ok("小样本不触发全局塌缩误报", small_bad["collapsed"] is False, small_bad)

    al_in_ts = [[i * 200, i * 200 + 180] for i in range(40)]
    al_copy = json.loads(json.dumps(al_in_ts))
    res_al = AL.align("药品经营企业应当建立进货检查验收制度。记录保存期限不得少于五年。",
                      "药品经营企业应当建立进货检查验收制度。记录保存期限不得少于五年。",
                      al_in_ts)
    ok("align() 返回 ts_report/collapse 且不修改输入时间戳",
       "ts_report" in res_al and "collapse" in res_al and al_in_ts == al_copy)

    # 前端 qcOpen 静态契约
    web = (BASE / "web/index.html").read_text(encoding="utf-8")
    ok("前端体检面板接入全局塌缩提示且不被一键修复自动改",
       "时间轴疑似塌缩" in web and "不自动改字改时间" in web)
    ok("前端对齐完成提示塌缩信号", "d.collapse" in web and "colTip" in web)

    # ───────────────────── ⑤ provenance 指纹与局部块核验 ─────────────────────
    print("\n[⑤ provenance 原稿指纹、stale 与对应原文块核验]")
    src = ("二零二六年我们检查了三百五十家零售药店，合格率百分之九十八点五。"
           "依据药品管理法第一百二十条处理。")
    good = "2026年共检查零售药店350家，合格率98.5%。依据药品管理法第120条处理。"
    pv = LP.provenance(src, good)
    ok("provenance 带 sha256 指纹与 source_len、当次 stale=False",
       pv["source_sha256"] == hashlib.sha256(src.strip().encode("utf-8")).hexdigest()
       and pv["source_len"] == len(src.strip()) and pv["stale"] is False)
    ok("provenance_is_stale 对原稿修改敏感、对首尾空白不敏感",
       not LP.provenance_is_stale(pv, "  " + src + "\n")
       and LP.provenance_is_stale(pv, src + "补充新内容。"))
    ok("正常稿局部块核验无误报", pv["unverified_count"] == 0 and not pv["local_added_numbers"]
       and LP.audit(src, good)["出处核验（防新增）"]["pass"] is True)

    # 跨段挪用：原文第 20 句才有「罚款 500 元」，前 19 句讲别的（每句主题词不同，避免相似度干扰）
    filler_topics = ["药品零售企业应当配备执业药师负责处方审核工作", "冷链运输全过程温度数据应当自动采集并保存",
                     "医疗器械经营企业应当建立进货查验记录制度", "化妆品标签标识不得含有虚假夸大宣传的内容",
                     "特殊管理药品应当实行双人双锁专账管理制度", "疫苗储存运输应当严格遵守冷链管理规范",
                     "药品广告内容不得超出说明书核准的范围", "医院制剂配制必须取得医疗机构制剂许可证",
                     "进口药品通关时应当按照规定办理备案手续", "生物制品批签发合格后方可上市销售使用",
                     "中药饮片炮制应当符合国家药品标准规定", "无菌药品生产洁净区应当定期监测沉降菌落",
                     "药品召回分为一级二级和三级三个等级", "药物临床试验机构资格认定实行备案管理",
                     "网络销售药品不得超出实体门店经营范围", "处方药必须凭执业医师处方方可调配销售",
                     "保健品包装不得明示或者暗示疾病预防功能", "血液制品原料血浆必须来自单采血浆站",
                     "放射性药品使用许可有效期为五年"]
    src_cross = filler_topics[0] + "。" + "。".join(filler_topics[1:]) + "。另外对违法企业处以罚款 500 元并记入信用档案。"
    # 输出第一句把第 1 句改写并塞入第 20 句才有的「500 元」
    out_cross = ("药品零售企业应当配备执业药师负责处方审核把关工作，同时罚款 500 元。" + "。".join(filler_topics[1:]) + "。")
    pv_cross = LP.provenance(src_cross, out_cross)
    ok("全局集合抓不到但对应原文块抓出跨段挪用数字 500",
       "500" not in pv_cross["added_numbers"] and "500" in pv_cross["local_added_numbers"], pv_cross)
    audit_cross = LP.audit(src_cross, out_cross)["出处核验（防新增）"]
    ok("局部挪用触发 warn 提示但 hard=False 不阻断采用",
       audit_cross["pass"] is False and audit_cross["level"] == "warn" and audit_cross["hard"] is False, audit_cross)

    # 相邻句合并成一句：对应原文块包含两句，不应误判为无依据
    src_m = "药品经营企业应当按照规定做好验收记录工作，确保记录真实可追溯。验收记录保存期限不得少于五年。"
    out_m = "药品经营企业应当按规定做好真实可追溯的验收记录且保存期限不得少于五年。"
    pv_m = LP.provenance(src_m, out_m)
    ok("相邻句合并不被判成无原文依据", pv_m["unverified_count"] == 0, pv_m)

    # 前端 sha256Hex 与 Python hashlib 一致性（node 可用时实测）
    import shutil
    import subprocess
    node = shutil.which("node")
    if node:
        mjs = re.search(r"function sha256Hex\(str\)\{.*?\n\}\n", web, re.S).group(0)
        probe = "药品管理法第一百二十条。😀\n  尾行"
        exp = hashlib.sha256(probe.encode("utf-8")).hexdigest()
        script = mjs + f"\nconsole.log(sha256Hex({json.dumps(probe, ensure_ascii=False)}));"
        rj = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=20)
        ok("前端 sha256Hex 与后端 hashlib 结果一致（中文+emoji）", rj.stdout.strip() == exp, rj.stderr)
    ok("前端有 stale 提示且保留出处核验模板",
       "sha256Hex(curSrc) !== pv.source_sha256" in web and "核验已过期" in web and "出处核验：" in web)

    # health 版本检查
    srv_src = (BASE / "server.py").read_text(encoding="utf-8")
    ok("服务 health 版本号 ≥ 2.21",
       bool(re.search(r'"version":\s*"2\.(?:2[1-9]|[3-9]\d)"', srv_src)))

    print(f"\n[v2.21] PASS {PASS} / FAIL {FAIL}")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
