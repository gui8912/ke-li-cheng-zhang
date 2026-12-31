# -*- coding: utf-8 -*-
"""v2.22 专项：GitHub 调研剩余待落地项的自主筛选落地验证。

落地（本文件覆盖）：
  ⑥ 片末假句号软切分抑制（不动文字、不动缓存键、可开关）——放弃删字式边界去重
  ⑦ 数字 / 百分比读法等价参与 align.py 匹配（token 映射回原字下标，不改时间戳）
  ⑧ 导出层字幕显示余量（只限 /api/export SRT/VTT 显式开启，绝不回写校对底稿）
  ⑨ 切行避开「的/了/着/但」弱收尾（split_cue 严格文字守恒 + 前端 cutText 同源）
  附：polish 与模型对比增加回退原文块「字数占比」口径

明确不落地（本测试以红线形式守护相关前提）：
  ⑩ LLM 局部 patch 修补轮（provenance 是 hard=False 建议项，不值得为它多跑 30s 级
     且格式脆弱的模型调用）

纯离线：不加载模型权重、不写 config/、不改 terms/ rules/ prompts/。
"""
import json
import os
import sys
from pathlib import Path
from unittest import mock

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

import align as AL              # noqa: E402
import llm_polish as LP         # noqa: E402
import model_compare as MC      # noqa: E402
import server as S              # noqa: E402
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


def make_ts(eff_chars, dur_ms=200):
    """给每个有效字造等长连续时间戳（返回有效字列表与 ts）。"""
    ts, idx = [], 0
    out = []
    for ch in eff_chars:
        a = idx * dur_ms
        out.append(ch)
        ts.append([a, a + dur_ms - 20])
        idx += 1
    return "".join(out), ts


def main():
    print("== 1. 片末假句号软切分抑制 ==")
    # 片 1 尾「…管理方法。」（模型补的句号），片 2 紧接「与实施条例」且实际停顿仅 200ms
    p1 = "这部分先讲药品管理法。"
    p2 = "与实施条例的关系。"
    p3 = "下面大家休息十分钟。"
    text = p1 + p2 + p3
    # 构造字级时间戳（p1 末字与 p2 首字间隙 200ms；p2 末字与 p3 首字间隙 1500ms）
    eff = [c for c in text if c not in TR.PUNCT]
    ts = []
    cur = 0
    for k, ch in enumerate(eff):
        ts.append([cur, cur + 180])
        cur += 200
        if ch == "。" and cur == (sum(1 for c in p1 if c not in TR.PUNCT)) * 200:
            cur += 0          # p1 后故意不留长停顿（只有 20ms 自然间距 → 200ms 步进）
        if k + 1 == sum(1 for c in (p1 + p2) if c not in TR.PUNCT):
            cur += 1300       # p2 与 p3 之间插 1.3s 停顿
    offsets = [len(p1), len(p1) + len(p2)]
    # 算出片 1 最后一个有效字与片 2 第一个有效字的真实间隙
    n1_eff = sum(1 for c in p1 if c not in TR.PUNCT)
    real_gap1 = ts[n1_eff][0] - ts[n1_eff - 1][1]
    soft = TR._soft_piece_cut_indices(text, offsets, ts)
    ok("片 1 末字与片 2 首字间隙确实 <600ms", real_gap1 < 600, f"gap={real_gap1}")
    ok("间隙小的片末假句号被标为软切点", len(soft) == 1, f"soft={soft}")

    s_default = TR.align_sentences(text, ts)
    s_soft = TR.align_sentences(text, ts, piece_end_offsets=offsets)
    ok("不传 piece_end_offsets 保持旧切句行为", len(s_default) == 3, str(len(s_default)))
    ok("软切分后片 1/片 2 合成一句、片 3 仍独立成句",
       len(s_soft) == 2 and s_soft[0]["text"] == p1 + p2, str([x["text"] for x in s_soft]))
    joined = "".join(x["text"] for x in s_soft)
    ok("字幕文字一个不改（含原标点全保留）", joined == text, joined)
    ok("合并句时间取首字 start 与片 2 末字 end",
       s_soft[0]["start"] == ts[0][0] and s_soft[0]["end"] == ts[n1_eff + sum(1 for c in p2 if c not in TR.PUNCT) - 1][1])

    os.environ["ASR_SOFT_PIECE_BOUNDARY"] = "0"
    try:
        s_off = TR.align_sentences(text, ts, piece_end_offsets=offsets)
        ok("ASR_SOFT_PIECE_BOUNDARY=0 可关闭回旧行为", len(s_off) == 3)
    finally:
        os.environ.pop("ASR_SOFT_PIECE_BOUNDARY", None)

    # write_outputs 集成（临时目录，不碰 out/）
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        res = TR.write_outputs({"text": text, "timestamp": ts,
                                "piece_end_offsets": offsets}, "probe_soft", Path(td), {})
        payload = json.loads(Path(res["json"]).read_text(encoding="utf-8"))
        srt_txt = Path(res["srt"]).read_text(encoding="utf-8")
        ok("write_outputs 落盘保留 piece_end_offsets 且合并句生效",
           payload.get("piece_end_offsets") == offsets and len(payload["sentences"]) == 2)
        # 严格校验：去掉 SRT 序号与时间行后拼接 == text
        body_lines = [ln for ln in srt_txt.splitlines()
                      if ln and not ln.isdigit() and "-->" not in ln]
        ok("SRT 字幕正文逐字拼接 == 原文 text", "".join(body_lines) == text)

    src_tr = (BASE / "transcribe.py").read_text(encoding="utf-8")
    ok("Qwen3 片内预览分句原调用字面未动（兼容 test_v212_p10）", "align_sentences(text, ts_ms)" in src_tr)
    ok("实时预览 cues_with_time 原调用字面未动", "for st, et, body in cues_with_time(sentences):" in src_tr)

    print("\n== 2. 数字 / 百分比读法等价匹配 ==")
    t_a, sp_a = AL._match_tokens("200家")
    t_b, _ = AL._match_tokens("两百")
    t_c, _ = AL._match_tokens("二百")
    ok("200 / 两百 / 二百 首 token 等价", t_a[0] == t_b[0] == t_c[0] == "N:200", f"{t_a} {t_b} {t_c}")
    ok("span 映射长度正确（N:200 在原串占 3 字）", sp_a[0] == (0, 3))
    p1t, _ = AL._match_tokens("15%")
    p2t, _ = AL._match_tokens("百分之十五")
    ok("15% 与 百分之十五 等价", p1t[0] == p2t[0] == "P:15", f"{p1t} {p2t}")
    y1, _ = AL._match_tokens("2026年")
    y2, _ = AL._match_tokens("二零二六年")
    ok("2026年 与 二零二六年 等价", y1[0] == y2[0] == "N:2026", f"{y1} {y2}")
    g1, _ = AL._match_tokens("2个")
    g2, _ = AL._match_tokens("两个")
    ok("2个 与 两个 首 token 等价", g1[0] == g2[0] == "N:2", f"{g1} {g2}")
    bad_seq, _ = AL._match_tokens("统一二三")
    ok("并列字串「二三」不误折算成数值 token", all(not t.startswith("N:") for t in bad_seq), str(bad_seq))

    asr_s, ts_n = make_ts(
        "今天接着讲上次的检查情况，大家注意听重点内容。"
        "今年全市一共检查了二百五十家药店，整体情况良好。"
        "抽检的样品合格率是百分之九十五点五，比去年有所提高。"
        "另外对于冷藏药品的储存温度，要求控制在二到八度之间。")
    script_n = ("今天接着讲上次的检查情况，大家注意听重点内容。\n"
                "今年全市一共检查了 250 家药店，整体情况良好。\n"
                "抽检的样品合格率是 95.5%，比去年有所提高。\n"
                "另外对于冷藏药品的储存温度，要求控制在 2 到 8 度之间。")
    r_num = AL.align(script_n, asr_s, ts_n)
    bands_n = r_num["bands"]
    # 找到 250 那一句（sentences[1]）
    sent_250 = [x for x in r_num["sentences"] if "250" in x["text"]][0]
    ok("文稿 250 对识别稿「二百五十」成功对齐且非 FAIL", sent_250["band"] != "FAIL", str(sent_250))
    ok("250 行命中数字等价标记 num_equiv", sent_250.get("num_equiv") is True, str(sent_250))
    # 核对整句起点落在句首「今」字位置，且 asr_text 覆盖「二百五十」
    pos_jin = len(AL._eff(asr_s[:asr_s.index("今年全市一共检查了")]))
    exp_start = ts_n[pos_jin][0] / 1000.0
    ok("等价对齐整句起点精确落在句首「今」字位置（不再漏句首字）",
       abs(sent_250["start"] - exp_start) < 1e-6 and "二百五十" in (sent_250.get("asr_text") or ""), f"{sent_250} vs {exp_start}")
    sent_pct = [x for x in r_num["sentences"] if "95.5%" in x["text"]][0]
    ok("文稿 95.5% 对识别稿「百分之九十五点五」也正确对齐", sent_pct["match"] >= 0.8, str(sent_pct))

    # 防误配：完全没念的 8888 家不得被数字等价强行救到别处
    script_miss = "今天接着讲上次的检查情况。\n本次专项抽查了 8888 家药店。" * 1
    r_miss = AL.align(script_miss, asr_s, ts_n)
    m_sent = r_miss["sentences"][1]
    ok("未念的虚构大数字句不被数字等价误配到真数字上",
       not m_sent.get("num_equiv"), str(m_sent))

    os.environ["ASR_ALIGN_NUM_EQUIV"] = "0"
    try:
        r_no_eq = AL.align(script_n, asr_s, ts_n)
        ok("ASR_ALIGN_NUM_EQUIV=0 可完全关闭等价补充",
           r_no_eq.get("num_equiv_count") == 0)
    finally:
        os.environ.pop("ASR_ALIGN_NUM_EQUIV", None)

    print("\n== 3. 导出层字幕显示余量 ==")
    cues_in = [{"start": 10.0, "end": 11.0, "text": "第一句"},
               {"start": 11.4, "end": 12.0, "text": "第二句"},
               {"start": 12.05, "end": 13.0, "text": "第三句"}]
    import copy
    snap = copy.deepcopy(cues_in)
    m_out = S.apply_display_margin(cues_in)
    ok("apply_display_margin 不修改传入对象", cues_in == snap)
    # gap=0.4：trail = min(0.3, 0.4*0.45=0.18)=0.18，lead = min(0.2, 0.4*0.3=0.12)=0.12
    ok("首条后延 0.18s、次条前扩 0.12s",
       abs(m_out[0]["end"] - 11.18) < 1e-6 and abs(m_out[1]["start"] - 11.28) < 1e-6, str(m_out))
    ok("调整后两条仍保留间隙不重叠", m_out[1]["start"] > m_out[0]["end"])
    ok("间隙 <0.16s 的相邻条不扩张", m_out[1]["end"] == 12.0 and m_out[2]["start"] == 12.05)

    r_exp_old = S.export_file({"stem": "t", "kind": "srt", "cues": cues_in})
    r_exp_new = S.export_file({"stem": "t", "kind": "srt", "cues": cues_in, "display_margin": True})
    body_old = r_exp_old.body.decode("utf-8")
    body_new = r_exp_new.body.decode("utf-8")
    ok("/api/export 不传 display_margin 时输出与旧版逐字节一致",
       body_old == S.cues_to_srt(cues_in))
    ok("/api/export display_margin=True 时应用余量",
       "00:00:10,000 --> 00:00:11,180" in body_new
       and "00:00:11,280 --> 00:00:12,000" in body_new, body_new)
    r_exp_alias = S.export_file({"stem": "t", "kind": "vtt", "cues": cues_in, "margin": True})
    ok("WebVTT 导出与 margin 参数别名同样生效",
       "00:00:11.180" in r_exp_alias.body.decode("utf-8")
       and "00:00:11.280" in r_exp_alias.body.decode("utf-8"))
    src_srv = (BASE / "server.py").read_text(encoding="utf-8")
    # 确认 /api/save 与 /api/align 落盘处未接入余量
    save_seg = src_srv[src_srv.index("srt_path = OUT / f\"{stem}.edited.srt\""):][:600]
    align_seg = src_srv[src_srv.index("out_srt = OUT / f\"{stem}.aligned.srt\"") - 300:][:400]
    ok("校对底稿 .edited.srt 落盘不接显示余量", "apply_display_margin" not in save_seg)
    ok("对齐底稿 .aligned.srt 落盘不接显示余量", "apply_display_margin" not in align_seg)

    print("\n== 4. 切行弱收尾避开与文字守恒 ==")
    cases = [
        "这次我们重点讲解了药品经营企业日常监督检查的具体实施要求与注意事项。",
        "企业在进行冷链药品储存管理的时候应当做好温度记录并且定期检查设备运行情况。",
        "这是第一部分的内容但是为了讲清楚后面的规定我们需要先把这个背景知识复习一遍。",
    ]
    for c in cases:
        pcs = TR.split_cue(c)
        ok("split_cue 拼接严格等于原句（文字守恒）", "".join(pcs) == c, str(pcs))
        ok("split_cue 各行不超 MAX_CUE_CHARS 硬上限", all(len(p) <= TR.MAX_CUE_CHARS for p in pcs), str(pcs))

    # 构造一句切完刚好以「的」结尾的场景验证微调生效
    weak_before, weak_after, total_lines = 0, 0, 0
    big_files = sorted([p for p in (BASE / "out").glob("*.json")
                        if p.stat().st_size > 500_000 and not p.name.endswith(".tracks.json")],
                       key=lambda p: p.stat().st_size, reverse=True)[:5]
    checked_sents = 0
    os.environ["ASR_CUT_AVOID_WEAK_END"] = "0"
    try:
        for p in big_files:
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            sents = [s for s in (d.get("sentences") or []) if isinstance(s, dict) and s.get("text")]
            for s in sents:
                body = s["text"]
                if len(body) <= TR.MAX_CUE_CHARS:
                    continue
                old_pcs = TR.split_cue(body)
                assert "".join(old_pcs) == body.strip()
                weak_before += sum(1 for x in old_pcs[:-1] if x.rstrip()[-1:] in _WEAK_SET)
                total_lines += len(old_pcs)
                checked_sents += 1
    finally:
        os.environ.pop("ASR_CUT_AVOID_WEAK_END", None)
    weak_after_cnt = 0
    for p in big_files:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        for s in (d.get("sentences") or []):
            if not isinstance(s, dict) or not s.get("text"):
                continue
            body = s["text"]
            if len(body) <= TR.MAX_CUE_CHARS:
                continue
            new_pcs = TR.split_cue(body)
            if "".join(new_pcs) != body.strip():
                weak_after_cnt = -999999
                break
            weak_after += sum(1 for x in new_pcs[:-1] if x.rstrip()[-1:] in _WEAK_SET)
    ok("真实大课长句切行拼接 100% 文字守恒", weak_after_cnt != -999999)
    ok("真实大课弱收尾行数不增加（且应下降）", weak_after <= weak_before,
       f"before={weak_before} after={weak_after} lines={total_lines} sents={checked_sents}")
    print(f"  INFO 真实长句样本 {checked_sents} 句：弱收尾非末行 before={weak_before} → after={weak_after}")

    print("\n== 5. 回退原文块字数占比 ==")
    long_src = ("第一段药品管理要求十分严格。" * 40) + "\n" + ("第二块特殊标记内容需要润色。" * 30)
    with mock.patch.object(LP, "_polish_with_split", side_effect=lambda llm, ck: ck), \
         mock.patch.object(LP, "_sanity", side_effect=lambda ck, part: (False, "mock_fail")), \
         mock.patch.object(LP, "audit", return_value={}), \
         mock.patch.object(LP, "provenance", return_value={"total": 0}), \
         mock.patch.object(LP, "diff_ops", return_value=[]):
        r_fb = LP.polish(long_src, log=lambda *_: None, llm=object(), model_label="mock")
    ok("polish 统计 fallback_chars 与 fallback_char_ratio",
       r_fb["fallback_chunks"] == r_fb["chunks"]
       and abs(r_fb["fallback_char_ratio"] - 1.0) < 1e-6 and r_fb["fallback_chars"] > 0,
       f"{r_fb.get('fallback_chunks')}/{r_fb.get('chunks')} ratio={r_fb.get('fallback_char_ratio')}")
    row_mc = MC.row_from("mock", long_src, r_fb, {"kind": "local"})
    ok("model_compare 行带 fallback_char_ratio", row_mc.get("fallback_char_ratio") == r_fb["fallback_char_ratio"])

    print("\n== 6. 红线守护 ==")
    rules = json.loads((BASE / "rules" / "filler_words.json").read_text(encoding="utf-8-sig"))
    g_w = rules["groups"]["语气词"]["words"]
    ok("「我们」「咱们」仍在语气词无条件删除组",
       "我们" in g_w and "咱们" in g_w and rules["groups"]["语气词"].get("mode") == "always")
    ok("固定 PROMPT 模板未改", LP.PROMPT == "<transcript>\n{text}\n</transcript>")
    ok("health 版本号 ≥ 2.22", S.api_health()["version"] in ("2.22", "2.23"))

    print(f"\n合计：PASS={PASS} FAIL={FAIL}")
    sys.exit(1 if FAIL else 0)


_WEAK_SET = set("的了着但")

if __name__ == "__main__":
    main()
