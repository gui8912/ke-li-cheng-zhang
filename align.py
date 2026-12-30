#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""文稿对齐：把讲义 / PPT 文字稿对齐到 ASR 的字级时间轴。

思路（不重跑声学模型）：
1. 识别结果已经带「每个有效字」的 [start_ms, end_ms]；
2. 把文稿按句切分，逐句在 ASR 有效字串的一个滑动窗口里做局部模糊匹配
   （rapidfuzz.partial_ratio_alignment），拿到该句在 ASR 里的字区间；
3. 句区间 → 时间戳区间；匹配不上的句子按前后锚点线性插值；
4. 长句复用 transcribe.split_cue 按词边界切成字幕行。

不改音频、不调模型，纯文本对齐，通常一两秒完成。

【新增 v2.15】逐行匹配率与三档可信度（借鉴 cuealign 的逐行 match 与
bombista 的 HIGH / REVIEW / FAIL + 命名信号）
────────────────────────────────────────────────────────
以前只有整篇 similarity 与一个「差异」徽标，用户不知道该查哪几行。
现在每行给出：
- match     本行有效字有多少真的对上了（长度覆盖 × 片段相似度，0~1）
- band      HIGH（可直接用）/ REVIEW（建议看一眼）/ FAIL（要人工定起点）
- signals   命名原因，说明「为什么可疑、该听哪里」，不是代码日志
- interpolated  时间是否由前后行插值而来

红线：这一层只评估「文稿句 ↔ 识别文本」的对应质量，**不改识别原文、
不改时间戳来源**；字幕轨仍以字级对齐为准。
"""

import math                  # modified(v1.2): 时间戳合法性校验
import os
import re

from rapidfuzz import fuzz

import transcribe as T

# modified(v1.2): 原来在这里又硬编码了一份标点集合，且与识别模块的
# count_effective 口径略有差异（换行/制表符）。统一引用，避免字级时间戳错位。
PUNCT = T.PUNCT

# ---------------------------------------------------------------- 【新增 v2.15】
# 三档阈值与信号。阈值刻意写成命名常量：bombista 的做法是「每个阈值都有名字、
# 都能单独测」，改一个数不至于牵动其它规则。
BAND_HIGH = 0.80        # >= 此值且无信号 → 可直接用
BAND_REVIEW = 0.60      # >= 此值但 < HIGH，或有信号 → 建议复核
GAP_OUTLIER_RATIO = 3.0     # 与相邻行间隔超过中位数的 3 倍（或低于 1/3）
GAP_OUTLIER_MIN_SAMPLES = 2  # 至少两个历史间隔才判异常
SHORT_LINE_CHARS = 6        # 有效字 <= 此值算短句，只在近处找匹配
SHORT_LINE_WINDOW = 80      # 短句的搜索窗口（字）

# 【新增 v2.22】数字 / 百分比读法等价辅助匹配（借鉴 moglearn/ciada 的「数字多
# 读音候选让原文决定」思路，Apache-2.0；本仓库无 LICENSE，不复制其代码，纯自写
# 规则表）。只当原字面匹配不足 HIGH 且等价匹配显著更好（或把 FAIL 救到 0.82 以上）
# 才采用；不改动 asr_text、文稿 text 与字级时间戳本身。
NUM_EQUIV_MIN_GAIN = 0.12       # 相对原 match 至少提升 12 个百分点
NUM_EQUIV_MIN_MATCH = 0.75      # 已有匹配时的最低等价匹配率
NUM_EQUIV_RESCUE_MIN = 0.82     # 原匹配 FAIL 时的「救回」门槛（从严）

_CN_DIG = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3,
           "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000, "万": 10000}
_CN_NUM_CHARS = set(_CN_DIG) | set(_CN_UNITS)
_CN_SCAN_SET = _CN_NUM_CHARS | {"点"}
_ARABIC_RE = re.compile(r"[0-9]+(?:\.[0-9]+)?")
_CN_RUN_RE = re.compile(r"[零〇一二三四五六七八九十百千万两点]+")
_MEASURE_WORDS = set("个家条款项年月日倍次批岁名盒瓶支片袋元")

SIGNAL_TEXT = {
    "no-anchor": "整句没在识别稿里找到，时间由前后行插值",
    "no-timestamp": "这句落在识别稿末尾没有时间戳的区间，无法定位",
    "weak-match": "只有部分字对得上，可能是串行或识别漏句",
    "lead-skip": "句首没对上，起点可能偏晚一个词",
    "short-line": "句子过短，匹配依据不足",
    "gap-outlier": "与相邻行的间隔明显偏离本课节奏",
    "interpolated": "时间由前后行插值而来，不是直接对齐",
}


def _match_ratio(se: str, span_chars: int, sim: float) -> float:
    """本行的「匹配率」：既要片段像，也要覆盖得住整句。

    partial_ratio 只看窗口里最像的那一段：文稿半句被完整识别、另半句
    完全没出现时，它仍能给 100 分。所以再乘一个长度覆盖率
    min(本句字数, 对齐片段字数) / max(...)，把「只对上一半」压下来。

    覆盖率做 60% 的宽容折算：讲义是书面语，老师讲课时会展开、加口头语，
    对齐片段比文稿长是常态；只有覆盖不到六成才开始扣分，避免把正常
    展开误判成「对不上」。
    """
    if not se:
        return 0.0
    cover = min(len(se), max(1, int(span_chars))) / max(len(se), max(1, int(span_chars)))
    cover_pen = min(1.0, cover / 0.6)
    return round(max(0.0, min(float(sim), cover_pen)), 3)


def _band_of(match: float, signals: list) -> str:
    """三档：FAIL 不可用 / REVIEW 看一眼 / HIGH 直接用。

    「有信号就至少 REVIEW」是有意的：像 lead-skip 这种情况匹配率可能
    很高（后半句完全对得上），但起点偏晚一个词，直接采用会把字幕提前。
    """
    if "no-anchor" in signals or "no-timestamp" in signals or match < BAND_REVIEW:
        return "FAIL"
    if match < BAND_HIGH or signals:
        return "REVIEW"
    return "HIGH"


def _mark_gap_outliers(rows: list):
    """给间隔异常的行加 gap-outlier 信号。

    只对已经不够干净的行（match < 0.95 或已有信号）附加，避免把讲课时
    正常的停顿、翻页、提问一律标成异常——这是 bombista 的
    GAP_OUTLIER_MIN_SAMPLES 思路，样本不足时不判。
    """
    starts = [float(r["start"]) for r in rows]
    gaps = [b - a for a, b in zip(starts, starts[1:]) if b > a]
    if len(gaps) < GAP_OUTLIER_MIN_SAMPLES:
        return
    ordered = sorted(gaps)
    mid = ordered[len(ordered) // 2]
    if mid <= 0:
        return
    for i in range(1, len(rows)):
        gap = starts[i] - starts[i - 1]
        if gap <= 0:
            continue
        if mid / GAP_OUTLIER_RATIO <= gap <= mid * GAP_OUTLIER_RATIO:
            continue
        r = rows[i]
        # 匹配本身够干净，间隔长只是停顿 / 翻页，不打扰；
        # 只有「匹配不强 + 间隔异常」同时出现才值得看一眼。
        if r.get("band") == "HIGH" or r.get("match", 0) >= 0.8:
            continue
        if "gap-outlier" not in r["signals"]:
            r["signals"].append("gap-outlier")


def _clean_ts(rows) -> list:
    """modified(v1.2 / v2.21): 校验并规范化字级时间戳，保证字序与单调性。

    <stem>.json 是磁盘上的外部文件，可能被手工改坏或来自旧版本。
    【v2.21】统一委托 transcribe.normalize_timestamps 做「结构损坏 / 倒挂 /
    起点倒退 / 越界」分级：坏项用前后合法锚点插值补齐，不再把所有坏项简单
    堆成 `last_end` 点戳（那会人为制造零时长字扎堆，触发对齐塌缩假象），
    也不再对 end < start 交换数值掩盖倒挂。仍返回等长 [[a, b], ...]。
    """
    return T.normalize_timestamps(rows)[0]


# ---------------------------------------------------------------- 【新增 v2.21】
# 对齐/时间轴塌缩体检（借鉴 meizhong986/WhisperJAV alignment_sentinel 的五信号
# 思路，MIT；本仓库无 LICENSE，仅参考机制自行实现）。
# 阈值按中文校准：日语助词天然短促（正常零时长 12~24%），中文单字正常 200~350ms，
# 字级零时长通常 <5%；但整段对齐器失配塌缩时会出现 (0,0) 扎堆、零时长成片、
# 大量字被压进零点几秒。所有信号**只提示，不改文字、不改时间轴**。
COLLAPSE_CPS = 50.0             # 字幕行每秒字数超过此值视为异常压缩
COLLAPSE_SPAN_SEC = 0.5         # ≥5 字的句子时长不足此值视为异常压缩
COLLAPSE_MIN_CUES = 20          # 字幕样本少于此条数不做全局塌缩判定（防小样本误报）
COLLAPSE_MIN_CHARS_TS = 200     # 字级样本少于此字数不做全局字级塌缩判定
COLLAPSE_ZERO_PAIR_MAX = 0.10   # (0,0) 字戳占比上限（WhisperJAV 同为 0.10）
COLLAPSE_ZERO_DUR_MAX = 0.30    # 零/负时长字占比上限（中文校准：30% 远高于正常 <5%）
COLLAPSE_HIGH_CPS_MAX = 0.10    # CPS > 50 的字幕行占比上限
COLLAPSE_SHORT_SPAN_MAX = 0.15  # ≥5 字且 span < 0.5s 的字幕行占比上限


def collapse_health(ts_raw: list, cues: list = None) -> dict:
    """计算时间轴塌缩指标并返回是否疑似塌缩与中文原因（纯只读评估）。

    字级指标用**未净化的原始** ts_raw 计算（净化后的占位会改变坏戳分布），
    字幕级指标在 cues 上计算。任一超阈值即 collapsed=True，附具体百分比。
    """
    valid = []
    total = 0
    for t in ts_raw or []:
        total += 1
        if isinstance(t, (list, tuple)) and len(t) >= 2:
            try:
                a, b = float(t[0]), float(t[1])
                if math.isfinite(a) and math.isfinite(b):
                    valid.append((a, b))
                    continue
            except (TypeError, ValueError, OverflowError):
                pass
    zp = sum(1 for a, b in valid if a == 0 and b == 0)
    zd = sum(1 for a, b in valid if b <= a)
    zero_pair_ratio = round(zp / max(1, total), 4)
    zero_dur_ratio = round(zd / max(1, len(valid)), 4)

    n_cues = len(cues or [])
    high_cps_n = short_span_n = 0
    for c in (cues or []):
        dur = max(0.0, float(c.get("end") or 0) - float(c.get("start") or 0))
        n = max(1, len(_eff(str(c.get("text") or ""))))
        cps = n / max(dur, 0.001)
        if cps > COLLAPSE_CPS:
            high_cps_n += 1
        if n >= 5 and dur < COLLAPSE_SPAN_SEC:
            short_span_n += 1
    high_cps_ratio = round(high_cps_n / max(1, n_cues), 4)
    short_span_ratio = round(short_span_n / max(1, n_cues), 4)

    signals = []
    if total >= COLLAPSE_MIN_CHARS_TS and zero_pair_ratio > COLLAPSE_ZERO_PAIR_MAX:
        signals.append(f"起点为 (0,0) 的字戳占 {zero_pair_ratio * 100:.1f}%"
                       f"（上限 {COLLAPSE_ZERO_PAIR_MAX * 100:.0f}%），像对齐器塌在片头")
    if total >= COLLAPSE_MIN_CHARS_TS and zero_dur_ratio > COLLAPSE_ZERO_DUR_MAX:
        signals.append(f"零/负时长字戳占 {zero_dur_ratio * 100:.1f}%"
                       f"（上限 {COLLAPSE_ZERO_DUR_MAX * 100:.0f}%），时间轴疑似压扁")
    if n_cues >= COLLAPSE_MIN_CUES and high_cps_ratio > COLLAPSE_HIGH_CPS_MAX:
        signals.append(f"每秒字数超过 {COLLAPSE_CPS:.0f} 的字幕占 {high_cps_ratio * 100:.1f}%"
                       f"（上限 {COLLAPSE_HIGH_CPS_MAX * 100:.0f}%）")
    if n_cues >= COLLAPSE_MIN_CUES and short_span_ratio > COLLAPSE_SHORT_SPAN_MAX:
        signals.append(f"{COLLAPSE_SPAN_SEC:.1f} 秒内塞入 ≥5 字的字幕占 {short_span_ratio * 100:.1f}%"
                       f"（上限 {COLLAPSE_SHORT_SPAN_MAX * 100:.0f}%）")
    return {
        "collapsed": bool(signals),
        "signals": signals,
        "zero_pair_ratio": zero_pair_ratio,
        "zero_dur_ratio": zero_dur_ratio,
        "high_cps_ratio": high_cps_ratio,
        "short_span_ratio": short_span_ratio,
        "ts_total": total,
        "cues_total": n_cues,
    }


def _eff(s: str) -> str:
    """只保留参与时间戳对齐的有效字（去标点与空白）"""
    return "".join(c for c in s if c not in PUNCT)


def _parse_cn_num(s: str):
    """保守解析中文数字串（十五 / 二百 / 两百 / 三点五 / 二零二六），失败返回 None。"""
    if not s or len(s) > 12:
        return None
    # 4 位纯数字字串按年份逐位读法处理（二零二六 → 2026）
    if len(s) == 4 and all(c in _CN_DIG for c in s):
        return int("".join(str(_CN_DIG[c]) for c in s))
    if "点" in s:
        head, _, tail = s.partition("点")
        if not tail or any(c not in _CN_DIG for c in tail):
            return None
        whole = _parse_cn_num(head) if head else 0
        if whole is None:
            return None
        frac = "".join(str(_CN_DIG[c]) for c in tail)
        return float(f"{int(whole)}.{frac}")
    total, num = 0, 0
    for ch in s:
        if ch in _CN_DIG:
            num = _CN_DIG[ch]
        elif ch in _CN_UNITS:
            total += (num or 1) * _CN_UNITS[ch]
            num = 0
        else:
            return None
    val = total + num
    # 纯并列数字如「一二」「二三」不当作十二理解（上面循环本算 3，直接拒掉）
    if all(c in _CN_DIG for c in s) and len(s) >= 2:
        return None
    return val


def _num_key(v) -> str:
    f = float(v)
    return str(int(f)) if f.is_integer() else f"{f:g}"


def _match_tokens(s: str):
    """把有效字串切成 (tokens, spans)，数字块合并为数值 token，其余每字一个 token。

    spans[k] = (start, end) 是该 token 在原字符串 s 中的半开字符区间，用于把
    模糊匹配结果精确还原回原字下标（即时间戳下标）。
    """
    tokens, spans = [], []
    i, n = 0, len(s)
    while i < n:
        if s.startswith("百分之", i):
            m = _CN_RUN_RE.match(s, i + 3)
            v = _parse_cn_num(m.group(0)) if m else None
            if v is not None:
                tokens.append("P:" + _num_key(v))
                spans.append((i, m.end()))
                i = m.end()
                continue
        ch = s[i]
        if "0" <= ch <= "9":
            m = _ARABIC_RE.match(s, i)
            body = m.group(0)
            j = m.end()
            if j < n and s[j] == "%":
                tokens.append("P:" + _num_key(body))
                spans.append((i, j + 1))
                i = j + 1
            else:
                tokens.append("N:" + _num_key(body))
                spans.append((i, j))
                i = j
            continue
        if ch in _CN_SCAN_SET:
            m = _CN_RUN_RE.match(s, i)
            run = m.group(0)
            use = None
            if 2 <= len(run) <= 10:
                # 含十/百/千/点/两的复字数词，或 4 位年份读法
                if (any(c in run for c in "十百千万点两")) or (
                        len(run) == 4 and all(c in _CN_DIG for c in run)):
                    use = run
            elif len(run) == 1 and i + 1 < n and s[i + 1] in _MEASURE_WORDS:
                use = run
            v = _parse_cn_num(use) if use else None
            if v is not None:
                tokens.append("N:" + _num_key(v))
                spans.append((i, i + len(use)))
                i += len(use)
                continue
        tokens.append(f"C:{ch}")
        spans.append((i, i + 1))
        i += 1
    return tokens, spans


def _num_equiv_align(se: str, window: str, cursor: int, n_ts: int):
    """数字等价 token 序列上的局部对齐；返回 (a, b, score, match, lead_skip) 或 None。"""
    t_se, sp_se = _match_tokens(se)
    t_win, sp_win = _match_tokens(window)
    if not t_win or not any(t.startswith(("N:", "P:")) for t in t_se):
        return None
    code_of = {}

    def enc(tokens):
        out = []
        for t in tokens:
            if t not in code_of:
                code_of[t] = chr(0xE000 + len(code_of))
            out.append(code_of[t])
        return "".join(out)

    al = fuzz.partial_ratio_alignment(enc(t_se), enc(t_win))
    if not al or al.score < 60 or al.dest_end <= al.dest_start:
        return None
    ws = sp_win[al.dest_start][0]
    we = sp_win[min(al.dest_end - 1, len(sp_win) - 1)][1]
    a, b = cursor + ws, cursor + we
    if b <= a or a >= n_ts:
        return None
    b = min(b, n_ts)
    match = _match_ratio(se, b - a, al.score / 100.0)
    lead_src = sp_se[al.src_start][0] if al.src_start < len(sp_se) else len(se)
    lead_skip = lead_src >= max(2, len(se) // 4)
    return a, b, round(al.score / 100.0, 4), match, lead_skip, ws


def split_sentences(text: str) -> list:
    """按句末标点与换行切句；少于 2 个有效字的碎片并回上一句。"""
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    parts = re.split(r"(?<=[。！？；!?;])\s*|\n+", text)
    out = []
    for p in parts:
        s = p.strip()
        if not s:
            continue
        if out and len(_eff(s)) < 2:
            out[-1] += s
        else:
            out.append(s)
    return out


def _fill_missing(rows: list, total_dur: float) -> list:
    """给没有匹配上的句子按前后锚点按字数插值。"""
    anchors = [i for i, r in enumerate(rows) if r.get("a") is not None]
    if not anchors:
        total_chars = sum(max(1, len(_eff(r["text"]))) for r in rows) or 1
        cur = 0.0
        for r in rows:
            span = total_dur * max(1, len(_eff(r["text"]))) / total_chars
            r["start"], r["end"] = cur, min(total_dur, cur + span)
            cur += span
        return rows

    def spread(group, t0, t1):
        chars = sum(max(1, len(_eff(r["text"]))) for r in group) or 1
        cur = t0
        for r in group:
            span = max(0.0, t1 - t0) * max(1, len(_eff(r["text"]))) / chars
            r["start"], r["end"] = cur, cur + span
            cur += span

    first = anchors[0]
    if first > 0:
        spread(rows[:first], 0.0, rows[first]["start"])

    for x, y in zip(anchors, anchors[1:]):
        if y == x + 1:
            continue
        t0, t1 = rows[x]["end"], rows[y]["start"]
        if t1 <= t0:
            t1 = t0 + 0.2 * (y - x)
        spread(rows[x + 1:y], t0, t1)

    last = anchors[-1]
    if last < len(rows) - 1:
        t0 = rows[last]["end"]
        spread(rows[last + 1:], t0, max(t0 + 0.5, total_dur))
    return rows


def align(script: str, asr_text: str, timestamps: list) -> dict:
    """把文稿对齐到识别时间轴。

    参数
    ----
    script      讲义 / PPT 文字稿全文
    asr_text    ASR 识别全文
    timestamps  [[start_ms, end_ms], ...]，每个有效字一个

    返回
    ----
    {cues, sentences, similarity, matched, total}
    cues 里每条同时带 text（文稿）与 asr_text（识别原句），
    前端可以切换「按文稿 / 按识别」而不用重跑。
    """
    asr_eff = _eff(asr_text or "")
    # 【新增 v2.15】保留未截断的全文，用来区分「文稿里多出来的句子」与
    # 「识别稿末尾没有时间戳」——后者不是文稿的问题，报错要说得准。
    asr_full = asr_eff
    ts_all = _clean_ts(timestamps)        # modified(v1.2): 先净化外部时间戳
    n = min(len(asr_eff), len(ts_all))
    if n <= 0:
        raise ValueError(
            "识别结果没有字级时间戳，无法对齐；请用 Qwen3-ASR 或带时间戳的模型重跑一次")
    asr_eff = asr_eff[:n]
    ts = ts_all[:n]

    # 有效字下标 → 原文位置，后面切 asr_text 用
    eff_to_orig = [i for i, c in enumerate(asr_text) if c not in PUNCT][:n]

    sents = split_sentences(script)
    if not sents:
        raise ValueError("文稿为空")

    total_dur = max(0.5, float(ts[-1][1]) / 1000.0)
    rows, cursor = [], 0

    for s in sents:
        se = _eff(s)
        if not se:
            continue
        # 窗口取本句长度的 3 倍 + 240 字，至少 480 字。
        # 太小容易错过插入语，太大容易被重复短语带偏。
        win_len = min(len(asr_eff) - cursor, max(len(se) * 3 + 240, 480))
        # 【新增 v2.15】短句只在近处找：像「怎么查？」「对吧」这类 3~6 字
        # 的短语，全课会出现几十次。480 字的窗口会把它匹配到远处的同形句，
        # cursor 一错，后面整段连续串位（真实 4 万字课实测第 28~32 行全 FAIL）。
        # 紧邻的下一句不会离上一句超过几十字，收窄到 80 字既够用又不会跳远。
        if len(se) <= SHORT_LINE_CHARS:
            win_len = min(win_len, SHORT_LINE_WINDOW)
        # 【新增 v2.15】收尾保护：cursor 因「回退两个字」贴到文本末尾时，
        # 最后一句会只剩一两个字的窗口，原样重述也会被判 FAIL（真实课实测）。
        # 只在这种情况下向前多看一点，不影响正常顺序推进。
        if win_len < len(se) and cursor > 0:
            cursor = max(0, min(cursor, n - len(se) * 2 - 60))
            win_len = min(n - cursor, max(len(se) * 3 + 240, 480))
        if win_len <= 0:
            head = se[:min(8, len(se))]
            tail_only = bool(head) and asr_full.find(head, n) >= 0
            rows.append({"text": s, "a": None, "b": None, "score": 0.0,
                         "match": 0.0,
                         "signals": ["no-timestamp" if tail_only else "no-anchor"],
                         "band": "FAIL", "interpolated": True})
            continue
        window = asr_eff[cursor:cursor + win_len]
        al = fuzz.partial_ratio_alignment(se, window)
        hit = None          # (a, b, score, match, signals, num_equiv)
        if al and al.score >= 55 and al.dest_end > al.dest_start:
            a = cursor + al.dest_start
            b = cursor + al.dest_end
            # 【新增 v2.15】匹配率与命名信号：让「该查哪一行」有依据
            match = _match_ratio(se, b - a, al.score / 100.0)
            signals = []
            if match < BAND_HIGH:
                signals.append("weak-match")
            # 本句开头若干字没有参与匹配：起点可能晚一个词（bombista 的 lead-fallback）
            if al.src_start >= max(2, len(se) // 4):
                signals.append("lead-skip")
            if len(se) <= 3 and match < 0.95:
                signals.append("short-line")
            hit = (a, b, al.score / 100.0, match, signals, False)

        # 【新增 v2.22】数字/百分比读法等价补充：
        # 采纳条件（满足其一）——①原 FAIL 且等价匹配 ≥0.82 救回；
        # ②等价匹配 ≥0.75 且比原 match 高 ≥0.12；③等价匹配把原字面漏掉的
        # 窗口前段字找回（起点更准：ws < 原 dest_start）且 match 降幅 ≤0.02。
        cur_match = hit[3] if hit else 0.0
        if (os.environ.get("ASR_ALIGN_NUM_EQUIV", "1") != "0"
                and any(c.isdigit() or c in _CN_SCAN_SET or c == "%" for c in se)):
            cand = _num_equiv_align(se, window, cursor, n)
            if cand is not None:
                a2, b2, score2, match2, lead2, ws2 = cand
                ok_gain = (hit is not None and match2 >= cur_match + NUM_EQUIV_MIN_GAIN
                           and match2 >= NUM_EQUIV_MIN_MATCH)
                ok_rescue = (hit is None and match2 >= NUM_EQUIV_RESCUE_MIN)
                ok_lead = (hit is not None and ws2 < al.dest_start
                           and match2 >= max(NUM_EQUIV_MIN_MATCH, cur_match - 0.02))
                if ok_gain or ok_rescue or ok_lead:
                    sig2 = []
                    if match2 < BAND_HIGH:
                        sig2.append("weak-match")
                    if lead2:
                        sig2.append("lead-skip")
                    if len(se) <= 3 and match2 < 0.95:
                        sig2.append("short-line")
                    hit = (a2, b2, score2, match2, sig2, True)

        if hit is not None:
            a, b, score, match, signals, n_eq = hit
            rows.append({"text": s, "a": a, "b": b, "score": score,
                         "match": match, "signals": signals,
                         "num_equiv": n_eq,
                         "band": _band_of(match, signals), "interpolated": False})
            # 允许回退两个字：讲课时常有「这个 / 那么」被 ASR 吞掉
            cursor = max(cursor, b - 2)
        else:
            # 【新增 v2.15】如果这句话只出现在「有文字、没时间戳」的尾部区间，
            # 报「时间戳缺失」而不是「文稿对不上」——两者处理方式完全不同。
            head = se[:min(8, len(se))]
            tail_only = bool(head) and asr_full.find(head, n) >= 0
            rows.append({"text": s, "a": None, "b": None, "score": 0.0,
                         "match": 0.0, "num_equiv": False,
                         "signals": ["no-timestamp" if tail_only else "no-anchor"],
                         "band": "FAIL", "interpolated": True})

    num_equiv_count = sum(1 for r in rows if r.get("num_equiv"))
    matched = sum(1 for r in rows if r.get("a") is not None)
    if matched == 0:
        raise ValueError("文稿与识别内容差异过大，找不到可对齐的句子；请确认文稿与音频是同一门课")

    for r in rows:
        if r.get("a") is not None:
            a = r["a"]
            b = min(r["b"], n)
            r["start"] = ts[a][0] / 1000.0
            r["end"] = ts[b - 1][1] / 1000.0
            if r["end"] <= r["start"]:
                r["end"] = r["start"] + 0.2
            oa, ob = eff_to_orig[a], eff_to_orig[b - 1] + 1
            r["asr_text"] = asr_text[oa:ob].strip()
        else:
            r["start"] = r["end"] = 0.0
            r["asr_text"] = ""

    rows = _fill_missing(rows, total_dur)

    # 【新增 v2.15】插值补齐后才有完整时间轴，此时判「间隔异常」并重算三档。
    _mark_gap_outliers(rows)
    for r in rows:
        r["band"] = _band_of(float(r.get("match") or 0.0), r.get("signals") or [])

    cues, prev_end = [], 0.0
    for r in rows:
        st = max(prev_end, float(r.get("start") or 0.0))
        et = max(st + 0.2, float(r.get("end") or st + 0.2))
        # modified(v1.2): 插值尾段可能越过音频总时长，夹回有依据的边界
        et = min(et, max(st + 0.2, total_dur))
        # modified(v1.2): 纯标点句原来会切出空字幕条
        pieces = [p for p in T.split_cue(r["text"]) if p.strip()] or [r["text"]]
        total = sum(len(p) for p in pieces) or 1
        cur = st
        for p in pieces:
            span = (et - st) * len(p) / total
            cues.append({
                "start": round(cur, 3),
                "end": round(cur + span, 3),
                "text": p,
                "asr_text": r.get("asr_text") or "",
                # 【新增 v2.15】逐行匹配率 / 三档 / 命名原因 / 是否插值
                "match": round(float(r.get("match") or 0.0), 3),
                "band": r.get("band") or "FAIL",
                "signals": list(r.get("signals") or []),
                "interpolated": bool(r.get("interpolated")),
                # 保留旧字段：前端「差异」徽标与旧调用方继续可用
                "similarity": round(float(r.get("score") or 0.0), 3),
                "warn": (r.get("band") or "FAIL") != "HIGH",
            })
            cur += span
        prev_end = et

    overall = sum(float(r.get("score") or 0.0)
                  for r in rows if r.get("a") is not None) / max(1, len(rows))
    bands = {"HIGH": 0, "REVIEW": 0, "FAIL": 0}
    for r in rows:
        bands[r["band"]] = bands.get(r["band"], 0) + 1
    flagged = [{
        "i": i + 1, "text": r["text"], "band": r["band"],
        "match": round(float(r.get("match") or 0.0), 3),
        "signals": [SIGNAL_TEXT.get(x, x) for x in (r.get("signals") or [])],
        "start": round(float(r["start"]), 2), "end": round(float(r["end"]), 2),
    } for i, r in enumerate(rows) if r["band"] != "HIGH"]

    rep = [f"# 对齐报告", "",
           f"- 文稿 {len(rows)} 句：HIGH {bands['HIGH']} / "
           f"REVIEW {bands['REVIEW']} / FAIL {bands['FAIL']}",
           f"- 整体相似度 {round(overall, 3)}，直接对上 {matched} 句", ""]
    if flagged:
        rep += ["## 建议先查这几行", "",
                "| 行 | 档位 | 匹配率 | 时间 | 原因 | 文稿 |", "|---|---|---|---|---|---|"]
        for f in flagged:
            rep.append(
                f"| {f['i']} | {f['band']} | {f['match']:.0%} | "
                f"{f['start']:.1f}s | {'；'.join(f['signals']) or '—'} | "
                f"{str(f['text']).replace('|', chr(92) + '|')[:40]} |")
    else:
        rep.append("全部 HIGH，没有需要人工确认的行。")

    # 【新增 v2.21】时间轴健康分级报告与塌缩体检：只附加提示，绝不回改上面的
    # 任何 start/end 或文字（遵守字幕轨与「只提示」红线）。
    _, ts_report = T.normalize_timestamps(timestamps)
    collapse = collapse_health(timestamps, cues)
    if ts_report["alignment_error"] or collapse["signals"]:
        rep += ["", "## 时间轴体检提示（只提示，未改文字与时间）", ""]
        if ts_report["alignment_error"]:
            rep.append(f"- 原始时间戳分级：{ts_report['alignment_error']}")
        for s in collapse["signals"]:
            rep.append(f"- 塌缩信号：{s}")
    return {
        "cues": cues,
        "sentences": [
            {"text": r["text"], "start": round(r["start"], 3), "end": round(r["end"], 3),
             "score": round(float(r.get("score") or 0.0), 3),
             "match": round(float(r.get("match") or 0.0), 3),
             "band": r["band"], "signals": list(r.get("signals") or []),
             "interpolated": bool(r.get("interpolated")),
             "num_equiv": bool(r.get("num_equiv")),
             "asr_text": r.get("asr_text") or ""}
            for r in rows
        ],
        "similarity": round(overall, 3),
        "matched": matched,
        "total": len(rows),
        "num_equiv_count": num_equiv_count,
        # 【新增 v2.15】三档统计、非 HIGH 行清单与可落盘的 Markdown 报告
        "bands": bands,
        "flagged": flagged,
        "report": "\n".join(rep),
        # 【新增 v2.21】原始时间戳分级与塌缩体检（只提示用）
        "ts_report": ts_report,
        "collapse": collapse,
    }
