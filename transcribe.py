#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
授课文稿转写主脚本
==================
视频/音频 → 抽取 16k 单声道 → FunASR 识别 → 字级时间戳对齐 → SRT / TXT / JSON

用法：
    python transcribe.py -i 网课.mp4
    python transcribe.py -i 网课.mp4 --model sensevoice --clean
    python transcribe.py -i ./课程目录/           # 批处理整个目录
"""

import argparse
import json
import math                      # 【新增 v2.21】时间戳有限性校验（NaN/Inf）
import os
import re
import subprocess
import sys
import threading                    # 【新增 v2.4】FunASR 整段识别期间的心跳进度
import time
import uuid                        # 【新增 v2.23】转码临时文件随机名
import warnings
from pathlib import Path

import device_auto as DA          # 【新增 v2.20】有显卡优先显卡 / 异常自动回退 CPU

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent
HOTWORD_FILE = BASE / "terms" / "hotwords.txt"

# 模型根解析：优先 ASR_MODEL_ROOT 环境变量；其次沿用开发机约定 D:\AI\models
# （仅当该目录确实存在时采用，向后兼容本机现有模型库，行为不变）；否则回退到
# 项目内 ./models——普通笔记本没有 D 盘也能开箱即用，模型随用随下到项目目录。
def _default_model_root() -> Path:
    if os.environ.get("ASR_MODEL_ROOT"):
        return Path(os.environ["ASR_MODEL_ROOT"])
    legacy = Path(r"D:\AI\models")
    if legacy.exists():
        return legacy
    return BASE / "models"


MODEL_ROOT = _default_model_root()
os.environ.setdefault("MODELSCOPE_CACHE", str(MODEL_ROOT / "modelscope"))
os.environ.setdefault("HF_HOME", str(MODEL_ROOT / "huggingface"))
os.environ.setdefault("HF_HUB_CACHE", str(MODEL_ROOT / "huggingface" / "hub"))

MEDIA_EXT = {".mp4", ".mkv", ".avi", ".mov", ".flv", ".wmv", ".webm",
             ".mp3", ".m4a", ".wav", ".flac", ".aac", ".ogg", ".wma"}

# 【新增 v2.23】转码超时上限（秒）。损坏 / 异常输入会让 ffmpeg 解码器无限期挂住，
# 队列 worker 线程随之永久卡死（与 v1.2 给波形解码加超时同一类坑）。音频转码
# 正常远快于实时，1800s 极宽裕，正常课件不会触发；可用 ASR_FFMPEG_TIMEOUT 调整。
FFMPEG_TIMEOUT = int(os.environ.get("ASR_FFMPEG_TIMEOUT") or 1800)


def _atomic_write(p: Path, text: str) -> None:
    """【新增 v2.23】产物原子写：uuid 临时名 + os.replace + PermissionError 重试。

    对齐 server._atomic_write / edit_state 的既有标准。识别产物（raw.srt /
    raw.txt / meta.json / tracks.json）是重启重建、文稿对齐、同名去重的依据，
    写到一半进程退出会留下半截文件，让下游悄悄退化。临时名带随机后缀，
    服务端与命令行同时跑同一输出目录时也不互相覆盖。
    """
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        for attempt in range(3):
            try:
                os.replace(tmp, p)
                break
            except PermissionError:
                if attempt == 2:
                    raise
                time.sleep(0.05)
    except OSError:
        tmp.unlink(missing_ok=True)
        raise

MODELS = {
    "paraformer": {
        "model": "paraformer-zh",
        "vad": "fsmn-vad",
        "punc": "ct-punc",
        "hotword": True,
        "backend": "funasr",
        "note": "中文稳、字级时间戳、支持热词 —— 出字幕首选",
    },
    "sensevoice": {
        "model": "iic/SenseVoiceSmall",
        "vad": "fsmn-vad",
        "punc": None,
        "hotword": False,
        "backend": "funasr",
        "note": "最快，自带标点，不支持热词",
    },
    "qwen3-asr": {
        "model": "Qwen/Qwen3-ASR-1.7B",
        "vad": None,
        "punc": None,
        "hotword": False,
        "backend": "qwen3",
        "aligner": "Qwen/Qwen3-ForcedAligner-0.6B",
        "dtype": "bfloat16",
        "note": "精度最高，CPU 约 2.4 倍实时，字级时间戳靠强制对齐，不支持热词",
    },
}

# modified(v1.2): 补上换行/制表符，与 align.py 的「有效字」口径统一。
# 原来两处各写一份 PUNCT，ASR 文本含换行时字级时间戳会整体错位。
PUNCT = set("，。、；：？！,.;:?!…—~·\"'“”‘’（）()《》【】<>　 \n\r\t")
SENT_END = "。！？!?"


# ────────────────────────── 音频准备 ──────────────────────────

def _is_16k_mono(path: Path) -> bool:
    """判断 wav 是否已经是 16kHz 单声道。

    modified: 原实现只看后缀就 return src，48kHz 立体声 wav 会被直接送进模型。
    这里用标准库 wave 读文件头；读不了（浮点 / WAVE_FORMAT_EXTENSIBLE）就
    当作不合格，交给 ffmpeg 统一转码，宁可多转一次也不要识别出怪结果。
    """
    try:
        import wave
        with wave.open(str(path), "rb") as w:
            # 【修改 v2.7】补上 16bit 判定：24bit / 32bit wav 也满足「16k 单声道」，
            # 旧判断会直接放行，后面按 <i2 读取就整段变成噪声。
            return (w.getframerate() == 16000 and w.getnchannels() == 1
                    and w.getsampwidth() == 2)
    except Exception:
        return False


def ensure_wav(src: Path, outdir: Path, stem: str = None) -> Path:
    """非 16k 单声道 wav 一律转码；确认合格才原样返回"""
    stem = stem or src.stem                                  # modified: 支持外部指定去重后的名字
    if src.suffix.lower() == ".wav" and _is_16k_mono(src):   # modified: 原来只判断后缀
        return src
    import imageio_ffmpeg
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    dst = outdir / (stem + ".16k.wav")
    if dst.exists() and dst.stat().st_mtime > src.stat().st_mtime:
        print(f"  复用已转码音频：{dst.name}")
        return dst
    print(f"  转码中：{src.name} → 16kHz 单声道")
    # 【修复 v2.23】先写随机临时名再原子替换：旧实现直接写 dst，转码中途被强杀
    # 会留下半截 wav，而它的 mtime 比源新，下次 ensure_wav 误判「已转码」直接复用，
    # 把截断音频送进模型。临时名带 uuid，并发转码同名文件也不互相覆盖。
    tmp = dst.with_name(f"{stem}.16k.{uuid.uuid4().hex[:8]}.wav")
    cmd = [exe, "-y", "-i", str(src), "-vn", "-ar", "16000", "-ac", "1",
           "-f", "wav", str(tmp)]
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=FFMPEG_TIMEOUT)
    except subprocess.TimeoutExpired as exc:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"ffmpeg 转码超时（{FFMPEG_TIMEOUT}s），文件可能损坏：{src.name}") from exc
    if p.returncode != 0:
        tmp.unlink(missing_ok=True)
        # modified(v1.2): 库函数不该调 sys.exit()。SystemExit 是 BaseException，
        # 服务端队列线程的 except Exception 抓不到，一个坏音频就能让整个
        # 串行队列静默停摆。改成普通异常，由 CLI / worker 各自处理。
        raise RuntimeError(
            f"ffmpeg 转码失败：{p.stderr.decode('utf-8', 'ignore')[-800:]}")
    os.replace(tmp, dst)
    return dst


def unique_stem(src: Path, outdir: Path) -> str:
    """给同一输出目录下的同名源文件分配不冲突的 stem。

    modified: 新增。批处理 ./课程A/第1讲.mp4 与 ./课程B/第1讲.mp4 时，
    原来两者都叫「第1讲」，产物互相覆盖，还会错误复用对方的转码音频。
    规则：已有同名产物且 meta.source 指向别的文件 → 追加 _2、_3…
    单文件场景、或重复处理同一个文件，仍然拿到原名。
    """
    def _src_of(meta_path: Path) -> str:
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            return str((data.get("meta") or {}).get("source") or "")
        except Exception:
            return ""

    stem = src.stem
    meta = outdir / f"{stem}.json"
    if not meta.exists():
        return stem
    old = _src_of(meta)
    if not old or Path(old).resolve() == src.resolve():
        return stem

    for i in range(2, 100):
        cand = f"{stem}_{i}"
        m2 = outdir / f"{cand}.json"
        if not m2.exists():
            return cand
        if Path(_src_of(m2)).resolve() == src.resolve():
            return cand                      # 就是自己，复用已有产物
    return stem


# ────────────────────────── 热词 ──────────────────────────

def load_hotwords(path: Path, default_weight: int = 20) -> str:
    """读取热词表，返回 FunASR 要求的 '词 权重 词 权重' 格式。

    【修改 v2.7】权重只接受 1–100 的整数；`词|abc` 这种写错的条目按
    「整行是一个词」处理，与术语表界面的解析口径保持一致。
    旧实现会把 abc 原样拼进热词串，FunASR 解析失败后整张热词表静默失效。
    """
    if not path.exists():
        return ""
    parts = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        word, weight = line, default_weight
        if "|" in line:
            head, tail = line.split("|", 1)
            head, tail = head.strip(), tail.strip()
            if head and tail.isdigit() and 1 <= int(tail) <= 100:
                word, weight = head, int(tail)
            # 后缀不是合法权重：整行当词，不乱解释（与 glossary.parse_items 一致）
        if word:
            parts.append(f"{word} {weight}")
    return " ".join(parts)


# ────────────────────────── 时间戳对齐 ──────────────────────────

def fmt_ts(ms) -> str:
    ms = int(max(0, ms))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def count_effective(text: str) -> int:
    """统计参与时间戳对齐的有效字数（去掉标点与空白）"""
    return sum(1 for c in text if c not in PUNCT)


# 【新增 v2.21】时间戳「结构损坏 vs 越界」分级（借鉴 chosenecho/qwen3-asr-server
# `primary_result` 的校验契约 previous <= a <= b 与 `long_audio.py` 的越界降级：
# 保留文字、坏戳不硬塞假时间，另写 alignment_error；MIT，本仓库无 LICENSE，
# 仅参考机制自行实现）。
# 容差 80ms：ForcedAligner 的帧步长与浮点换算常有几毫秒误差，末字略超片尾在
# 容差内夹回即可；超出容差的越界戳若原样保留会把后续字幕整段推后，必须降级。
TS_END_TOLERANCE_MS = 80


def _ts_num(v) -> float:
    """严格数值校验：拒绝 bool、字符串、None、NaN/Inf，兼容 numpy 标量。"""
    if v is None or isinstance(v, (bool, str, bytes)):
        raise ValueError("not numeric")
    f = float(v)
    if not math.isfinite(f):
        raise ValueError("not finite")
    return f


def normalize_timestamps(ts: list, duration_ms=None,
                         tolerance_ms: int = TS_END_TOLERANCE_MS) -> tuple:
    """字级时间戳分级校验与兜底，返回 (clean_ts, report)。

    分四类计数（互不混为一谈，方便判断是模型坏了还是音频切片边界问题）：
      broken        结构损坏：非数组 / 长度不足 2 / bool / 字符串 / NaN / Inf
      reversed      起止倒挂：end < start（不再像旧版那样交换 a,b 掩盖问题）
      non_monotonic 起点倒退：本字 start < 前一合法字 start
      out_of_range  越界：负数超容差，或超出 duration_ms + tolerance_ms
      clamped       容差内轻微越界：直接夹回 [0, duration_ms]，不算坏戳

    兜底原则：
      · 文字一个不动（本函数只处理时间戳数组，下标与字数关系不变）；
      · 坏戳位置用前后最近合法锚点插值（首尾坏段用邻近锚点点戳），最后统一
        保证 previous_end <= a <= b 单调非降，绝不产生倒挂字幕；
      · report['alignment_error'] 只在真发生坏戳降级（repaired > 0）时非空。
    """
    try:
        rows = [] if ts is None or isinstance(ts, (str, bytes, dict)) else list(ts)
    except TypeError:
        rows = []
    total = len(rows)
    dur = float(duration_ms) if (duration_ms is not None and float(duration_ms) > 0) else None
    tol = float(tolerance_ms)
    n_broken = n_rev = n_mono = n_oor = n_clamp = 0
    vals = [None] * total
    prev_a = None
    for i, t in enumerate(rows):
        a = b = None
        bad_kind = ""
        if not isinstance(t, (list, tuple)) or len(t) < 2:
            bad_kind = "broken"
        else:
            try:
                a, b = _ts_num(t[0]), _ts_num(t[1])
            except (TypeError, ValueError, OverflowError):
                bad_kind = "broken"
        if not bad_kind and b < a:
            bad_kind = "reversed"
        if not bad_kind:
            # 先判是否明显越界；容差内轻微越界夹回合法区间
            oor = (a < -tol) or (dur is not None and (a > dur + tol or b > dur + tol))
            if oor:
                bad_kind = "out_of_range"
            else:
                ca = min(max(a, 0.0), dur) if dur is not None else max(a, 0.0)
                cb = min(max(b, ca), dur) if dur is not None else max(b, ca)
                if (ca, cb) != (a, b):
                    n_clamp += 1
                a, b = ca, cb
                if prev_a is not None and a < prev_a - 1e-6:
                    bad_kind = "non_monotonic"
        if bad_kind:
            if bad_kind == "broken":
                n_broken += 1
            elif bad_kind == "reversed":
                n_rev += 1
            elif bad_kind == "non_monotonic":
                n_mono += 1
            else:
                n_oor += 1
            continue
        vals[i] = [a, b]
        prev_a = a

    repaired = total - sum(1 for v in vals if v is not None)
    # 逐段用前后合法锚点补齐 None 位置
    i = 0
    while i < total:
        if vals[i] is not None:
            i += 1
            continue
        j = i
        while j < total and vals[j] is None:
            j += 1
        left_b = vals[i - 1][1] if i > 0 else None
        right_a = vals[j][0] if j < total else None
        m = j - i
        for k in range(m):
            idx = i + k
            if left_b is not None and right_a is not None and right_a > left_b:
                step = (right_a - left_b) / (m + 1)
                sa = left_b + step * (k + 1)
                sb = min(right_a, sa + step * 0.8)
                vals[idx] = [sa, sb]
            elif left_b is not None:
                vals[idx] = [left_b, left_b]
            elif right_a is not None:
                vals[idx] = [right_a, right_a]
            else:
                vals[idx] = [0.0, 0.0]
        i = j

    # 契约：起点非降（previous_start <= a）且 b >= a；不强行把 a 抬到前一字 end，
    # 避免外部源合法的字尾轻微重叠被改写（真实 Qwen3/FunASR 数据本来零重叠，
    # 两种口径下均逐字节不变，万字课实测复核）。
    out, prev_start = [], None
    for a, b in vals:
        if prev_start is not None and a < prev_start:
            a = prev_start
        b = max(b, a)
        ia, ib = int(round(a)), int(round(b))
        if ib < ia:
            ib = ia
        out.append([ia, ib])
        prev_start = a

    parts = []
    if n_broken:
        parts.append(f"结构损坏 {n_broken} 处")
    if n_rev:
        parts.append(f"起止倒挂 {n_rev} 处")
    if n_mono:
        parts.append(f"起点倒退 {n_mono} 处")
    if n_oor:
        parts.append(f"时间越界 {n_oor} 处")
    alignment_error = ("；".join(parts) + "，已保留全部文字并用邻近合法时间补齐") if parts else ""
    report = {
        "total": total, "repaired": repaired, "broken": n_broken,
        "reversed": n_rev, "non_monotonic": n_mono, "out_of_range": n_oor,
        "clamped": n_clamp, "alignment_error": alignment_error,
    }
    return out, report


# 【新增 v2.22】片末假句号软切分（借鉴 LanceLRQ/qwen3-asr-service
# sentence_segmenter.py 的「块末是否强切看停顿证据」思路，MIT；本仓库无 LICENSE，
# 按机制自行实现）。Qwen3 逐片独立识别，片尾常被模型补一个「。」；合并后若切点
# 两侧语音并未停（间隙 < 0.6s），这个句号只是切片伪影。这里只把它不当硬切句点，
# **文字一个不改、缓存键与片缓存结构不变**，可用 ASR_SOFT_PIECE_BOUNDARY=0 关闭。
PIECE_SOFT_GAP_MS = 600


def _soft_boundary_enabled() -> bool:
    return os.environ.get("ASR_SOFT_PIECE_BOUNDARY", "1") != "0"


def _soft_piece_cut_indices(text: str, piece_end_offsets, ts: list,
                            gap_ms: float = PIECE_SOFT_GAP_MS) -> set:
    """找出落在片末、且前后字间隙过短（语音未停）的句末标点字符下标。"""
    if not text or not ts or not piece_end_offsets:
        return set()
    n_b = len(text)
    ends = set()
    for x in list(piece_end_offsets)[:-1]:   # 最后一片末尾不在抑制之列
        try:
            p = int(x)
        except (TypeError, ValueError):
            continue
        if 0 < p < n_b:
            ends.add(p)
    if not ends:
        return set()
    eff_cum = [0] * (n_b + 1)
    for k, ch in enumerate(text):
        eff_cum[k + 1] = eff_cum[k] + (0 if ch in PUNCT else 1)
    soft = set()
    for i, ch in enumerate(text):
        p = i + 1
        if ch not in SENT_END or p not in ends:
            continue
        tail = eff_cum[i] - 1
        head = eff_cum[i + 1]
        if tail < 0 or head >= len(ts):
            continue
        gap = ts[head][0] - ts[tail][1]
        if 0 <= gap < gap_ms:
            soft.add(i)
    return soft


def align_sentences(text: str, ts: list, duration_ms=None,
                    piece_end_offsets=None) -> list:
    """把整段文本按句末标点切片，用字级时间戳给每句赋起止时间。

    FunASR 的 timestamp 是逐字的 [[start_ms, end_ms], ...]，只对应非标点字符。
    【v2.21】进入切句前先经 normalize_timestamps 净化，脏时间戳不再让切句
    抛 TypeError 或产出倒挂字幕。
    【v2.22】可选 piece_end_offsets（各片在拼接 text 中的结束偏移）用于抑制
    片末假句号造成的碎句；不传时行为与旧版完全一致。
    """
    if not text:
        return []
    if not ts:
        return [{"text": text.strip(), "start": 0, "end": 0}]
    ts, _ = normalize_timestamps(ts, duration_ms=duration_ms)

    soft = set()
    if piece_end_offsets and _soft_boundary_enabled():
        soft = _soft_piece_cut_indices(text, piece_end_offsets, ts)

    if not soft:
        parts = re.split(r"(?<=[%s])" % re.escape(SENT_END), text)
    else:
        # 遇到软切点标点不在其后断开，把相邻片段并回一句；文字保持原样
        parts, buf = [], []
        for i, ch in enumerate(text):
            buf.append(ch)
            if ch in SENT_END and i not in soft:
                parts.append("".join(buf))
                buf = []
        if buf:
            parts.append("".join(buf))

    out, idx = [], 0
    for p in parts:
        p = p.strip()
        if not p:
            continue
        n = count_effective(p)
        if n == 0:
            continue
        head = min(idx, len(ts) - 1)
        tail = min(idx + n - 1, len(ts) - 1)
        out.append({"text": p, "start": ts[head][0], "end": ts[tail][1]})
        idx += n
    return out


MAX_LINE = 20          # 单行字幕的目标字数，超出就按标点 + 词边界切
# 21–28 字的句子故意不切：宁可单条略超目标值，也不要把一句完整的话劈成两半。
# 所以「MAX_LINE 20」是切分目标，「MAX_CUE_CHARS 28」是不切分的容忍上限。
MAX_CUE_CHARS = 28


_JIEBA = None


def _split_by_word(seg: str, limit: int) -> list:
    """按词边界切分，避免把「冷链药品」切成「冷链药/品」"""
    global _JIEBA
    if _JIEBA is None:
        import jieba
        jieba.setLogLevel(60)
        _JIEBA = jieba

    out, buf = [], ""
    for w in _JIEBA.cut(seg):
        if len(buf) + len(w) > limit and buf:
            out.append(buf)
            buf = w
        else:
            buf += w
    if buf:
        out.append(buf)
    return out


# 弱收尾字：切在这里上一行像没说完（借鉴 OneAsr boundary_rules 的弱收尾代价思想）
_WEAK_TAIL_CHARS = set("的了着但")
_PIECE_ADJUST_ROUNDS = 3      # 最多扫 3 轮收敛，与「多轮稳定重切」上限一致


def _first_word(s: str) -> str:
    """取句首第一个 jieba 词（长度超 4 字时保守取前 2 字，防一次挪太长）。"""
    if not s:
        return ""
    global _JIEBA
    if _JIEBA is None:
        _split_by_word("预热", 2)      # 复用其懒加载初始化
    for w in _JIEBA.cut(s):
        if not w.strip():
            continue
        return w if len(w) <= 4 else w[:2]
    return ""


def _adjust_weak_endings(pieces: list, limit: int) -> list:
    """微调相邻片段边界，避免上一行以「的/了/着/但」收尾。

    只把下一片的首个词挪到上一片末尾：不删字、不加字、不改标点，拼接严格不变；
    挪动后上一片不超 MAX_CUE_CHARS 硬上限、下一片不少于 4 字、且上一片不再以
    弱收尾字结束才接受。
    """
    out = list(pieces)
    for _ in range(_PIECE_ADJUST_ROUNDS):
        changed = False
        for i in range(len(out) - 1):
            a, b = out[i], out[i + 1]
            # 只处理无首尾空白片段，保证挪动后 na + nb 与 a + b 逐字符严格相等
            if not a or not b or a != a.strip() or b != b.strip():
                continue
            if a[-1] not in _WEAK_TAIL_CHARS:
                continue
            w = _first_word(b)
            if not w or not w.strip():
                continue
            na, nb = a + w, b[len(w):]
            if len(na) > MAX_CUE_CHARS or len(na) > limit + 4:
                continue
            if len(nb) < 4 or nb[:1] in "，。、；：！？,.;:!?":
                continue
            if na[-1] in _WEAK_TAIL_CHARS:
                continue
            out[i], out[i + 1] = na, nb
            changed = True
        if not changed:
            break
    return out


def split_cue(text: str, limit: int = MAX_LINE) -> list:
    """把长句切成适合字幕的短行。

    先按标点切，再按词边界切，最后合并过短片段并微调弱收尾边界。
    顿号不切：「出租、出借证照」是一个整体。
    """
    text = text.strip()
    if len(text) <= MAX_CUE_CHARS:
        return [text]

    parts = [p for p in re.split(r"(?<=[，。！？；：])", text) if p]
    pieces = []
    for p in parts:
        if len(p) <= limit:
            pieces.append(p)
        else:
            pieces.extend(_split_by_word(p, limit))

    merged = []
    for x in pieces:
        if merged and len(merged[-1]) + len(x) <= limit:
            merged[-1] += x
        else:
            merged.append(x)
    merged = [m for m in merged if m.strip()] or [text]
    if len(merged) > 1 and os.environ.get("ASR_CUT_AVOID_WEAK_END", "1") != "0":
        merged = _adjust_weak_endings(merged, limit)
    return merged


def cues_with_time(sentences: list) -> list:
    """把句子展开为字幕条目；长句按字数比例分配时间，保证时间轴连续"""
    cues = []
    for s in sentences:
        body, st, et = s["text"], s["start"], s["end"]
        pieces = split_cue(body)
        if len(pieces) == 1:
            cues.append((st, et, body))
            continue
        total = sum(len(p) for p in pieces) or 1
        cur = st
        for p in pieces:
            span = (et - st) * len(p) / total
            cues.append((int(cur), int(cur + span), p))
            cur += span
    return cues


# ─────────────── 【新增 v2.12-p10】逐片实时预览 ───────────────
# 设计约束（用户硬要求）：实时预览里的用词必须和成稿一致——错词校正、
# 简称展开、数字规整、口语删除（含「我们 / 咱们」无条件删）都要在预览阶段生效，
# 不能出现「预览里还是影片、成稿才变饮片」的割裂。
#
# 做法：预览用**独立的 Cleaner 实例**跑同一份词表与同一组开关。
# 不复用最终清理那个实例，因为 Cleaner 内部有跨句计数 `seen_guide` 与
# `last_suggestions`；两边共用会互相影响，等于悄悄改掉成稿。
_LIVE_CLEAN_LOCK = threading.Lock()


def _make_cleaner(itn: bool = True, termfix: bool = True,
                  termfix_auto: bool = True):
    """构造一份清理器（实时预览专用）。规则与最终清理完全同源。"""
    import clean_transcript as ct
    return ct.Cleaner(ct.load_rules(BASE / "rules" / "filler_words.json"),
                      ct.load_corrections(BASE / "terms" / "corrections.txt"),
                      itn=itn, termfix=termfix, termfix_auto=termfix_auto)


def _live_cues(sentences: list) -> list:
    """句子 → 前端可直接渲染的字幕（秒 + 文本），断句与成稿共用一套规则。"""
    out = []
    for st, et, body in cues_with_time(sentences):
        body = str(body or "").strip()
        if not body:
            continue
        out.append({"start": round(st / 1000.0, 3),
                    "end": round(et / 1000.0, 3), "text": body})
    return out


def _cache_payload(text: str, ts: list, sentences: list) -> dict:
    """【新增 v2.14】把一片结果规整成可 JSON 落盘的纯 Python 结构。

    FunASR / Qwen3 偶尔会带 numpy 标量（int64/float32），json.dumps 会直接
    抛 TypeError；缓存写失败不该让识别白跑，所以这里统一转成 int / str。
    只搬「识别原文 + 字级时间戳 + 分句」，不碰任何清理后的文字。
    """
    def pair(x):
        try:
            return [int(x[0]), int(x[1])]
        except (TypeError, ValueError, IndexError):
            return [0, 0]

    # 【修改 v2.21】先分级净化再转 int：旧 pair() 遇坏项直接写 [0,0]，
    # 会在片头制造一堆 0 秒时间戳（正是对齐塌缩的典型诱因）。
    clean_ts, ts_rep = normalize_timestamps(ts)
    out_ts = [pair(x) for x in clean_ts]
    out_sents = []
    for s in (sentences or []):
        if not isinstance(s, dict):
            continue
        try:
            st, et = int(s.get("start") or 0), int(s.get("end") or 0)
            if st < 0 or et < st:
                continue
            out_sents.append({"text": str(s.get("text") or ""),
                              "start": st, "end": et})
        except (TypeError, ValueError):
            continue
    return {"text": str(text or ""), "timestamp": out_ts,
            "sentence_info": out_sents, "sents": out_sents,
            "ts_report": ts_rep}


def _publish_slice(on_slice, i: int, total: int, sentences: list):
    """识别线程里上报一片原始句子；回调出错绝不能影响识别本身。"""
    if on_slice is None or not sentences:
        return
    try:
        on_slice(int(i), int(total), sentences)
    except Exception:
        pass


def _emit_live(on_slice, i: int, total: int, sentences: list, cleaner=None):
    """把一片句子清理后推给上层（服务端 live 缓冲）。

    清理走与成稿相同的词表 / 开关，所以预览里就能看到「饮片」「贮藏」
    「管理者代表」「2026 年」这些按行业语境处理过的写法；被口语规则整条
    删空的字幕直接不展示，和 clean.srt 的取舍一致。
    """
    if on_slice is None:
        return
    try:
        cues = _live_cues(sentences)
        if cleaner is not None:
            kept = []
            for c in cues:
                try:
                    with _LIVE_CLEAN_LOCK:
                        new, _chg, _warn = cleaner.clean(c["text"])
                except Exception:
                    new = c["text"]
                if new.strip("，。、；：？！,.;:?! 　"):
                    kept.append({**c, "text": new})
            cues = kept
        if cues:
            on_slice(int(i), int(total), cues)
    except Exception:
        pass


# ────────────────────────── 识别 ──────────────────────────

def _emit(progress, pct: float, stage: str = ""):
    """【新增 v2.0】进度回调的唯一出口。

    前端靠它画进度条。回调是「锦上添花」，一旦它抛异常绝不能把识别带崩，
    所以这里一律吞掉——进度条不动比任务失败好得多。
    """
    if progress is None:
        return
    try:
        progress(max(0.0, min(100.0, float(pct))), str(stage))
    except Exception:
        pass


def _drop_gpu_model_caches() -> None:
    """【新增 v2.20】GPU 异常后清掉已缓存的 GPU 模型实例。

    不清理的话坏实例会一直占着显存，而且冷却结束后还可能被再次复用、再崩一次；
    CPU 模型实例与正在别处引用的对象不受影响（只从缓存字典里摘掉引用）。
    """
    for cache_dict in (_QWEN3_CACHE, _MODEL_CACHE):
        for key in list(cache_dict.keys()):
            if isinstance(key, tuple) and len(key) > 1 and key[1] != "cpu":
                cache_dict.pop(key, None)


def transcribe(wav: Path, cfg: dict, hotword: str, device: str,
               language: str = "Chinese", log=print, progress=None,
               on_slice=None, cache=None) -> dict:
    """【修改 v2.20】有显卡优先显卡；显卡异常自动回退 CPU 并重跑。

    重跑不会白干：逐片缓存已把成功片落盘，命中的片直接复用，只补失败那一片。
    显式传 "cpu" / "cuda:0" 等具体设备时尊重显式指定，不走自适应。
    GPU 阶段写哨兵（mark_inflight）：驱动把进程带崩时来不及回退，下次启动由
    device_auto 判定并先走 CPU；正常 Python 异常由这里回退并清哨兵。
    """
    actual, _meta = DA.resolve_asr(device, log)
    used = actual
    gpu = actual != "cpu"
    if gpu:
        DA.mark_inflight("asr", actual)
    try:
        item = _transcribe_once(wav, cfg, hotword, actual, language, log,
                                progress, on_slice, cache)
    except Exception as exc:
        if gpu and DA.is_device_error(exc):
            DA.disable("asr", exc, log)
            # 【新增 v2.20】坏 GPU 实例从缓存摘除，避免占显存 / 冷却后复用再崩
            _drop_gpu_model_caches()
            DA.clear_inflight("asr")
            log("显卡不可用，已自动切回 CPU 重新识别（已完成片从断点续传缓存接回）")
            item = _transcribe_once(wav, cfg, hotword, "cpu", language, log,
                                    progress, on_slice, cache)
            used = "cpu"
        else:
            # 非显卡异常（如音频静音、文本为空）：不是驱动崩溃，哨兵清掉
            if gpu:
                DA.clear_inflight("asr")
            raise
    else:
        if gpu:
            DA.clear_inflight("asr")
            DA.note_success("asr")       # 【新增 v2.20】GPU 成功一次，退避计数归零
    item["_device"] = used
    return item


def _transcribe_once(wav: Path, cfg: dict, hotword: str, device: str,
                     language: str = "Chinese", log=print, progress=None,
                     on_slice=None, cache=None) -> dict:
    """【修改 v2.14】新增可选 cache（slice_cache.SliceCache）。

    传 None 时行为与 v2.13 **逐字节一致**；传缓存对象时，每一片识别完落盘，
    重跑命中的片直接复用。命令行 / 老测试不传，零回归。
    """
    t1 = time.time()
    if cfg.get("backend") == "qwen3":
        item = _run_qwen3(wav, cfg, device, language, log, progress, on_slice,
                          cache=cache)
    else:
        _emit(progress, 12, "识别中")
        item = _run_funasr(wav, cfg, hotword, device, log, progress, on_slice,
                           cache=cache)
    item["_cost_s"] = round(time.time() - t1, 1)
    return item


def _run_funasr(wav: Path, cfg: dict, hotword: str, device: str,
                log=print, progress=None, on_slice=None, cache=None) -> dict:
    """【修改 v2.14】整段推理（workers=1）也吃缓存：key 里带 workers，
    与并行分片缓存分开，不会把「整段一片」误当成并行第 0 片。"""
    if cache is not None and FUNASR_WORKERS == 1:
        hit = cache.get(0)
        if hit is not None:
            cache.note(True)
            log("断点续传：整段识别结果命中缓存，跳过模型推理")
            _publish_slice(on_slice, 0, 1,
                           hit.get("sents") or hit.get("sentence_info") or [])
            _emit(progress, 90, "识别完成（续跑）")
            return {"text": hit["text"], "timestamp": hit["timestamp"],
                    "sentence_info": hit.get("sentence_info") or None}

    _emit(progress, 11, "加载识别模型")
    model = get_model(cfg, device)
    gen = dict(batch_size_s=300, disable_pbar=True)
    if cfg.get("hotword") and hotword:
        gen["hotword"] = hotword

    if FUNASR_WORKERS > 1:
        return _run_funasr_parallel(wav, model, gen, log, progress, on_slice,
                                    cache=cache)

    # ASR_FUNASR_WORKERS=1：整段推理，零回归路径。
    # 【新增 v2.4】generate() 是阻塞调用，长课期间进度条会一直停在 12%，
    # 用守护心跳把「已用时长」写进阶段文案；pct 不动，前端不算假 ETA。
    _set_torch_threads(max(4, min(8, os.cpu_count() or 8)))
    gen["input"] = str(wav)
    stop = threading.Event()
    t0 = time.time()

    def beat():
        while not stop.wait(5):
            _emit(progress, 12, f"整段识别中 · 已用 {int(time.time() - t0)} 秒")

    threading.Thread(target=beat, daemon=True, name="funasr-beat").start()
    try:
        res = model.generate(**gen)
    finally:
        stop.set()
    # modified: 空返回原来会 res[0] IndexError，报错信息完全看不出原因
    if isinstance(res, list):
        if not res:
            raise RuntimeError("识别返回空结果：音频可能是静音或过短（不足 1 秒）")
        item = res[0]
    else:
        item = res
    # 【新增 v2.12-p10】整段推理没有中间结果，至少在完成时推一次，
    # 让「实时预览」与其它识别源的交互一致（只差最后一步写入）。
    if isinstance(item, dict):
        # 实测 Paraformer 默认配置不返回 sentence_info，只有字级 timestamp；
        # 这里用与 write_outputs 相同的 align_sentences 兜底，预览断句才与成稿一致。
        sents = item.get("sentence_info")
        if not sents and item.get("timestamp"):
            sents = align_sentences(str(item.get("text") or ""), item["timestamp"])
        if sents:
            _publish_slice(on_slice, 0, 1, sents)
        if cache is not None:
            cache.note(False)
            cache.put(0, _cache_payload(item.get("text"),
                                        item.get("timestamp"), sents))
            cache.mark_complete(1)
    return item


def _run_funasr_parallel(wav: Path, model, gen: dict, log, progress,
                         on_slice=None, cache=None) -> dict:
    """【新增 v2.4】Paraformer 分片并行：低能量处切片、多线程共用一个模型实例。

    为什么不用多实例：实测同一进程创建第 2 个 AutoModel 会原生段错误（exit 139）。
    多线程并发调用同一个实例的 generate() 则安全（基准 2/4 路都跑通）。
    每片独立跑 VAD+标点，时间戳按片偏移拼回，字幕轨仍是「识别原文 + 字级时间戳」，
    没有把任何改写塞进字幕层。代价是切点附近约 1%~3% 的字差异，见模块常量注释。
    """
    import tempfile
    import wave as _wave
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor, as_completed

    pcm = _read_pcm16k(wav)
    parts = _split_pcm(pcm, 16000, FUNASR_CHUNK_SEC,
                       min(30.0, FUNASR_CHUNK_SEC / 6))
    total = len(parts)
    workers = min(FUNASR_WORKERS, total)
    # 2 路各 8 线程 / 4 路各 4–5 线程，与基准一致；核多了只会互相抢。
    # 【修改 v2.7】按实际核数分配，不再写死 16：4 核机器 2 路各 8 线程
    # 会把 4 个核塞进 16 个线程，上下文切换反而更慢。
    _set_torch_threads(max(2, min(8, (os.cpu_count() or 8) // workers)))
    log(f"Paraformer：{len(pcm) / 16000 / 60:.1f} 分钟切 {total} 片，{workers} 路并行")

    def write_part(chunk, path):
        with _wave.open(str(path), "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(16000)
            f.writeframes((np.clip(chunk, -1, 1) * 32767).astype("<i2").tobytes())

    results = [None] * total
    done = [0]
    lock = threading.Lock()

    def one(i, chunk, offset):
        # 【新增 v2.14】断点续传：这一片之前跑完过就直接复用，跳过模型推理。
        # 命中也照常推一次实时预览，续跑时不用等补跑的片出结果才看得到字幕。
        if cache is not None:
            hit = cache.get(i)
            if hit is not None:
                cache.note(True)
                sents = hit.get("sents") or hit.get("sentence_info") or []
                with lock:
                    done[0] += 1
                    _emit(progress, 12 + 78 * done[0] / total,
                          f"续跑 {done[0]}/{total}（命中缓存 {cache.hits} 片）")
                _publish_slice(on_slice, i, total, sents)
                return {"text": hit["text"], "timestamp": hit["timestamp"],
                        "sentence_info": sents}
        off_ms = int(round(offset * 1000))
        with tempfile.TemporaryDirectory(prefix="fasr_") as td:
            p = Path(td) / f"p{i}.wav"
            write_part(chunk, p)
            res = model.generate(input=str(p), **gen)
        d = res[0] if isinstance(res, list) and res else {}
        sents = []
        for s in (d.get("sentence_info") or []):
            s = dict(s)
            s["start"] = int(s.get("start") or 0) + off_ms
            s["end"] = int(s.get("end") or 0) + off_ms
            sents.append(s)
        # 【新增 v2.12-p10】没有 sentence_info 时用字级时间戳分句。
        # 实测 Paraformer 默认配置只返回 timestamp，不补这一步整片都不会推送。
        ts_clean_rel, _ = normalize_timestamps(d.get("timestamp") or [])
        ts_abs = [[a + off_ms, b + off_ms] for a, b in ts_clean_rel]
        if not sents and d.get("timestamp"):
            sents = align_sentences(str(d.get("text") or ""), ts_abs)
        with lock:
            done[0] += 1
            # 每片完成就上报，长课进度条真的会走，不再停在 12%
            _emit(progress, 12 + 78 * done[0] / total, f"识别 {done[0]}/{total}")
        # 【新增 v2.12-p10】这一片识别完就推给实时预览（时间戳已是绝对毫秒）
        _publish_slice(on_slice, i, total, sents)
        payload = _cache_payload(d.get("text"), ts_abs, sents)
        # 【新增 v2.14】逐片原子落盘：进程被强杀也只丢「正在跑的那一小片」。
        if cache is not None:
            cache.note(False)
            cache.put(i, payload)
        return {"text": payload["text"], "timestamp": payload["timestamp"],
                "sentence_info": sents}

    with ThreadPoolExecutor(max_workers=workers,
                            thread_name_prefix="funasr") as ex:
        futs = {ex.submit(one, i, c, o): i for i, (c, o) in enumerate(parts)}
        for f in as_completed(futs):
            results[futs[f]] = f.result()      # 异常在这里抛出，别静默吞掉

    # 【新增 v2.14】全部片齐了才写完成标记；中途中断的缓存即使片数够了也不算完成
    if cache is not None:
        cache.mark_complete(total)
    _emit(progress, 90, "识别完成")
    return {
        "text": "".join(r["text"] for r in results),
        "timestamp": [x for r in results for x in r["timestamp"]],
        "sentence_info": [s for r in results for s in r["sentence_info"]] or None,
    }


_QWEN3_CACHE = {}

# 【新增 v1.9】长音频必须自己切片、逐片推理。
# 事故现场：79 分钟课程整段交给 model.transcribe()，库内部按 180s 切成 27 片后
# 「整批」送进前向，单次 logits 就几十 GB，进程直接段错误（exit 139）消失，
# Python 侧一个异常都拿不到——任务状态永远停在 running。
# 另一个坑：库默认 max_new_tokens=512，170s 的中文片段约 700 字，会被静默截断。
# 窗口还要夹在安全区间：库的切片会在「目标切点 ±search_expand」里找最低能量处下刀，
# 窗口小于 2×search_expand 时切点会落回起点附近，每轮只推进 1 个采样点（实测把
# 12s 全静音音频切成十几万片、内存涨到被系统杀掉），所以窗口下限设 30s、
# 搜索半径压到窗口的 1/6。
QWEN3_WINDOW_SEC = min(175.0, max(30.0, float(os.environ.get("ASR_QWEN3_WINDOW") or 170)))
QWEN3_EXPAND_SEC = min(5.0, QWEN3_WINDOW_SEC / 6.0)
QWEN3_MAX_NEW_TOKENS = int(os.environ.get("ASR_QWEN3_MAXTOK") or 2048)

# 【新增 v2.1】分片并行度。基准实测（20 核 / 240 秒真实课程，两片 120s）：
#   顺序、torch 20 线程  125s，整机 CPU 100%；
#   顺序、torch 10 线程  134s（更慢，说明减线程没用）；
#   两片并行、各 8 线程  99s（1.26×），内存 7.8GB → 9.5GB（模型权重共享）。
# 所以「CPU 还有余量」的真相是：单步自回归解码喂不满核心，多片并行才能榨出吞吐。
# 并发每 +1 约多 2~6GB 内存，默认 2 是 63GB 机器上的稳妥值；内存紧张设 1。
QWEN3_WORKERS = min(4, max(1, int(os.environ.get("ASR_QWEN3_WORKERS") or 2)))

# 【新增 v2.4】Paraformer 分片并行。基准实测（20 核 / 300 秒真实课程，单模型实例）：
#   单路 4 线程 17.5s ｜ 单路 20 线程 16.5s（只快 6%，把核塞满没用）
#   2 路并行 8.7s（2.01×，文本一致率 98.9%）
#   4 路并行 6.2s（2.82×，文本一致率 96.8%）
# 同进程创建多个 AutoModel 实例会原生段错误（exit 139），所以只用一个实例
# + 多线程并发调用 generate()；片在低能量处切，时间戳按片偏移拼回。
# 代价：切点附近有约 1%~3% 的字差异；追求逐字精确设 ASR_FUNASR_WORKERS=1
# 即可回到「整段推理」的零回归路径。
#
# 【修改 v2.7】默认并行度由固定 2 改为按本机核数/内存自适应，上限 4。
# 2026-11-09 复测（600 秒真实课程切 4 片，20 核 Ultra 7 265K / 63GB）：
#   2 路各 8 线程 26.4s / CPU 75%
#   3 路各 5 线程 22.9s / CPU 74%（1.15×）
#   4 路各 4 线程 16.9s / CPU 92%（1.56×，文本逐字一致）
# 固定 2 路会空着 4 个核，79 分钟课白等一倍时间，故按机器能力取 4。
# 内存按每路约 4GB 估算，内存小或想完全复刻旧行为时设 ASR_FUNASR_WORKERS=2。
def _default_funasr_workers() -> int:
    try:
        cores = os.cpu_count() or 4
        try:
            import psutil
            ram_gb = psutil.virtual_memory().total / 1073741824
        except Exception:
            ram_gb = 16.0
        return max(1, min(4, cores // 4, int(ram_gb // 4)))
    except Exception:
        return 2


FUNASR_WORKERS = min(4, max(1, int(os.environ.get("ASR_FUNASR_WORKERS")
                                   or _default_funasr_workers())))
FUNASR_CHUNK_SEC = min(1800.0, max(120.0,
                                  float(os.environ.get("ASR_FUNASR_CHUNK") or 600)))
QWEN3_THREADS = max(4, min(8, (os.cpu_count() or 8) // 2))


def _set_torch_threads(n: int) -> None:
    """【新增 v2.7】统一设置 torch 线程数。

    原来是「谁先跑谁设置、跑完不还原」：Paraformer 4 路把线程压到 4 之后，
    再跑单路 Qwen3 就只有 4 个线程（实测单路 20 线程 125s / 10 线程 134s，
    压到 4 线程更慢），表现为「换了个模型突然变慢」。
    每个识别入口现在都显式设一次，互不污染。
    """
    try:
        import torch
        torch.set_num_threads(max(1, int(n)))
    except Exception:
        pass


def _resolve_ms_dir(model_id: str) -> str:
    """把 ModelScope 模型 ID 解析成本地目录；已缓存则秒回，不重复下载"""
    try:
        from modelscope import snapshot_download
        return snapshot_download(model_id, cache_dir=str(MODEL_ROOT / "modelscope"))
    except Exception:
        return model_id


def _read_pcm16k(wav: Path):
    """【新增 v2.7】读 16kHz / 单声道 / 16bit wav 为 float32 PCM。

    调用前 run_pipeline 已经过 ensure_wav，格式是保证的；这里再校验一次，
    宁可明确报错，也不要把 24bit 当 16bit 读成噪声。
    """
    import wave as _wave
    import numpy as np
    with _wave.open(str(wav), "rb") as f:
        if (f.getframerate() != 16000 or f.getnchannels() != 1
                or f.getsampwidth() != 2):
            raise RuntimeError(
                f"音频格式不支持：{wav.name}（需 16kHz 单声道 16bit）")
        raw = f.readframes(f.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype("float32") / 32768.0


def _split_pcm(pcm, sr: int = 16000, max_chunk_sec: float = 170.0,
               search_expand_sec: float = 5.0) -> list:
    """【新增 v2.7】在低能量处把 PCM 切片，返回 [(片段, 起始秒), ...]。

    替代 `qwen_asr.inference.utils.split_audio_into_chunks`：
      ① Paraformer 分片并行不再隐式依赖通义 qwen_asr 包——只装 funasr
         的机器以前一开默认并行就 ImportError，属于隐藏依赖；
      ② 能量包络改成按 20ms 分帧取均值，79 分钟音频 0.1 秒级算完；
         旧实现整段 convolve（窗长 320）要几十秒。
    切点仍取目标位置 ±search_expand 范围内的最低能量帧，避免把一句话劈开。
    """
    import numpy as np

    total = len(pcm)
    max_len = max(1, int(max_chunk_sec * sr))
    if total <= max_len:
        return [(pcm, 0.0)]

    frame = max(1, int(sr * 0.02))            # 20ms 一帧
    n = total // frame
    env = (np.abs(pcm[:n * frame]).reshape(n, frame).mean(axis=1)
           if n else np.zeros(1, dtype="float32"))
    guard = max(1, int(1.0 * sr))             # 每片至少 1 秒，防切点不前进

    parts, start = [], 0
    while total - start > max_len:
        target = start + max_len
        lo = max(start + guard, target - int(search_expand_sec * sr))
        hi = min(total - guard, target + int(search_expand_sec * sr))
        if hi <= lo:
            cut = target
        else:
            a, b = lo // frame, max(lo // frame + 1, hi // frame)
            cut = int((a + int(np.argmin(env[a:b]))) * frame)
        cut = max(cut, start + guard)
        parts.append((pcm[start:cut], start / sr))
        start = cut
    parts.append((pcm[start:], start / sr))
    return parts


def _run_qwen3(wav: Path, cfg: dict, device: str, language: str, log, progress=None,
               on_slice=None, cache=None) -> dict:
    """Qwen3-ASR：LLM 架构精度高，字级时间戳由强制对齐模型给出。

    【修改 v2.14】新增可选 cache：逐片落盘 + 命中复用；未传时行为与 v2.13 一致。
    """
    import torch
    from qwen_asr import Qwen3ASRModel

    _quiet_third_party()

    # 【修改 v1.9】原来把整段音频一次性交给库：model.transcribe(audio=str(wav))。
    # 现在按低能量边界切成 QWEN3_WINDOW_SEC 的片，逐片识别后拼回，内存恒定在单片水平。
    # 【修改 v2.7】切片与读盘改用本模块实现，见 _read_pcm16k / _split_pcm。
    # 【修改 v2.14】切片提前到加载模型之前：全部片命中缓存时连权重都不用读，
    # 断在「写 SRT」之后重试可以秒级完成，不用再等几十秒加载模型。
    pcm = _read_pcm16k(wav)
    parts = _split_pcm(pcm, 16000, QWEN3_WINDOW_SEC, QWEN3_EXPAND_SEC)
    total = len(parts)
    cached_all = bool(cache is not None and
                      all(cache.get(i) is not None for i in range(total)))

    model = None
    if cached_all:
        log(f"断点续传：{total} 片全部命中缓存，跳过模型加载")
    else:
        # 【修改 v2.20】缓存键带上实际设备：GPU 实例异常后回退 CPU 时，
        # 绝不能再拿到同一个坏实例。
        model = _QWEN3_CACHE.get((cfg["model"], device))
        if model is None:
            log(f"加载 {cfg['model']}（本地缓存优先）")
            t0 = time.time()
            asr_dir = _resolve_ms_dir(cfg["model"])
            aligner_dir = _resolve_ms_dir(cfg["aligner"]) if cfg.get("aligner") else None
            dtype = getattr(torch, cfg.get("dtype", "float32"))
            model = Qwen3ASRModel.from_pretrained(
                asr_dir,
                dtype=dtype,
                device_map=device,
                forced_aligner=aligner_dir,
                forced_aligner_kwargs=dict(dtype=dtype, device_map=device),
                # modified(v1.9): 库默认批大小 32，长音频会整批前向吃爆内存；
                # 同时 max_new_tokens 默认 512，170s 的片段约 700 字会被截断。
                max_inference_batch_size=1,
                max_new_tokens=QWEN3_MAX_NEW_TOKENS,
            )
            _QWEN3_CACHE[(cfg["model"], device)] = model
            log(f"模型就绪，耗时 {time.time() - t0:.1f}s")

    lang = None if language in (None, "", "auto") else language
    workers = QWEN3_WORKERS if total > 1 else 1
    # 【修复 v2.7】单路也要显式设线程：否则会被上一次 Paraformer 并行
    # 压到 4 线程，单路 Qwen3 白白慢一截。
    _set_torch_threads(QWEN3_THREADS if workers > 1 else (os.cpu_count() or 8))
    log(f"音频 {len(pcm) / 16000 / 60:.1f} 分钟，切 {total} 片"
        + (f"，{workers} 路并行识别" if workers > 1 else "逐片识别"))

    def one(i, chunk, offset):
        """识别一片，返回（片号、片结果）。失败重试一次。

        【修改 v2.14】片结果由 (text, stamps) 改成纯数据 dict，缓存与实时
        预览共用同一份字级时间戳；未传缓存时拼装结果逐字节不变。
        """
        # 断点续传：命中就跳过推理，但仍推一次预览，续跑时字幕立刻接回。
        if cache is not None:
            hit = cache.get(i)
            if hit is not None:
                cache.note(True)
                _publish_slice(on_slice, i, total, hit.get("sents") or [])
                return i, {"text": hit["text"], "timestamp": hit["timestamp"]}
        if model is None:
            raise RuntimeError("缓存片在续跑期间失效，请清缓存后重新排队")
        r = None
        for attempt in (1, 2):
            try:
                res = model.transcribe(audio=(chunk, 16000), language=lang,
                                       return_time_stamps=True)
                r = res[0] if res else None
                break
            except Exception as exc:
                # 单片失败不拖垮整段：先重试一次，仍失败才带位置报错，
                # 免得 70 分钟的活干到第 20 片白跑一场还看不出卡在哪。
                if attempt == 2:
                    raise RuntimeError(
                        f"第 {i + 1}/{total} 片（{offset / 60:.1f} 分钟处）识别失败：{exc}"
                    ) from exc
                log(f"第 {i} 片出错，重试一次：{exc}")
        text = ((getattr(r, "text", "") or "") if r else "").strip()
        stamps = (getattr(r, "time_stamps", None) or []) if r else []
        off_ms = int(round(offset * 1000))
        # 【修改 v2.21】先在「片内相对时间」上按本片真实时长做越界分级：
        # 模型幻觉出远超片长的结束时间（如 170s 的片给出 999s 的字戳）会在
        # 加 off_ms 后污染整课时间轴，这里先降级补齐再加片偏移，并记日志。
        dur_ms = int(round(len(chunk) / 16000 * 1000))
        ts_rel, ts_rep = normalize_timestamps(
            [[t.start_time * 1000, t.end_time * 1000] for t in stamps],
            duration_ms=dur_ms)
        ts_ms = [[a + off_ms, b + off_ms] for a, b in ts_rel]
        if ts_rep["alignment_error"]:
            log(f"第 {i + 1}/{total} 片时间戳分级处理：{ts_rep['alignment_error']}")
        # 【新增 v2.12-p10】用本片的字级时间戳就地分句，推给实时预览。
        # 与最终 write_outputs 的唯一差别在切片边界（整段拼接可能跨片合并句子），
        # 预览先给更细的粒度，完成后由成稿统一替换。
        sents = (align_sentences(text, ts_ms)
                 if text and stamps and (on_slice is not None or cache is not None)
                 else [])
        if sents and on_slice is not None:
            _publish_slice(on_slice, i, total, sents)
        payload = _cache_payload(text, ts_ms, sents)
        if cache is not None:
            cache.note(False)
            cache.put(i, payload)
        return i, {"text": payload["text"], "timestamp": payload["timestamp"]}

    results = [None] * total
    _emit(progress, 12, f"识别 0/{total}")
    if workers > 1:
        import threading
        from concurrent.futures import ThreadPoolExecutor, as_completed
        lock, done = threading.Lock(), [0]
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="qwen3") as ex:
            futs = [ex.submit(one, i, ch, off)
                    for i, (ch, off) in enumerate(parts)]
            for f in as_completed(futs):
                i, data = f.result()      # 有异常就在这里抛，带片号
                results[i] = data
                with lock:
                    done[0] += 1
                    _emit(progress, 12 + 78 * done[0] / total, f"识别 {done[0]}/{total}")
                log(f"识别 {i + 1}/{total}：{len(data['text'])} 字")
    else:
        for i, (chunk, offset) in enumerate(parts):
            _emit(progress, 12 + 78 * i / total, f"识别 {i + 1}/{total}")
            _, data = one(i, chunk, offset)
            results[i] = data
            log(f"识别 {i + 1}/{total}（{offset / 60:.1f} 分钟）：{len(data['text'])} 字")
            _emit(progress, 12 + 78 * (i + 1) / total, f"识别 {i + 1}/{total}")

    # 按片号顺序拼回，绝不按完成顺序——否则字幕时间轴会整段错乱
    texts, ts, silent = [], [], 0
    for i, data in enumerate(results):
        if not data["text"]:
            silent += 1
        texts.append(data["text"])
        ts.extend(data["timestamp"])
    if cache is not None:
        cache.mark_complete(total)
    _emit(progress, 90, "识别完成")

    full = "".join(texts).strip()
    if not full:
        raise RuntimeError("识别返回空结果：音频可能是静音或过短")
    # 各片结束位置（相对 full 的字符偏移），仅用于合并层抑制片末假句号，
    # 不写入片缓存、不改变缓存键与字幕文字。
    piece_ends, _acc = [], 0
    for t in texts:
        _acc += len(t)
        piece_ends.append(_acc)
    tail = f"，其中 {silent} 片静音" if silent else ""
    log(f"转写 {len(full)} 字，对齐 {len(ts)} 个字{tail}")
    return {"text": full, "timestamp": ts, "piece_end_offsets": piece_ends}



_MODEL_CACHE = {}


def _quiet_third_party() -> None:
    """【新增 v2.7】压掉 FunASR / ModelScope 的 INFO 噪声。

    实测每切一片就把整张热词表（300 多条）以 INFO 打到 stdout 一次，
    79 分钟课要刷几十屏；这些日志不进任务日志，只污染控制台，
    还会让「看起来卡住了」更难判断。WARNING 级别保留真正的告警。
    """
    try:
        import logging
        # FunASR / ModelScope 用 root logger 打 INFO；只设具名 logger 压不住，
        # 实测每片仍会把 300 多条热词整表刷到 stderr（79 分钟课 5MB 日志）。
        # 本项目的运行日志一律走 print / 任务日志，压 root 到 WARNING 不影响排障。
        logging.getLogger().setLevel(logging.WARNING)
        for name in ("funasr", "modelscope", "qwen_asr"):
            logging.getLogger(name).setLevel(logging.WARNING)
    except Exception:
        pass


def get_model(cfg: dict, device: str):
    """模型只加载一次，批处理时省下每个文件 30 秒的加载时间"""
    from funasr import AutoModel

    _quiet_third_party()
    key = (cfg["model"], device)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    kwargs = dict(model=cfg["model"], vad_model=cfg["vad"],
                  device=device, disable_update=True, log_level="ERROR")
    if cfg.get("punc"):
        kwargs["punc_model"] = cfg["punc"]

    print(f"  加载模型 {cfg['model']}（首次运行需从 ModelScope 下载）")
    t0 = time.time()
    model = AutoModel(**kwargs)
    print(f"  模型就绪，耗时 {time.time() - t0:.1f}s")
    _MODEL_CACHE[key] = model
    return model


# ────────────────────────── 输出 ──────────────────────────

def write_outputs(item: dict, stem: str, outdir: Path, meta: dict) -> dict:
    text = (item.get("text") or "").strip()

    # 【新增 v2.21】字级时间戳统一先分级净化（结构损坏 / 倒挂 / 倒退 / 越界），
    # 坏戳不再直接流进 sentence_info、SRT 或供文稿对齐复用的 json。
    dur_ms = meta.get("duration_ms")
    clean_ts, ts_report = normalize_timestamps(
        item.get("timestamp") or [], duration_ms=dur_ms)
    # 优先用 sentence_info（挂了说话人分离时才有）；仅当其时间戳全部合法时采用，
    # 只要有一句坏时间戳就整体回退到净化后的字级时间戳分句，既不丢句也不倒挂。
    sents = item.get("sentence_info")
    use_sents = False
    if sents:
        use_sents = True
        for s in sents:
            try:
                st, et = _ts_num(s.get("start")), _ts_num(s.get("end"))
                if st < 0 or et < st:
                    use_sents = False
                    break
            except (TypeError, ValueError, OverflowError):
                use_sents = False
                break
    if use_sents:
        sentences = [{"text": (s.get("text") or "").strip(),
                      "start": int(s.get("start", 0)),
                      "end": int(s.get("end", 0))} for s in sents]
    else:
        sentences = align_sentences(
            text, clean_ts, duration_ms=dur_ms,
            piece_end_offsets=item.get("piece_end_offsets"))
    if not sentences:
        sentences = [{"text": text, "start": 0, "end": 0}]
    if not use_sents and sents and ts_report.get("alignment_error"):
        ts_report["alignment_error"] += "；sentence_info 含非法时间，已按字级时间重排"
    meta = dict(meta or {})
    if ts_report.get("alignment_error"):
        # 借鉴 chosenecho：保留 text，另写 alignment_error 供界面/排查定位
        meta["alignment_error"] = ts_report["alignment_error"]

    raw_txt = outdir / f"{stem}.raw.txt"
    _atomic_write(raw_txt, "\n".join(s["text"] for s in sentences))

    cues = cues_with_time(sentences)
    srt_lines = []
    for i, (st, et, body) in enumerate(cues, 1):
        srt_lines.append(f"{i}\n{fmt_ts(st)} --> {fmt_ts(et)}\n{body}\n")
    raw_srt = outdir / f"{stem}.raw.srt"
    _atomic_write(raw_srt, "\n".join(srt_lines))

    # modified: 落盘字级时间戳，文稿对齐（align.py）直接复用，不必重跑模型
    payload = {"meta": meta, "text": text, "sentences": sentences,
               "timestamps": clean_ts, "timestamp_report": ts_report}
    if item.get("piece_end_offsets"):
        payload["piece_end_offsets"] = item["piece_end_offsets"]
    # modified(v1.2): 原子写。这个 json 同时是 unique_stem 去重和文稿对齐的
    # 依据，半截文件会让两者悄悄退化（误覆盖旧产物 / 对齐报「没时间戳」）。
    # 【修复 v2.23】临时名改 uuid（旧固定 .json.tmp 并发会互相覆盖）。
    meta_path = outdir / f"{stem}.json"
    _atomic_write(meta_path, json.dumps(payload, ensure_ascii=False, indent=2))

    return {"cues": len(cues), "chars": len(text),
            "srt": raw_srt, "txt": raw_txt, "json": outdir / f"{stem}.json",
            "timestamp_report": ts_report}


# ────────────────────────── 主流程 ──────────────────────────

def run_pipeline(src: Path, model_key: str = "paraformer", do_clean: bool = True,
                 outdir=None, device: str = "auto", hotword_file=None,
                 language: str = "Chinese", log=print,
                 provider_key: str = None, use_script_track: bool = False,
                 itn: bool = True, termfix: bool = True,
                 termfix_auto: bool = True, progress=None,
                 on_slice=None, resume: bool = True) -> dict:
    """完整流程，命令行与图形界面共用。返回结构化结果。

    【修改 v1.3】新增 provider_key / use_script_track 两个可选参数，默认 None/False
    时行为与 v1.2 **完全一致**（仍走本地 MODELS 识别 + 原有口语清理）。
    【新增 v1.3】provider_key 指定云端源时走 asr_providers 抽象层，识别结果拆成
    双轨：字幕轨仍是原文+时间戳（SRT/VTT/对齐不变），整理稿另存 script.txt，
    **不参与字幕**，避免时间轴被改写打断（align.py:159）。
    """
    outdir = Path(outdir) if outdir else (BASE / "out")
    outdir.mkdir(parents=True, exist_ok=True)
    cfg = MODELS[model_key]

    hotword = load_hotwords(Path(hotword_file) if hotword_file else HOTWORD_FILE)
    if hotword and cfg.get("hotword"):
        log(f"热词表：{len(hotword.split()) // 2} 条")
    elif hotword and not cfg.get("hotword"):
        log(f"提示：{model_key} 不支持热词偏置，术语改由错词校正表兜底")

    log(f"处理：{src.name}")
    stem = unique_stem(src, outdir)          # modified: 同名文件不再互相覆盖
    _emit(progress, 4, "抽取音频")
    wav = ensure_wav(src, outdir, stem)
    _emit(progress, 10, "音频就绪")
    t0 = time.time()

    # 【新增 v1.3】provider 分支。默认（provider_key 为空或本地）保持原调用，
    # 一行都不改；云端才引入 asr_providers，本地用户零回归。
    import asr_providers as P               # 【新增 v1.3】
    # 【新增 v1.3】未显式指定时按环境变量选源，但云端没配密钥则自动回落本地，
    # 避免「开了开关却没凭据」让日常转写全线失败；显式指定云端则明确报错。
    prov = (P.preferred_from_env() if provider_key is None
            else P.get_provider(provider_key))
    # 【新增 v2.12-p10】实时预览：独立 Cleaner（同词表 / 同开关）逐片清理。
    # 最终清理仍用它自己的实例，两条链路互不影响，成稿与以前逐字节一致。
    live_cleaner = None
    live_cb = None
    if on_slice is not None:
        if do_clean and prov.kind != "cloud":
            live_cleaner = _make_cleaner(itn, termfix, termfix_auto)

        def live_cb(i, total, sents):
            _emit_live(on_slice, i, total, sents, live_cleaner)

    # 【新增 v2.14】分段断点续传：本地识别才分片，云端源本来就是一次调用。
    # key 里带源文件身份 / 模型 / 语言 / 切片参数 / 热词 / 并行度，任何一项
    # 变了就另起一份缓存，不会把两节课或两种参数的片拼在一起。
    # 命令行不想要缓存时显式传 resume=False，行为回到 v2.13。
    cache, resume_info = None, None
    if resume and prov.kind != "cloud":
        import slice_cache as SC
        if cfg.get("backend") == "qwen3":
            chunk_sec, expand_sec = QWEN3_WINDOW_SEC, QWEN3_EXPAND_SEC
            workers_tag = f"qwen3-w{QWEN3_WORKERS}"
        else:
            chunk_sec, expand_sec = FUNASR_CHUNK_SEC, min(30.0, FUNASR_CHUNK_SEC / 6)
            workers_tag = f"funasr-w{FUNASR_WORKERS}"
        key = SC.fingerprint(src, model_key, language, chunk_sec, expand_sec,
                             hotword if cfg.get("hotword") else "", workers_tag)
        cache = SC.SliceCache(SC.ROOT, key, meta={
            "source": src.name, "model": model_key, "language": language,
            "chunk_sec": chunk_sec, "expand_sec": expand_sec,
            "backend": workers_tag, "itn": itn, "termfix": termfix,
        })
        n = cache.done()
        if n:
            log(f"断点续传：已有 {n} 片缓存，命中的片直接跳过识别")
        resume_info = cache.stats()

    tracks = None
    if prov.kind == "cloud":
        log(f"识别源：{prov.name}（云端）")
        _emit(progress, 15, f"云端识别（{prov.name}）")
        tracks = prov.transcribe(wav, language=language,
                                 hotwords=None, log=log)
        item = {"text": tracks.subtitle_text,
                "timestamp": tracks.timestamps,
                "sentence_info": tracks.sentences or None}
        # 【新增 v1.3】云端自带整理稿时，本地 101 词清理默认降级为兜底，
        # 否则「云端顺滑 + 本地再删一遍」会双重改写。用户仍可显式勾选。
        if tracks.has_script and use_script_track:
            do_clean = False
            log("云端已提供整理稿，跳过本地口语清理（避免双重改写）")
        _emit(progress, 88, "云端识别完成")
    else:
        item = transcribe(wav, cfg, hotword, device, language, log, progress,
                          on_slice=live_cb, cache=cache)
    dur = time.time() - t0

    meta = {
        "source": str(src),
        "model": cfg["model"],
        # 【修改 v2.20】记录实际生效设备（auto 可能在显卡异常后回退为 cpu）
        "device": item.get("_device") or device,
        "elapsed_s": item.get("_cost_s", round(dur, 1)),
        "hotwords": len(hotword.split()) // 2 if hotword else 0,
        "provider": prov.id,                 # 【新增 v1.3】
    }
    # 【新增 v2.21】记录音频真实时长（毫秒），供时间戳越界分级使用
    try:
        import wave as _w
        with _w.open(str(wav), "rb") as _wf:
            if _wf.getframerate() > 0:
                meta["duration_ms"] = int(round(
                    _wf.getnframes() * 1000.0 / _wf.getframerate()))
    except Exception:
        pass
    _emit(progress, 92, "写入字幕")
    out = write_outputs(item, stem, outdir, meta)
    if (out.get("timestamp_report") or {}).get("alignment_error"):
        log("时间戳分级提示：" + out["timestamp_report"]["alignment_error"]
            + "（字幕文字未删改）")

    # 【新增 v1.3】双轨产物落盘。本地源也写一份（讲稿轨为空），前端逻辑统一。
    if tracks is None:
        payload = json.loads((outdir / f"{stem}.json").read_text(encoding="utf-8"))
        tracks = P.Tracks(
            provider=prov.id,
            subtitle_text=payload.get("text") or "",
            timestamps=payload.get("timestamps") or [],
            sentences=payload.get("sentences") or [],
            script_text="", script_source="",
            notes=["本地识别，未启用云端整理稿"],
        )
    tracks_path = outdir / f"{stem}.tracks.json"
    _atomic_write(tracks_path, tracks.to_json())

    # 【新增 v1.3】讲稿轨单独成文，供七遍改稿直接取用；没有整理稿时不生成。
    script_txt = outdir / f"{stem}.script.txt"
    if tracks.has_script:
        _atomic_write(script_txt, tracks.script_text)
        log(f"整理稿已另存：{script_txt.name}（不影响字幕时间轴）")
    log(f"✓ {out['cues']} 条字幕 / {out['chars']} 字，识别耗时 {meta['elapsed_s']}s")

    result = {
        "stem": stem,
        "cues": out["cues"],
        "chars": out["chars"],
        "elapsed": meta["elapsed_s"],
        "srt_path": out["srt"],
        "txt_path": out["txt"],
        "json_path": out["json"],
        "raw_srt_text": out["srt"].read_text(encoding="utf-8"),
        "doc_text": out["txt"].read_text(encoding="utf-8"),
        "clean_srt_path": None,
        "clean_txt_path": None,
        "report_path": None,
        "clean_srt_text": "",
        "clean_doc_text": "",
        "report_text": "",
        # 【新增 v1.3】双轨字段；本地源时 script_text 为空、has_script False，
        # 前端按钮据此禁用，界面与 v1.2 一致。
        "provider": prov.id,
        "script_text": tracks.script_text,
        "has_script": tracks.has_script,
        "script_source": tracks.script_source,
        "tracks_path": tracks_path,
        "script_txt_path": script_txt if tracks.has_script else None,
    }

    if do_clean:
        _emit(progress, 95, "口语清理")
        import clean_transcript as ct
        cleaner = ct.Cleaner(ct.load_rules(BASE / "rules" / "filler_words.json"),
                             ct.load_corrections(BASE / "terms" / "corrections.txt"),
                             itn=itn,            # 【新增 v1.4】受限数字规整
                             termfix=termfix,     # 【新增 v1.5】简称膨胀 + 漏字补全
                             termfix_auto=termfix_auto)

        # 文档走句子级（不按字幕断行，读起来是完整句子）
        doc, rows = [], []
        # 【新增 v2.17】热词回声守卫：热词在无语音片段会被当成内容吐出来
        # （Voxt 真实事故）。讲稿轨整行剔除，字幕轨一个字都不动。
        echo_words, echo_dropped = [], []
        try:
            for line in HOTWORD_FILE.read_text(encoding="utf-8-sig").splitlines():
                s = line.strip()
                if s and not s.startswith("#"):
                    w = s.split("|", 1)[0].strip()
                    if w:
                        echo_words.append(w)
        except OSError:
            pass
        for ln in out["txt"].read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            hits = ct.hotword_echo(ln, echo_words)
            if hits:
                echo_dropped.append({"text": ln[:80], "hits": hits})
                rows.append((ln, "", [("热词回声", "整行剔除", 1)],
                             ["讲稿轨删除，字幕轨保留"]))
                continue
            new, changes, warns = cleaner.clean(ln)
            if new.strip():
                doc.append(new)
            if changes or warns:
                rows.append((ln, new, changes, warns))
        if echo_dropped:
            log(f"热词回声：讲稿轨剔除 {len(echo_dropped)} 行（字幕轨保留原文）")
        clean_txt = outdir / f"{stem}.clean.txt"
        _atomic_write(clean_txt, "\n".join(doc))

        # 字幕走 cue 级
        cues_in = ct.parse_srt(out["srt"].read_text(encoding="utf-8"))
        kept, cue_changes = [], []      # 【新增 v1.6】逐条变更，供界面做 diff 预览
        for c in cues_in:
            orig = " ".join(c["lines"])
            new, chg, _ = cleaner.clean(orig)
            if new.strip("，。、；：？！,.;:?! "):
                kept.append({"idx": c["idx"], "time": c["time"], "lines": [new]})
                if chg:
                    cue_changes.append({
                        "idx": c["idx"], "before": orig, "after": new,
                        "changes": [f"{a}·{b}" for a, b, _ in chg],
                    })
        clean_srt = outdir / f"{stem}.clean.srt"
        _atomic_write(clean_srt, ct.build_srt(kept))

        # 【新增 v2.15】空字幕门禁：拿清理前的 cues 重建应有行，逐行对账。
        # 以前被删空的行在 kept 里静默消失，屏幕上少一句却没有任何提示。
        before = [{"idx": c["idx"], "text": " ".join(c["lines"])} for c in cues_in]
        after = [{"idx": k["idx"], "text": " ".join(k["lines"])} for k in kept]
        gate = ct.gate_empty(before, after)
        if gate["verdict"] != "clean":
            log(f"清理对账：{gate['verdict']}，{len(gate['dropped'])} 行原文有内容却被删空")

        rep = [f"# 清洗报告 · {src.name}", "",
               f"- 原始字数：{out['chars']}",
               f"- 清洗后字数：{sum(len(x) for x in doc)}",
               f"- 改动句子：{len(rows)}", "",
               "## 空字幕对账", "",
               "- 结论：" + {"clean": "正常", "loss": "有零星误删",
                              "drift": "疑似版本漂移（只报告）",
                              "broken": "大面积删空（先查配置）"}[gate["verdict"]],
               f"- 原文只有语气词、删得对：{gate['expected']} 行",
               f"- 原文有内容却被删空：{len(gate['dropped'])} 行"]
        for d in gate["dropped"][:30]:
            rep.append(f"  - 第 {d['idx']} 条：{str(d['before']).replace('|', chr(92) + '|')}")
        # 【新增 v2.17】热词回声：讲稿轨剔除了哪些行
        if echo_dropped:
            rep += ["", "## 热词回声（讲稿轨已剔除，字幕轨保留）", "",
                    "| 命中热词 | 原文 |", "|---|---|"]
            for e in echo_dropped[:50]:
                rep.append(f"| {'、'.join(e['hits'])} | "
                           f"{e['text'].replace('|', chr(92) + '|')} |")
        rep += ["", "## 逐条变更", "",
               "| 原文 | 清洗后 | 变更 | 告警 |", "|---|---|---|---|"]
        for orig, new, changes, warns in rows:
            c = "；".join(f"{a[0]}:{a[1]}" for a in changes) or "—"
            w = "；".join(warns)
            esc = lambda s: str(s).replace("|", "\\|")
            rep.append(f"| {esc(orig)} | {esc(new)} | {esc(c)} | {esc(w)} |")
        report = outdir / f"{stem}.clean.report.md"
        _atomic_write(report, "\n".join(rep))

        result.update({
            "clean_srt_path": clean_srt, "clean_txt_path": clean_txt,
            "report_path": report,
            "clean_srt_text": clean_srt.read_text(encoding="utf-8"),
            "clean_doc_text": "\n".join(doc),
            "report_text": "\n".join(rep),
            # 【新增 v1.6】逐条变更（原文 / 清理后 / 变更类型），界面据此做 diff 预览
            "cue_changes": cue_changes,
            # 【新增 v2.15】空字幕对账结论
            "gate": gate,
            # 【新增 v2.17】热词回声：讲稿轨剔除的行（字幕轨未动）
            "echo_dropped": echo_dropped,
        })
        log(f"口语清理完成：{len(cues_in)}→{len(kept)} 条")

    # 【新增 v2.14】把本轮命中/补跑片数带回界面，续跑不再是「悄悄变快」
    if cache is not None:
        result["resume"] = cache.stats()
    result["outdir"] = outdir
    _emit(progress, 100, "完成")
    return result


def process(src: Path, args, outdir: Path, hotword: str):
    print(f"\n▶ {src.name}")
    r = run_pipeline(src, args.model, args.clean, outdir, args.device,
                     args.hotword_file, getattr(args, "language", "Chinese"),
                     log=lambda m: print(f"  {m}"),
                     # 【新增 v1.3】CLI 也能指定识别源；不传则保持原行为
                     provider_key=getattr(args, "provider", None),
                     use_script_track=getattr(args, "use_script_track", False),
                     # 【新增 v1.4】数字规整默认开，--no-itn 可关
                     itn=not getattr(args, "no_itn", False),
                     # 【新增 v1.5】术语修复默认开；--no-termfix 全关，
                     # --termfix-suggest-only 只建议不改
                     termfix=not getattr(args, "no_termfix", False),
                     termfix_auto=not getattr(args, "termfix_suggest_only", False))
    print(f"    → {r['srt_path'].name}")


def main():
    ap = argparse.ArgumentParser(description="网课语音转字幕/文稿")
    ap.add_argument("-i", "--input", required=True, help="音频/视频文件或目录")
    ap.add_argument("-o", "--outdir", default=str(BASE / "out"))
    ap.add_argument("--model", choices=list(MODELS), default="qwen3-asr",
                    help="默认 qwen3-asr（精度优先）；要快要热词选 paraformer")
    ap.add_argument("--device", default="auto",
                    help="auto（【新增 v2.20】有显卡优先显卡，异常自动回退 CPU）/ cpu / cuda:0")
    ap.add_argument("--language", default="Chinese",
                    help="语种提示：Chinese / auto（仅 Qwen3-ASR 生效）")
    ap.add_argument("--hotword-file", default=str(HOTWORD_FILE))
    ap.add_argument("--clean", action="store_true", help="识别后立即清理口语")
    # 【新增 v1.3】识别源与双轨整理稿开关（默认仍是本地 Qwen3，零回归）
    ap.add_argument("--provider", default=None,
                    help="识别源：local-qwen3(默认)/local-paraformer/"
                         "tencent-cloud/volcengine-doubao")
    ap.add_argument("--use-script-track", action="store_true",
                    help="云端自带整理稿时跳过本地口语清理，避免双重改写")
    # 【新增 v1.4】数字规整（默认开）：百分之九十八点五 → 98.5%；
    # 条款号（第一百二十条）与监管术语（四不两直）永不改动
    ap.add_argument("--no-itn", action="store_true",
                    help="关闭数字规整，保留纯汉字数字写法")
    # 【新增 v1.5】术语修复：简称膨胀（GSP→全称）+ 漏字补全
    ap.add_argument("--no-termfix", action="store_true",
                    help="关闭术语修复（不做简称膨胀与漏字补全）")
    ap.add_argument("--termfix-suggest-only", action="store_true",
                    help="术语修复只出建议不改原文（保守模式）")
    ap.add_argument("--list-models", action="store_true")
    args = ap.parse_args()

    if args.list_models:
        for k, v in MODELS.items():
            print(f"{k:12s} {v['note']}")
        return

    src = Path(args.input)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    hotword = load_hotwords(Path(args.hotword_file))
    if hotword:
        print(f"热词表：{len(hotword.split()) // 2} 条")

    if src.is_dir():
        files = sorted(p for p in src.iterdir() if p.suffix.lower() in MEDIA_EXT)
        if not files:
            sys.exit(f"目录内没有可处理的音视频：{src}")
        print(f"批处理：{len(files)} 个文件")
        for f in files:
            try:
                process(f, args, outdir, hotword)
            except Exception as e:
                print(f"  ✗ 失败：{e}")
    elif src.is_file():
        # modified(v1.2): ensure_wav 改成抛 RuntimeError 后，单文件 CLI 也要
        # 给友好提示，保持原有「不弹 traceback」的调用体验。
        try:
            process(src, args, outdir, hotword)
        except Exception as e:
            sys.exit(f"✗ 失败：{e}")
    else:
        sys.exit(f"路径不存在：{src}")


if __name__ == "__main__":
    main()
