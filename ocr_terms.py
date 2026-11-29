# -*- coding: utf-8 -*-
"""【新增 v2.14】从课件画面里 OCR 挖专名（法规名 / 条款号 / 机构名 / 缩写）。

为什么做
────────
药品监管网课的 PPT 上往往正印着《药品经营质量管理规范》「第一百二十条」
「国家药品监督管理局」这些词，而 ASR 恰恰最容易把它们听错。老师念一遍、
屏幕上写一遍，用词表把屏幕上的写法喂给识别热词，比事后逐句改省事得多。

借鉴 mudwing-chen/vsum 的「OCR 抽帧核对画面专名」，但按本项目改了两处：
  ① 只产出**候选清单**，绝不自动写词表；由用户在界面里勾选、点确认才写入。
     terms/corrections.txt 是用户多年维护的词表，工具不许自作主张。
  ② 抽帧是临时文件（临时目录，扫完即删），不落媒体副本，不占磁盘。

引擎
────
默认 RapidOCR（本机自带 PP-OCRv6 中文 ONNX 小模型，纯离线、无需联网下载）；
没有它时退回 PaddleOCR。两者都是国内开源 OCR。缺依赖时 available() 直接
说明原因，主流程完全不受影响。

输出
────
out/_ocr/<key>.json：文件名、抽帧数、候选词、识别引擎、时间戳。
不含画面图片，不含正文，只有候选字符串与出现次数。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import time
import uuid
from pathlib import Path

BASE = Path(__file__).resolve().parent
DEFAULT_OUT = BASE / "out" / "_ocr"

VIDEO_EXT = {".mp4", ".mkv", ".avi", ".mov", ".flv", ".wmv", ".webm",
             ".m4v", ".ts", ".mpg", ".mpeg"}

# ---------------------------------------------------------------- 挖词规则

BOOK_RE = re.compile(r"《([^》]{2,40})》")
CLAUSE_RE = re.compile(r"第[一二三四五六七八九十百千零〇两\d]{1,8}条"
                       r"(?:第[一二三四五六七八九十百千零〇两\d]{1,6}[款项])?")
ABBR_RE = re.compile(r"\b(?:GSP|GMP|GLP|GCP|GPP|GAP|GDP|GVP|ISO|FDA|NMPA|"
                     r"CFDA|CE|QA|QC|SOP|IQ|OQ|PQ|UDI|MAH|CTMS|EDC)\b")
SEG_RE = re.compile(r"[\u4e00-\u9fa5A-Za-z0-9（）()·\-]{2,40}")

# 法规 / 制度名特征词：屏幕上的标题几乎都带这些
TOPIC_WORDS = (
    "规范", "办法", "条例", "规定", "指导原则", "实施细则", "检查要点",
    "质量管理", "管理规定", "技术标准", "标准", "目录", "制度", "指南",
    "通知", "公告", "细则", "要求", "认证", "许可", "备案", "注册",
    "临床试验", "不良事件", "药物警戒", "追溯", "冷链", "飞行检查",
    "监督检查", "核查", "审评", "抽检", "风险管理", "质量管理体系",
)
# 机构 / 单位特征词
ORG_WORDS = (
    "药品监督管理局", "药监局", "市场监督管理局", "高级研修学院",
    "审评中心", "核查中心", "检验所", "检定所", "研究所", "监督管理局",
    "行业协会", "委员会", "管理局", "监督中心", "监测中心", "交易中心",
)
# 前缀噪声：OCR 常把标题和前后句子连成一块
# 【修改 v2.14】只留真正的连接词前缀。「符合 / 执行 / 参照」等曾把
# 「符合性检查要点」削成「性检查要点」，把「执行标准」整词吃掉，属于误伤；
# 条款号前缀也从这里拿掉，否则独立的「第一百二十条」会被自己清成空串。
LEAD_NOISE = re.compile(r"^(?:依据|根据|按照|遵照|关于|对|及|和|与|的|是|有|在|本|该)+")
TAIL_NOISE = re.compile(r"(?:等|的|之|中|时|后|前|以及|及其)$")
BAD_CHARS = re.compile(r"[\s，。、；：？！,.;:?!…—~·\"'“”‘’《》【】<>|]+")
# 【新增 v2.14】PPT 上还常有讲师简介、正文句子，这些不是专名。
# 只保留「像标题」的片段：以特征词结尾、且不含叙述性词语。
NOISE_WORDS = ("擅长", "丰富", "经验", "实战", "工作", "负责", "从事", "具有",
               "多年", "先后", "参与", "介绍", "讲解", "讲师", "简历", "以及",
               "变更", "印发", "发布", "个人", "主要", "有", "及", "的变", "了")
# 【新增 v2.14】PPT 上高频但太泛的词，当识别热词价值低。不删掉（仍列给用户），
# 只标 generic，界面默认不勾，避免「扫一次就往词表里塞十几个通用词」。
GENERIC_EXACT = {"质量管理", "质量管理体系", "规范", "标准", "制度", "要求",
                 "检查", "指导原则", "新版指导原则", "生产管理", "注册",
                 "质量管理体系核查", "国家质量管理体系注册"}


def _generic(w: str) -> bool:
    if w in GENERIC_EXACT:
        return True
    return ("质量管理体系" in w
            and not any(k in w for k in ("规范", "条例", "办法", "指导原则")))

# 现成词表里已有的词，默认不勾选（避免重复添加）
def _existing_words() -> set:
    out = set()
    for name in ("hotwords.txt", "corrections.txt", "aliases.txt"):
        p = BASE / "terms" / name
        try:
            for ln in p.read_text(encoding="utf-8-sig").splitlines():
                ln = ln.strip()
                if not ln or ln.startswith("#"):
                    continue
                if "=>" in ln:
                    a, b = ln.split("=>", 1)
                    out.add(a.strip())
                    out.add(b.strip())
                else:
                    out.add(ln.split()[0])
        except (OSError, UnicodeError):
            continue
    return {w for w in out if w}


def _clean_phrase(s: str, keep_clause: bool = False) -> str:
    """【新增 v2.14】keep_clause=True 时保留「第X条」本身，不做前缀剥离。"""
    s = BAD_CHARS.sub("", str(s or "")).strip()
    if not keep_clause:
        s = LEAD_NOISE.sub("", s)
    s = TAIL_NOISE.sub("", s)
    return s.strip("-·()（）")


def mine_terms(lines: list) -> list:
    """从 OCR 文本行里挖专名候选。

    纯函数，不读词表文件之外的任何东西、不写盘，便于单测。
    返回按「出现次数 + 类别优先级」排序的候选，每条带：
        text / kind / count / example / existing
    """
    existing = _existing_words()
    found = {}
    priority = {"法规名": 0, "机构名": 1, "制度术语": 2, "缩写": 3, "条款号": 4}

    def add(word, kind, example):
        w = _clean_phrase(word, keep_clause=(kind == "条款号"))
        if not w or len(w) < 2 or len(w) > 40:
            return
        if w.isdigit() or not re.search(r"[\u4e00-\u9fa5A-Za-z]", w):
            return
        # 条款号单独一类；其它类别里若出现纯条款号则跳过
        if kind != "条款号" and CLAUSE_RE.fullmatch(w):
            return
        rec = found.get(w)
        if rec is None:
            found[w] = {"text": w, "kind": kind, "count": 1,
                        "example": (example or "")[:70],
                        "existing": w in existing, "generic": _generic(w)}
        else:
            rec["count"] += 1
            # 类别取更「专」的那个：法规名 > 机构名 > 制度术语 > 缩写 > 条款号
            if priority[kind] < priority[rec["kind"]]:
                rec["kind"] = kind

    for raw in lines or []:
        line = str(raw or "").strip()
        if not line:
            continue
        for m in BOOK_RE.finditer(line):
            add(m.group(1), "法规名", line)
        for m in CLAUSE_RE.finditer(line):
            add(m.group(0), "条款号", line)
        for m in ABBR_RE.finditer(line):
            add(m.group(0), "缩写", line)
        for seg in SEG_RE.findall(line):
            # 【新增 v2.14】条款号之后是正文，不属于专名：
            # 「药品管理法实施条例第四十五条开展检查」应只留前半截。
            m = CLAUSE_RE.search(seg)
            if m:
                seg = seg[:m.start()]
            seg = _clean_phrase(seg)
            if len(seg) < 4:
                continue
            if any(k in seg for k in ORG_WORDS):
                # 机构名截到最后一个机构特征词结尾，去掉「印发 / 发布」这类尾巴
                end = max((seg.rfind(k) + len(k) for k in ORG_WORDS if k in seg),
                          default=0)
                cand = _clean_phrase(seg[:end])
                if cand and not any(n in cand for n in NOISE_WORDS):
                    add(cand, "机构名", line)
            elif any(k in seg for k in TOPIC_WORDS):
                # 制度术语同理：只留到最后一个特征词，且必须是「像标题」的短语
                end = max((seg.rfind(k) + len(k) for k in TOPIC_WORDS if k in seg),
                          default=0)
                cand = _clean_phrase(seg[:end])
                if (cand and 4 <= len(cand) <= 26
                        and not any(n in cand for n in NOISE_WORDS)):
                    add(cand, "制度术语", line)

    rows = sorted(found.values(),
                  key=lambda x: (priority[x["kind"]], -x["count"], -len(x["text"])))
    return rows[:120]


# ---------------------------------------------------------------- 引擎与抽帧

def available() -> tuple:
    """返回 (是否可用, 说明)。不初始化模型，只查依赖，不给启动流程添负担。"""
    try:
        import rapidocr  # noqa: F401
        engine = "RapidOCR（PP-OCRv6 中文 ONNX，离线）"
    except Exception:
        try:
            import paddleocr  # noqa: F401
            engine = "PaddleOCR（本机安装）"
        except Exception:
            return False, "未安装 RapidOCR / PaddleOCR，OCR 挖专名不可用（转写功能不受影响）"
    try:
        import imageio_ffmpeg  # noqa: F401
    except Exception:
        return False, "未安装 imageio-ffmpeg，无法抽帧"
    return True, engine


def list_videos(media_dir: Path) -> list:
    """列可选课件。只返回 media/ 下真实存在的视频文件名，杜绝路径注入。"""
    out = []
    try:
        for p in sorted(Path(media_dir).iterdir()):
            try:
                if not p.is_file() or p.suffix.lower() not in VIDEO_EXT:
                    continue
                st = p.stat()
                out.append({"name": p.name, "size": st.st_size,
                            "mtime": round(st.st_mtime, 1)})
            except (OSError, UnicodeError):
                continue
    except OSError:
        pass
    return out[:300]


def key_for(video: Path) -> str:
    try:
        st = video.stat()
        ident = f"{video.name}|{st.st_size}|{st.st_mtime_ns}"
    except OSError:
        ident = str(video)
    return hashlib.sha1(ident.encode("utf-8")).hexdigest()[:16]


def load_result(out_dir: Path, key: str) -> dict | None:
    """读上次扫描结果；文件半截就当没有，绝不把坏数据推给界面。"""
    p = Path(out_dir) / f"{key}.json"
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) and isinstance(d.get("candidates"), list) else None
    except (OSError, ValueError):
        return None


def _ocr_texts(engine, img) -> list:
    """兼容 RapidOCR 新旧返回：新版是 RapidOCROutput(.txts)，旧版是三元组。"""
    out = engine(img)
    if hasattr(out, "txts"):
        return [str(x) for x in (out.txts or []) if x]
    if isinstance(out, (tuple, list)) and len(out) >= 2:
        rows = out[1] if isinstance(out[1], (list, tuple)) else []
        return [str(r[1] if isinstance(r, (list, tuple)) and len(r) > 1 else r)
                for r in rows if r]
    return []


def _make_engine():
    """惰性初始化；优先 RapidOCR（离线、快），退回 PaddleOCR。"""
    try:
        from rapidocr import RapidOCR
        return RapidOCR(), "RapidOCR（PP-OCRv6 中文 ONNX，离线）"
    except Exception:
        from paddleocr import PaddleOCR
        eng = PaddleOCR(lang="ch", use_doc_orientation_classify=False,
                        use_doc_unwarping=False, use_textline_orientation=False)

        def run(img):
            res = eng.predict(img)
            texts = []
            for r in res or []:
                d = r if isinstance(r, dict) else getattr(r, "json", {}) or {}
                texts.extend(d.get("rec_texts") or [])
            return texts

        return run, "PaddleOCR（本机安装）"


def scan(video: Path, out_dir: Path = DEFAULT_OUT, interval: float = 45.0,
         max_frames: int = 40, progress=None) -> dict:
    """抽帧 → OCR → 挖词 → 落候选清单。

    progress(stage, done, total) 只是给后台线程汇报用，抛异常不影响扫描。
    源文件只读；中间帧写在临时目录，函数返回前一定删掉。
    """
    video = Path(video)
    if not video.is_file():
        raise ValueError("课件文件不存在")
    if video.suffix.lower() not in VIDEO_EXT:
        raise ValueError("这个课件没有画面（音频文件无法 OCR），请换一个视频课件")

    interval = max(5.0, min(300.0, float(interval or 45)))
    max_frames = max(1, min(120, int(max_frames or 40)))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    key = key_for(video)

    def emit(stage, done=0, total=0):
        if progress:
            try:
                progress(stage, int(done), int(total))
            except Exception:
                pass

    import imageio_ffmpeg
    from PIL import Image
    import numpy as np

    exe = imageio_ffmpeg.get_ffmpeg_exe()
    td = Path(tempfile.mkdtemp(prefix="klcz_ocr_"))
    try:
        emit("抽帧中", 0, max_frames)
        # scale 到 1280 宽再落 jpg：OCR 速度与 1080p 差不多，识别率不受影响，
        # 临时体积从每帧几百 KB 降到百 KB 级。帧文件在 finally 里整目录删除。
        cmd = [exe, "-v", "error", "-i", str(video), "-an", "-sn",
               "-vf", f"fps=1/{interval:g},scale=1280:-2",
               "-frames:v", str(max_frames), "-q:v", "5",
               str(td / "f_%04d.jpg")]
        import subprocess
        try:
            p = subprocess.run(cmd, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, timeout=300)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("抽帧超时（300s），视频可能损坏或过长") from exc
        if p.returncode != 0:
            detail = (p.stderr or b"").decode("utf-8", "replace")[-200:]
            raise RuntimeError(f"ffmpeg 抽帧失败：{detail}")
        frames = sorted(td.glob("f_*.jpg"))
        if not frames:
            raise RuntimeError("没有抽到画面（可能是纯音频或视频太短）")

        engine, engine_name = _make_engine()
        lines = []
        for i, f in enumerate(frames):
            emit("OCR 识别中", i + 1, len(frames))
            try:
                with Image.open(f) as im:
                    img = np.array(im.convert("RGB"))
                lines.extend(_ocr_texts(engine, img))
            except Exception as exc:
                # 单帧坏了不影响整趟；跳过并在结果里记一笔
                lines.append("")
                print(f"[ocr] 第 {i+1} 帧跳过：{exc}", flush=True)
        emit("挖专名", len(frames), len(frames))

        candidates = mine_terms(lines)
        result = {
            "key": key, "video": video.name, "engine": engine_name,
            "interval": interval, "frames": len(frames),
            "lines": len([x for x in lines if x]),
            "candidates": candidates,
            "created": time.time(),
        }
        # 原子写：后台线程被中断也不会留下半截 JSON
        p = out_dir / f"{key}.json"
        tmp = p.with_name(f"{p.stem}.{uuid.uuid4().hex[:8]}.tmp")
        tmp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, p)
        emit("完成", len(frames), len(frames))
        return result
    finally:
        shutil.rmtree(td, ignore_errors=True)
