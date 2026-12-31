# -*- coding: utf-8 -*-
"""讲稿层 LLM 顺滑（七遍改稿的「第 0 遍」底稿）。

定位：**只作用于讲稿层**。字幕（cues + 字级时间戳）一个字都不碰——
整段改写会打断 align.py 的字级对齐，音画就不同步了。这条红线在 v1.3 的
双轨设计里已经写死，这里继续遵守。

为什么直接对原始识别稿做，而不是接在规则清理（Cleaner）之后：
PoC 实测（samples/LLM_PoC报告.md），「先规则再 LLM」把结尾
「那今天就到这里，谢谢大家」整句丢了，而「LLM 直接对原文」保留了。
推测是规则先删掉衔接词后文本更紧凑，模型更容易把剩下的当冗余压掉。
所以这里走「LLM 直接对原文」这条路，规则清理留给人工七遍里的第 1、5 遍。

三道闸门，缺一不可：
  1. 术语 / 条款号 / 数字 / 末句 / 长度 五项硬红线，任一不过则前端禁用「采用」
  2. 逐段 diff 强制预览，不预览不能采用
  3. 采用后另起 stem（后缀 _润色），原稿 v0 不动，随时可回溯

模型缺失、llama-cpp-python 未装、文本过长，一律明确报错，**不伪造结果**。
"""
import hashlib                 # 【新增 v2.21】原稿指纹（出处核验 stale 判定）
import os
import re
import threading
import time
from pathlib import Path

import device_auto as DA          # 【新增 v2.20】有显卡优先显卡 / 异常自动回退 CPU

BASE = Path(__file__).resolve().parent
TERMS = BASE / "terms"

# 模型目录：优先 ASR_LLM_DIR 环境变量；其次沿用开发机约定 D:\AI\models\llm
# （仅当存在时采用，本机行为不变）；否则回退到项目内 ./models/llm，免 D 盘开箱即用。
def _default_llm_dir() -> Path:
    if os.environ.get("ASR_LLM_DIR"):
        return Path(os.environ["ASR_LLM_DIR"])
    legacy = Path(r"D:\AI\models\llm")
    if legacy.exists():
        return legacy
    return BASE / "models" / "llm"


MODEL_DIR = _default_llm_dir()

# 【修改 v2.4】原来 8000 字直接拒绝，3 万字的课件稿根本没法润色。
# 底层本来就按 CHUNK_CHARS=700 整句分块、逐块送模型、再拼回一整篇，
# 所以把 8000 从「硬拒绝」改成「整体硬上限」（只防滥用与内存失控）：
# 长稿自动分割 → 逐块传输 → 合并回传 → 预览通过后写入最终稿。
# 可用 ASR_LLM_MAX_CHARS 调整；200000 字约 11 小时口播，足够覆盖整门课。
MAX_INPUT = int(os.environ.get("ASR_LLM_MAX_CHARS") or 200000)
AUTO_CHUNK_AT = 8000       # 超过这个字数写一行日志，说明已自动分块

# 每块送给模型的字数。Qwen3-4B 的 n_ctx=4096，中文 1 字约 1.5 token，
# 700 字输入 + 提示词 + 输出，留有余量；再大就有截断风险。
CHUNK_CHARS = 700
# 【新增 v2.7】云端模型上下文 128K–1M，700 字一块纯属浪费：
# 3 万字要发 43 次请求，每次都要重复 600 余字系统提示，慢且贵。
# 3000 字一块 → 10 次请求，提示词开销降到 1/4，长稿墙钟时间约 1/4。
# 输出约 3000–4500 token，云端 max_tokens=8192 足够；真截断还有对半自愈。
CLOUD_CHUNK_CHARS = int(os.environ.get("ASR_LLM_CLOUD_CHUNK") or 3000)
N_CTX = 4096
MAX_TOKENS = 2400
THREADS = max(4, min(12, (os.cpu_count() or 8) - 4))


class TruncatedOutput(RuntimeError):
    """模型输出被 max_tokens 截断。

    必须单独识别：llama.cpp 截断时不会报错，只把 finish_reason 置为 "length"，
    返回的是「写了一半」的正文。不检查就会把它当完整结果继续拼进讲稿，
    中间整段内容静默消失（实测 max_tokens=80 时 343 字稿只剩 161 字）。
    """

class EchoOutput(RuntimeError):
    """模型把提示词规则当成正文复述了。

    【修复 v2.5】实测 GLM-4-Flash 在「规则 + 原文」同一条 user 消息里，
    会把 7 条硬性要求原样整理一遍输出：32 块每块都复述，成稿 505 行里
    190 行是规则（38%），数字 15/20 变成 1–7、条款号翻倍。整稿 12 分钟
    白跑，红线闸门虽拦住了，但用户只看到「采用」是灰的。
    现在规则全进 system、正文单独包 <transcript>，并要求 <out> 返回；
    一旦仍出现复述，就当错误重试，绝不把污染稿拼进结果。
    """


# 【v2.5】按用户指定的固定提示词，10 条规则逐条保留（只把粘贴产生的
# 英文引号/多余空格整理成中文标点，语义一字未改）。
# 末尾追加一行技术边界说明：规则进 system、正文进 user，避免模型把规则
# 当成待整理内容复述（旧结构曾让 32 块全部输出规则，整稿报废）。
SYSTEM = (
    "你是一名熟悉药品、医疗器械、化妆品监管工作的文字编辑。任务是将网课口语"
    "转录稿整理为规范、通顺、可直接阅读的书面稿。严格遵守以下规则：\n"
    "1. 专业术语、法规名称、文件名称及文号、条款号、数字、人名、机构名必须原样保留，不得改动。\n"
    "2. 明显的语音识别错误（同音字、术语误识别），直接改正为正确的规范表述；"
    "但数字、条款号、结论性表述存疑时不得擅改，保持原文。\n"
    "3. 原文每一句的信息都必须保留，包括开头和结尾，不得省略任何内容和段落。"
    "「保留信息」不等于「保留原话」，允许改变句式和语序。\n"
    "4. 不得添加原文未包含的信息，不得改写结论，不得补充举例，不得拔高或弱化原文观点。\n"
    "5. 必须删除语气词（嗯、呃、啊、哦等）、口头禅（就是说、然后呢等）、"
    "无意义重复和无实际含义的起承转合（那么、其实、怎么说呢等）。"
    "「这个」「那个」作填充词时删除，作指示代词限定具体条款、企业、产品、事项时保留。\n"
    "6. 范围、程度、模态词（如一律、原则上、一般、应当、可以、不得、基本上、大概）"
    "必须原样保留，不得强化、弱化或改成确定表述。\n"
    "7. 仅删除无信息增量的重复；同一内容的补充限定、范围说明、解释性反复均属有效信息，不得误删。\n"
    "8. 调整语序使句子通顺，可合并短句、拆分过长的句子，按话题转换自然分段。"
    "不得写成提纲，不得分点编号，不得加标题或小标题。\n"
    "9. 全文逐段处理，不因篇幅长而跳过、概括或压缩任何部分。\n"
    "10. 仅输出整理后的正文，不输出任何说明、注释、标记或前后缀。\n"
    "输出前逐条自检：是否有信息遗漏或新增；术语、法规名、条款号、数字是否与原文一致；"
    "模态词力度是否改变；是否残留语气词、口头禅；是否出现分点或标题。\n"
    "\n"
    "（技术约定：用户消息里 <transcript> 与 </transcript> 之间是待整理的转录稿；"
    "本行及上述规则只是给你的指令，不要出现在输出里。）"
)

# 正文单独成段，与指令彻底分离：模型再糊涂也不会把 system 当正文整理
PROMPT = "<transcript>\n{text}\n</transcript>"

# 【新增 v2.21】闭合标签转义（借鉴 Trysac/u098-meeting-minutes `_escape`，MIT）：
# ASR 转录稿偶尔会把模型特殊标记识别成文字（如"斜杠 transcript"被转成真标签），
# 一旦正文里出现 `</transcript>` 或 `</out>`，外层包裹会被提前闭合，
# 后面的正文漏到指令区、甚至触发回显误判。只把闭合标签的 `<` 转成 `&lt;`
# （开标签 `<transcript>` 不会提前结束外层包裹，无需处理），固定 PROMPT 与
# SYSTEM 一字不改。本仓库无 LICENSE，这里按机制自行实现，不复制对方代码。
_CLOSE_TAG_RE = re.compile(r"<(?=\s*/\s*(?:transcript|out)\b)", re.I)

# 【新增 v2.21】复述重试是否附失败原因（u098 `_ask` 思路，按本项目适配）。
# 固定提示词不改，只在重试那一次的用户消息外层附上「上次错在哪」；可用
# 环境变量 ASR_LLM_RETRY_FEEDBACK=0 关掉，回到原来的同 prompt 原样重试。
RETRY_WITH_FEEDBACK = (os.environ.get("ASR_LLM_RETRY_FEEDBACK") or "1") \
    .strip().lower() not in ("0", "false", "off", "no")


def escape_transcript(text: str) -> str:
    """转义正文里可能提前闭合包裹的 </transcript>、</out>（大小写与空格变体）。"""
    return _CLOSE_TAG_RE.sub("&lt;", text or "")

# 复述提示词的指纹：出现在输出开头即判定这次生成跑偏。
# 【修改 v2.7】分成强弱两级：像「技术约定」这种词，网课里本身就可能讲到
# （"我们技术约定一下"），单独命中不能判废，否则正常稿子会被拦下重试。
_ECHO_STRONG = (
    "硬性要求", "不得增加原文", "不得添加原文", "仅输出整理后的正文",
    "必须删除：语气词", "每一句的信息都必须保留",
    "专业术语、法规名称、条款号、数字必须原样保留",
    # 用户指定提示词的指纹（换词后仍能识别复述）
    "熟悉药品、医疗器械、化妆品监管工作的文字编辑", "任务是将网课口语",
    "不得拔高或弱化原文观点", "模态词力度是否改变",
    "<transcript>", "</transcript>", "<out>", "</out>",
)
_ECHO_WEAK = ("技术约定", "输出前逐条自检", "不得写成提纲")

# 兼容旧代码里对 _ECHO_MARKS 的引用（诊断 / 剔除行）
_ECHO_MARKS = _ECHO_STRONG + _ECHO_WEAK


def _looks_echoed(text: str) -> bool:
    head = (text or "")[:600]
    if any(m in head for m in _ECHO_STRONG):
        return True
    # 弱指纹至少命中两条才判废：单条可能只是正文恰好提到
    return sum(1 for m in _ECHO_WEAK if m in head) >= 2


def _strip_echo(text: str):
    """剔掉复述的规则行，返回 (正文, 剔除行数)。只作诊断用，不拿它当成品。"""
    keep, dropped = [], 0
    for ln in (text or "").splitlines():
        s = ln.strip()
        hit = s and (any(m in s for m in _ECHO_MARKS) or
                     re.match(r"^\d{1,2}[.、)]\s*(专业术语|每一句|不得|必须删除|"
                              r"最后一句|调整语序|仅输出)", s))
        if hit:
            dropped += 1
            continue
        keep.append(ln)
    return "\n".join(keep).strip(), dropped


def _extract_out(raw: str) -> str:
    """优先取 <out>…</out>；没有标签就把整段当正文，交给回显检测判断。"""
    m = re.search(r"<out>\s*(.*?)\s*</out>", raw or "", re.S)
    body = m.group(1) if m else (raw or "")
    body = re.sub(r"<think.*?</think\s*>", "", body, flags=re.S)
    # 【新增 v2.16】SayIt-Polish 这类「自适应思考」模型会先输出
    # `\n\n\n`，再用 `<transcript>…` 把正文原样包回来（它训练时的
    # 输入就是这个壳）。不清掉这两样，正文没问题也会被回显检测误杀。
    # 只剥开头的思考块；正文里偶然出现 `</think>` 不受影响。
    body = re.sub(r"^\s*.*?</think>\s*", "", body, flags=re.S)
    body = re.sub(r"</?think\s*>", "", body)
    body = body.strip()
    body = re.sub(r"^\s*<transcript>\s*", "", body)
    body = re.sub(r"\s*</transcript>\s*$", "", body)
    body = body.strip()
    body = re.sub(r"^```[a-z]*\s*", "", body)
    body = re.sub(r"```$", "", body).strip()
    return body


# 【修复 v2.12-p7】「长度塌陷」阈值只留一个来源：_sanity 与
# _polish_with_split 的自动细分必须用同一个数，否则会出现「判废却没自愈」。
# 实测 GLM-4-Flash 在 3000 字大块下把 3203 字压成 1248～1294 字（约 40%），
# 正好撞线；同一段落切成 1000 字块后保留率升到约 71%。
SHORT_RATIO = 0.45


def _sanity(src: str, out: str):
    """块级健康检查：复述提示词 / 长度塌陷 / 没有中文，任一命中即判废。"""
    if not (out or "").strip():
        return False, "输出为空"
    if _looks_echoed(out):
        return False, "复述了提示词规则"
    if len(out) < len(src) * SHORT_RATIO:
        return False, f"输出过短（{len(src)} → {len(out)} 字）"
    if not re.search(r"[\u4e00-\u9fff]", out):
        return False, "没有中文正文"
    return True, ""

# 句末标点，用于切分「句子单元」做分块
_SENT_SPLIT = re.compile(r"(?<=[。！？；!?;])")
CLAUSE_RE = re.compile(r"第[〇零一二三四五六七八九十百千两\d]+(?:条|款|项|章|节|编)")
NUM_RE = re.compile(
    r"\d+(?:\.\d+)?%?"
    r"|百分之[〇零一二三四五六七八九十百千两]+(?:点[〇零一二三四五六七八九十百千两]+)?"
)
FILLERS = ("呃", "嗯", "那个", "这个", "就是说", "然后呢", "好吧")


def _partial_ratio(s: str, out: str) -> float:
    """片段相似度 0–100。

    【新增 v2.7】rapidfuzz 未安装时不再让整次润色崩掉：原来 audit 里
    直接 `from rapidfuzz import fuzz`，缺包时润色已跑完却在校验阶段抛
    ImportError，十几分钟的结果整份丢掉。这里用 3-gram 覆盖率兜底，
    精度略低但方向一致（只用于「是否漏句」的粗判，不参与改写）。
    """
    try:
        from rapidfuzz import fuzz
        return float(fuzz.partial_ratio(s, out))
    except Exception:
        s = s or ""
        out = out or ""
        if not s:
            return 0.0
        n = 3
        grams = [s[i:i + n] for i in range(max(1, len(s) - n + 1))]
        hit = sum(1 for g in grams if g in out)
        return 100.0 * hit / max(1, len(grams))

_LLM = None
_LOAD_LOCK = threading.Lock()
_RUN_LOCK = threading.Lock()      # llama.cpp 同一实例不能并发推理，串行更稳


# ---------------------------------------------------------------- 模型管理

_MODEL_CACHE = {"path": None, "at": 0.0, "pref": ""}


def _local_pref() -> str:
    """【新增 v2.16】读用户选的本地模型（相对 MODEL_DIR）；读不到就当没选。"""
    try:
        import cloud_llm as CL
        return str(CL.load_config().get("local_model") or "").strip().replace("\\", "/")
    except Exception:
        return ""


def list_local_models() -> list:
    """【新增 v2.16】列 MODEL_DIR 下所有 gguf，供「润色模型设置」下拉。"""
    out = []
    if not MODEL_DIR.exists():
        return out
    try:
        for p in sorted(MODEL_DIR.rglob("*.gguf")):
            if not p.is_file():
                continue
            try:
                rel = p.relative_to(MODEL_DIR).as_posix()
            except ValueError:
                rel = p.name
            out.append({"path": rel, "name": p.name,
                        "size_mb": round(p.stat().st_size / 1048576, 1)})
    except OSError:
        pass
    return out


def find_model():
    """找 gguf：指定优先 → 其次 Q4_K_M → 最后任意 gguf。找不到返回 None。

    【修改 v1.8】结果缓存 30 秒。`/api/llm/status` 每次请求都会走到这里，
    模型目录下文件多时 rglob 要几十毫秒；状态查询是高频调用（页面加载、
    服务台探活），没必要每次都扫盘。
    【新增 v2.16】缓存键加入用户选择，切换模型后不用等 30 秒；
    指定的文件被删时不报错，按老规则回落，润色不至于整个不可用。
    """
    pref = _local_pref()
    now = time.monotonic()
    cached = _MODEL_CACHE["path"]
    if (cached and _MODEL_CACHE.get("pref") == pref
            and now - _MODEL_CACHE["at"] < 30):
        p = Path(cached)
        return p if p.exists() else None
    if not MODEL_DIR.exists():
        return None
    if pref:
        p = MODEL_DIR / pref
        if p.is_file():
            _MODEL_CACHE.update(path=str(p), at=now, pref=pref)
            return p
    for pat in ("*Q4_K_M*.gguf", "*.gguf"):
        cands = sorted(MODEL_DIR.rglob(pat))
        if cands:
            _MODEL_CACHE.update(path=str(cands[0]), at=now, pref=pref)
            return cands[0]
    return None


def available():
    """返回 (是否可用, 说明)。只查文件与依赖，**不加载模型**（加载要吃 2.4GB）。

    前端据此置灰按钮并写明原因，而不是让用户点了等半天才失败。
    【修改 v2.2】云端模型启用时优先走云端；没配好就明确说缺什么，
    不静默回退本地（用户以为在用免费额度，其实 CPU 在慢慢跑）。
    """
    import cloud_llm as CL
    cfg = CL.load_config()
    if cfg.get("enabled"):
        if not cfg.get("api_key") and not str(cfg.get("base_url") or "").startswith("http://127.0.0.1"):
            return False, "云端模型已启用但没填 API Key，请到「润色模型设置」里补上"
        if not cfg.get("base_url") or not cfg.get("model"):
            return False, "云端模型的接口地址 / 模型名没填全"
        return True, f"云端 {cfg['model']}（{CL.preset_info(cfg.get('preset'))['label']}）"
    try:
        import llama_cpp  # noqa: F401
    except Exception as exc:
        return False, f"未安装 llama-cpp-python（{exc.__class__.__name__}）"
    m = find_model()
    if m is None:
        return False, f"未找到 gguf 模型（{MODEL_DIR}）"
    return True, f"{m.name} · {m.stat().st_size / 1048576:.0f} MB"


def _build_llama(path, log=print):
    """【新增 v2.20】按算力自适应构造本地 llama.cpp 实例；显卡异常自动回退 CPU。

    【修改 v2.20】先 resolve_llm（探测 / 锁定 Vulkan 独显）再 import llama_cpp；
    GPU 阶段写哨兵，加载失败按异常类型清哨兵，成功后保留哨兵待推理成功清除。
    """
    dev = DA.resolve_llm(log)
    gpu = dev["n_gpu_layers"] != 0
    from llama_cpp import Llama
    log(f"加载模型 {Path(path).name}（{Path(path).stat().st_size / 1048576:.0f} MB，"
        f"{THREADS} 线程，{'GPU 卸载' if gpu else 'CPU'}）")
    if gpu:
        DA.mark_inflight("llm", f"load {Path(path).name}")
    try:
        llm = Llama(model_path=str(path), n_ctx=N_CTX, n_threads=THREADS,
                    n_gpu_layers=dev["n_gpu_layers"], verbose=False)
    except Exception as exc:
        if gpu and DA.is_device_error(exc):
            DA.disable("llm", exc, log)
            DA.clear_inflight("llm")
            log("显卡加载失败，已自动切回 CPU 加载本地润色模型")
            llm = Llama(model_path=str(path), n_ctx=N_CTX, n_threads=THREADS,
                        n_gpu_layers=0, verbose=False)
            gpu = False
        else:
            if gpu:
                DA.clear_inflight("llm")
            raise
    llm._klcz_gpu_offload = gpu
    return llm


def _ensure(log=print):
    """懒加载：第一次真正润色时才占内存，避免服务一启动就吃掉 2.4GB。"""
    global _LLM
    import cloud_llm as CL
    cfg = CL.load_config()
    if cfg.get("enabled"):
        # 云端客户端不占内存、可随时换配置，不缓存
        log(f"使用云端润色模型 {cfg['model']}（{cfg['base_url']}）")
        return CL.CloudChat(cfg, log=log)
    if _LLM is not None:
        mark_used()                     # 【新增 v2.17】刷新空闲计时
        return _LLM
    ok, msg = available()
    if not ok:
        raise RuntimeError(msg)
    with _LOAD_LOCK:
        if _LLM is not None:
            mark_used()
            return _LLM
        m = find_model()
        _LLM = _build_llama(m, log)
        mark_used()
    return _LLM


def release():
    """释放模型内存（改配置或长时间不用时可调）。

    【修改 v2.20】先摘引用再关旧实例（显式 close 让显卡/内存尽快归还），
    GPU 实例正常释放时清掉哨兵——这不是崩溃。
    """
    global _LLM
    with _LOAD_LOCK:
        old, _LLM = _LLM, None
    if old is not None:
        if getattr(old, "_klcz_gpu_offload", False):
            DA.clear_inflight("llm")
        try:
            close = getattr(old, "close", None)
            if callable(close):
                close()
        except Exception:
            pass


def load_local(rel_path, log=print):
    """【新增 v2.18】加载一个**独立**的本地模型实例，供「模型对比」用。

    不改 cloud_llm.json、不写 _LLM 缓存、不影响 find_model() 的选择；
    用完由调用方释放。路径安全规则与 save_config 的 local_model 一致。
    """
    rel = str(rel_path or "").strip().replace("\\", "/")
    parts = Path(rel).parts
    if (not rel or not rel.lower().endswith(".gguf") or rel.startswith("/")
            or ":" in rel or ".." in parts or len(rel) > 200):
        raise ValueError("本地模型路径不合法（只接受模型目录内的相对 gguf 路径）")
    p = MODEL_DIR / rel
    if not p.is_file():
        raise ValueError(f"找不到模型文件：{rel}")
    log("仅本次对比，不写 _LLM 缓存")
    return _build_llama(p, log)


# 【新增 v2.17】空闲自动卸载（借鉴 Voxt 的 10 分钟 unload）
# 以前只有手动 release：切到云端或不用了，2.4 GB 内存一直占着。
# 用「最后使用时间 + 忙闲计数」判断，正在润色（长稿可能超 10 分钟）绝不释放。
IDLE_RELEASE_SEC = float(os.environ.get("ASR_LLM_IDLE_SEC") or 600)
_LAST_USED = 0.0


def mark_used():
    """每次真正用到本地模型时调用（包括分块回调），刷新空闲计时。"""
    global _LAST_USED
    _LAST_USED = time.monotonic()


def maybe_release_idle(seconds: float = None) -> bool:
    """空闲超时就释放；云端模式一律不动。返回是否真的释放了。

    「正在润色」靠 mark_used 保证：每块进度回调都会刷新计时，
    4B 一块约 30 秒，远小于 10 分钟阈值；真遇到单块超阈值的极端情况，
    释放也只是下次重新加载，不会算错结果。
    """
    sec = IDLE_RELEASE_SEC if seconds is None else float(seconds)
    if sec <= 0 or _LLM is None:
        return False
    if not _LAST_USED or time.monotonic() - _LAST_USED < sec:
        return False
    release()
    return True


# ---------------------------------------------------------------- 分块

def _units(text, limit=None):
    """切成句子单元：先按行，超长行再按句末标点切。

    字幕/讲稿本来就是一句一行，所以按行最安全；但整段粘贴的稿子可能没有换行，
    这时按句号切，仍比按字数硬切好得多（硬切会把句子劈成两半，模型读不懂）。

    limit 必须由调用方传进来：用全局 CHUNK_CHARS 判断的话，
    测试或调用方把 limit 调小时行内切分就不会触发，分块会失效。
    """
    limit = limit or CHUNK_CHARS
    units = []
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        if len(ln) <= limit // 2:
            units.append(ln)
            continue
        for seg in _SENT_SPLIT.split(ln):
            seg = seg.strip()
            if not seg:
                continue
            # 【新增 v2.7】整段粘贴、没有句末标点的稿子：单句超长时按字数硬切，
            # 否则一个 3 万字的「句子」会整块塞进模型，直接超上下文。
            if len(seg) <= limit:
                units.append(seg)
            else:
                units.extend(seg[i:i + limit]
                             for i in range(0, len(seg), limit))
    return units


def chunk_text(text, limit=None):
    """把文本按「整句」累积成块，不切断句子。"""
    limit = limit or CHUNK_CHARS
    chunks, cur, n = [], [], 0
    for u in _units(text, limit):
        if cur and n + len(u) > limit:
            chunks.append("\n".join(cur))
            cur, n = [], 0
        cur.append(u)
        n += len(u)
    if cur:
        chunks.append("\n".join(cur))
    return chunks


def estimate_chunks(text) -> int:
    """【新增 v2.7】按当前后端估算块数，供服务端算「卡死」预算。

    云端 3000 字一块、本地 700 字一块，服务端不能再用固定 CHUNK_CHARS
    估——会把云端长稿的合理耗时误判成卡死。
    """
    try:
        import cloud_llm as CL
        limit = (CLOUD_CHUNK_CHARS if CL.load_config().get("enabled")
                 else CHUNK_CHARS)
    except Exception:
        limit = CHUNK_CHARS
    return max(1, len(chunk_text(text or "", limit=limit)))


# ---------------------------------------------------------------- 推理

def _polish_chunk(llm, text, feedback=""):
    # /no_think 只对本地 Qwen3 有意义（默认先输出思考段），云端模型只会
    # 把它当噪声，所以按后端区分
    is_cloud = hasattr(llm, "estimate")
    user = PROMPT.format(text=escape_transcript(text))
    # 【新增 v2.21】重试反馈放在 </transcript> 之外、/no_think 之前：
    # 不污染正文提取区间，也不改固定基础提示词。feedback 文案不含尖括号。
    if feedback and RETRY_WITH_FEEDBACK:
        user += (f"\n\n（重试说明：上一次输出{feedback}。这次请只输出本段整理后的"
                 f"讲稿正文，保留全部信息，不要复述规则、说明或任何标记。）")
    user += ("" if is_cloud else "\n/no_think")
    # 【修复 v2.5】DeepSeek V4 这类模型会把「思考」也算进 max_tokens：
    # 实测 746 字一块 reasoning 就吃掉 1033 token，2400 的上限会把正文挤断。
    # 云端放宽到 8192；本地 llama.cpp 的 n_ctx=4096，保持原值不动。
    limit = 8192 if is_cloud else MAX_TOKENS
    resp = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
        ],
        temperature=0.15, top_p=0.9, max_tokens=limit,
    )
    ch = (resp.get("choices") or [{}])[0]
    raw = (ch.get("message") or {}).get("content") or ""
    # modified(v1.8):截断必须当错误抛出。llama.cpp 截断时不报错，只把
    # finish_reason 置为 "length" 并返回「写了一半」的正文；不拦就会静默丢内容
    # （实测 max_tokens=80 时，343 字稿只剩 161 字，四项红线里只有覆盖率会掉）。
    if ch.get("finish_reason") == "length":
        raise TruncatedOutput(
            f"输出达到 {limit} token 上限被截断（本块 {len(text)} 字）")
    out = _extract_out(raw)
    # 【修复 v2.5】复述提示词 = 这次生成跑偏了。剔出来的残稿不能当成品，
    # 直接抛错让上层重试；否则会把规则文本拼进成稿，红线也救不回来。
    if _looks_echoed(out):
        cleaned, dropped = _strip_echo(out)
        raise EchoOutput(
            f"输出复述了提示词规则（剔除 {dropped} 行后仅剩 {len(cleaned)} 字）")
    if not out:
        raise RuntimeError("模型没有返回内容")
    # 【新增 v2.20】GPU 推理成功：清哨兵并把连续失败计数归零
    if getattr(llm, "_klcz_gpu_offload", False):
        DA.clear_inflight("llm")
        DA.note_success("llm")
    return out


def _halves(text):
    """把一块按整句对半切；切不开（一整句超长）才按字数硬分。"""
    parts = chunk_text(text, limit=max(160, len(text) // 2))
    if len(parts) < 2:
        mid = len(text) // 2
        parts = [text[:mid], text[mid:]]
    return parts


def _polish_with_split(llm, text, depth=0):
    """单块润色；被截断 / 被概括压缩就把这块对半切开重试。

    截断的根因是「输出比输入长」，通常说明这段密度高（术语多、句子长）。
    对半切是最省事的自愈：每半的输出自然减半，不会再撞上限。
    递归上限 2 层（最多切成 4 份）；再切句子就太碎、模型反而改得差，
    这时直接报错让人知道，而不是继续产出半截稿。

    【修复 v2.12-p7】新增「长度塌陷」自愈：GLM-4-Flash 这类轻量模型在
    3000 字大块下会无视提示词第 3/9 条，把整段概括成四成篇幅。提示词是
    用户固定下来的，不能改；但把同一段切成小块后模型明显更忠实
    （实测 3000 字块 53% → 1000 字块 71%）。所以一旦检测到输出过短，
    先自动细分重跑，而不是把整稿判废。细分后仍不合格才交给 polish()
    按「保留原文」处理。
    """
    try:
        out = _polish_chunk(llm, text)
    except EchoOutput as exc:
        # 【修改 v2.21】原样重试常常再犯同样的错：附上「上次复述了规则/标签、
        # 剩多少字」让模型有修正方向（不带旧坏回复，避免把污染当上下文模仿）。
        # 开关关闭时 feedback=""，与旧版完全一致；仍失败交上层保留原文。
        fb = f"复述了指令或标签（{exc}）" if RETRY_WITH_FEEDBACK else ""
        return _polish_chunk(llm, text, feedback=fb)
    except TruncatedOutput:
        if depth >= 2 or len(text) < 240:
            raise
        return "\n".join(_polish_with_split(llm, p, depth + 1)
                         for p in _halves(text))
    if (depth < 2 and len(text) >= 480
            and len(out) < len(text) * SHORT_RATIO):
        return "\n".join(_polish_with_split(llm, p, depth + 1)
                         for p in _halves(text))
    return out


def last_sentence(text):
    """取原文最后一句（**带标点**），供前端「一键补回末句」用。

    模型删结尾是实测高频行为（提示词点名了也仍会发生），与其静默替它补上、
    把闸门变成永远通过，不如把原句交给用户，由他一键决定补不补、补哪句。
    """
    parts = []
    for ln in (text or "").splitlines():
        parts.extend(s.strip() for s in _SENT_SPLIT.split(ln) if s.strip())
    return parts[-1] if parts else ""


def _tail_present(part: str, tail: str) -> bool:
    """块尾句是否已经出现在这一块里（允许模型只去掉了句末标点）。

    【新增 v2.7】原来只做严格 `tail in part`，模型把句号改成逗号或删掉标点
    就会误判成「缺失」，于是同一句被追加两遍。
    这里只放宽到「去掉句末标点后原样出现」，不做模糊匹配——实测课程里
    相邻句子高度相似（"这是第98句…" / "这是第99句…"），模糊匹配会把
    真的被删掉的末句误判成已保留，那才是更严重的内容丢失。
    """
    if not tail:
        return True
    if tail in part:
        return True
    core = tail.rstrip("。！？!?…；;，, ")
    if len(core) < 4:
        return False
    return part.rstrip("。！？!?…；;，, ").endswith(core)


def polish(text, log=print, progress=None, llm=None, model_label=None):
    """润色整段讲稿。返回 {source, polished, tail, audit, diff, chunks, elapsed, model}。

    【新增 v2.4】progress(done, total, stage) 每块回调，服务端据此提供
    /api/llm/progress 给前端轮询；长稿不再是一个没有任何反馈的黑盒 POST。
    【新增 v2.18】llm 可注入已构造好的实例（「模型对比」用它跑指定模型），
    model_label 用于回报该实例的名字；不传时行为与以前完全一致，走 _ensure()。
    """
    def emit(done, total, stage):
        mark_used()                     # 【新增 v2.17】每块刷新，长稿不会被误判空闲
        if callable(progress):
            try:
                progress(done, total, stage)
            except Exception:
                pass                  # 进度上报失败绝不影响润色本身

    text = (text or "").strip()
    if not text:
        raise ValueError("没有可润色的文本")
    if len(text) > MAX_INPUT:
        # 【修改 v2.4】8000 字的硬拒绝已取消：底层按整句分块，
        # 现在这里只是防滥用 / 防内存失控的总量上限。
        raise ValueError(f"文本 {len(text)} 字，超过硬上限 {MAX_INPUT} 字，"
                         f"可用 ASR_LLM_MAX_CHARS 调整")
    # 【新增 v2.20】记录是否注入实例：模型对比传进来的实例失败时不替换成
    # 全局 _ensure()，否则对比会悄悄变成默认模型，破坏「注入实例不碰全局」约定。
    injected = llm is not None
    llm = llm if llm is not None else _ensure(log)
    # 【新增 v2.7】云端用大块（3000 字），本地小模型仍用 700 字。
    is_cloud = hasattr(llm, "estimate")
    limit = CLOUD_CHUNK_CHARS if is_cloud else CHUNK_CHARS
    chunks = chunk_text(text, limit=limit)
    if len(text) > AUTO_CHUNK_AT:
        log(f"长稿 {len(text)} 字，自动分 {len(chunks)} 块"
            f"（每块约 {limit} 字）逐块润色后合并")
    parts, t0, restored = [], time.time(), 0
    total = len(chunks)
    emit(0, total, "开始分块润色")
    fallback = 0
    fallback_chars = 0          # 保留原文块的总字数（防止块数占比掩盖大块回退）
    first_fallback = ""
    with _RUN_LOCK:
        for i, ck in enumerate(chunks, 1):
            emit(i - 1, total, f"润色第 {i}/{total} 块")
            log(f"润色第 {i}/{len(chunks)} 块（{len(ck)} 字）")
            # 【修复 v2.12-p7】首块不再「整稿中止」。用户明确说过「花长时间
            # 生成后不能采用 = 白跑」，而 GLM-4-Flash 在长块下会稳定把
            # 3203 字压成 1248 字，首块必挂、后面再好的块也拿不到。
            # 现在任何一块不合格都只把**这一块**保留原文，其余块照常润色，
            # 结果一定返回；首块原因单独带回界面，提醒换模型或重跑。
            try:
                part = _polish_with_split(llm, ck)   # modified(v1.8):截断自愈
            except EchoOutput as exc:
                log(f"第 {i} 块复述提示词（{exc}），保留原文")
                part = ""
            except Exception as exc:
                # 【新增 v2.20】润色中途显卡掉线/显存不足：自动切 CPU 重载，
                # 只重跑这一块，前面已完成的块不丢。
                # 注入实例（模型对比）不在此回退，异常交给调用方标失败，避免换掉实例。
                if (not injected and getattr(llm, "_klcz_gpu_offload", False)
                        and DA.is_device_error(exc)):
                    DA.disable("llm", exc, log)
                    log("润色时显卡异常，已自动切回 CPU 并重跑当前块")
                    release()            # 里面会清哨兵并 close 旧 GPU 实例
                    llm = _ensure(log)
                    part = _polish_with_split(llm, ck)
                else:
                    raise
            okk, why = _sanity(ck, part)
            if not okk:
                if i == 1:
                    first_fallback = why
                fallback += 1
                fallback_chars += len(ck)
                # 单块出问题不拖垮整稿：这一块保留原文，宁可略生硬也不丢内容
                log(f"第 {i} 块未通过检查（{why}），保留原文")
                part = ck
            # 【新增 v2.4】块是人为切的，模型常把块尾客套句删掉。
            # 除最后一块外，块尾句由程序补回——这是分块引入的丢失，
            # 不该让用户逐块去找；原文真正的末句仍交给界面「补回原末句」，
            # 不静默补，红线闸门保持有效。
            tail = last_sentence(ck)
            if (i < len(chunks) and tail and not _tail_present(part, tail)):
                part = (part.rstrip() + "\n" + tail).strip()
                restored += 1
            parts.append(part)
            emit(i, total, f"第 {i}/{total} 块完成")
    emit(total, total, "合并与红线检查")
    out = "\n".join(p for p in parts if p)
    if not out.strip():
        raise RuntimeError("模型没有返回内容")
    m = find_model()
    # 【新增 v2.2】云端模型把这一稿的 token 用量与折算费用带回界面
    usage = llm.estimate() if hasattr(llm, "estimate") else None
    # 【新增 v2.13】云端润色再落一份累计账本（本地 llama.cpp 不计费、不记）。
    # 整包 try：记账写盘失败绝不能让十几分钟的润色结果丢掉。
    usage_total = None
    if usage:
        try:
            import usage_ledger as UL
            import cloud_llm as CL
            cfg = CL.load_config()
            UL.record(usage.get("usage") or {},
                      cost_cny=usage.get("cost_cny") or 0,
                      model=(getattr(llm, "model_name", None)
                             or cfg.get("model") or ""),
                      preset=cfg.get("preset") or "", backend="cloud",
                      calls=usage.get("calls") or 0)
            usage_total = UL.summary()
        except Exception:
            usage_total = None
    return {
        "source": text,
        "polished": out,
        "tail": last_sentence(text),
        "audit": audit(text, out),
        # 【新增 v2.13】出处核验明细，前端 diff 区据此标注"无原文依据"的句子
        "provenance": provenance(text, out),
        "diff": diff_ops(text, out),
        "chunks": len(chunks),
        "chunk_chars": limit,
        "tail_restored": restored,     # 【新增 v2.4】自动补回的块尾句数量
        "fallback_chunks": fallback,   # 【新增 v2.5】保留原文、未润色的块数
        # 【新增 v2.22】回退块字数占比：防止靠大量保留原文刷低语气词/幻觉指标
        "fallback_chars": fallback_chars,
        "fallback_char_ratio": round(min(
            1.0, fallback_chars / max(1, sum(len(c) for c in chunks))), 3),
        # 【新增 v2.12-p7】首块不合格的原因；空串表示首块正常。
        # 前端据此给更醒目的提示（首块往往是整稿最长、最容易概括的一块）。
        "first_chunk_fallback": first_fallback,
        "elapsed": round(time.time() - t0, 1),
        "model": model_label or getattr(llm, "model_name", None) or (m.name if m else ""),
        "backend": "cloud" if usage else "local",
        "usage": usage,
        "usage_total": usage_total,   # 【新增 v2.13】累计用量看板（仅云端）
    }


# ---------------------------------------------------------------- 审计

def must_keep_terms(src):
    """从项目术语表里取「原文中真的出现了」的术语当检查项。

    不硬编码清单：硬编码只对一份稿子有效，术语表才是项目里真正的真相源。

    【修复 v2.7】返回「可接受形式组」而不是扁平词表：
      · 热词 → ("药品经营质量管理规范",)，必须原样出现；
      · 简称 → ("医疗器械GMP", "医疗器械生产质量管理规范")，
        保留简称或展开成全称都算通过。
    原来两侧都当独立硬项，`医疗器械GMP=>…` 会把简称本身判成「丢失」，
    可模型按规则保留简称、根本不展开，硬红线永远不过、「采用」永远是灰的。
    """
    groups = []
    p = TERMS / "hotwords.txt"
    if p.exists():
        for ln in p.read_text(encoding="utf-8-sig").splitlines():
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            t = ln.split("|", 1)[0].strip()
            # 4 字以上才检查：「药品」「企业」这类太泛，留着是常识，不用盯
            if len(t) >= 4 and t in src:
                groups.append((t,))

    p = TERMS / "aliases.txt"
    if p.exists():
        for ln in p.read_text(encoding="utf-8-sig").splitlines():
            ln = ln.strip()
            if not ln or ln.startswith("#") or "=>" not in ln:
                continue
            short, _, full = ln.partition("=>")
            short, full = short.strip(), full.strip()
            forms = tuple(x for x in (short, full) if len(x) >= 4)
            if forms and any(x in src for x in forms):
                groups.append(forms)
    # 去重但保持稳定顺序
    seen, out = set(), []
    for g in groups:
        if g not in seen:
            seen.add(g)
            out.append(g)
    return out


def coverage(src, out):
    """按句检查原文被覆盖的比例。返回 (覆盖率, 丢失句子列表)。

    LLM 顺滑最危险的失败不是改错字，而是**整句漏掉**——PoC 里就丢了结尾，
    而术语/数字/长度四项全过，完全查不出来。这条是专门为它加的。

    【修改 v2.8】比对前先做数字/条款号归一化：模型把「第一百二十条」
    写成「第120条」时，逐字相似的句子会被判成 0% 覆盖，属于纯误报。
    """
    src_n, out_n = _norm_text(src), _norm_text(out)
    sents = [s.strip() for s in re.split(r"[。！？\n]", src_n) if len(s.strip()) >= 6]
    if not sents:
        return 1.0, []
    miss = [s for s in sents if _partial_ratio(s, out_n) < 70]
    return round(1 - len(miss) / len(sents), 2), miss


# 【新增 v2.13】出处核验：借鉴 vsum 的「摘要回查门」，按本项目场景适配。
# vsum 面向抽取式摘要，可以硬要求"要点必须是原文子串"；课理成章是整句顺滑
# 改写，提示词第 3 条明确允许改变句式与语序，照搬子串判定会把正常润色全判废。
# 因此这里反过来看两件事：**输出里有没有凭空多出来的事实**，以及
# **有没有整句在原文中找不到依据**。只标记、不删改，判断权仍交给使用者。
# 与 coverage() 正好互补：coverage 查"原文句子有没有被漏掉"（防漏），
# 这里查"输出句子有没有原文依据"（防增）。
PROVENANCE_MIN_LEN = 8       # 太短的应答句（"好的。"）不参与核验
PROVENANCE_UNVERIFIED = 40   # 与原文最佳句相似度低于此值，视为整句无依据
# 【新增 v2.21】对应原文块窗口半径：定位到最佳句后，在其前后各 3 句组成的
# 局部原文块里查依据（借鉴 Knuckles92/OpenWhisper 引用核验的「按源块核证」
# 思路，MIT；本仓库无 LICENSE，仅借鉴机制自行实现）。
# 取舍：为什么不一刀切只在单句里查？提示词允许跨句合并与调整语序，单句窗口
# 会把正常的相邻句合并误判成无依据；而整稿全局窗口又太宽，别的段落里同名的
# 数字会被当成依据。前后各 3 句（最多 7 句）能覆盖跨句合并，又挡住跨段串号。
PROVENANCE_LOCAL_RADIUS = 3


def _source_sha256(src: str) -> str:
    """原稿指纹：统一 strip 后与 polish() 入口保持一致，避免首尾空白误判过期。"""
    return hashlib.sha256((src or "").strip().encode("utf-8")).hexdigest()


def provenance_is_stale(pv: dict, current_src: str) -> bool:
    """原稿改动后旧出处核验结果即过期（stale）。旧版无指纹的结果不硬判。"""
    fp = (pv or {}).get("source_sha256")
    return bool(fp) and fp != _source_sha256(current_src)


def _text_nums_set(text: str) -> set:
    """数字归一化集合（与 v2.13 全局口径完全一致，供全局与局部窗口共用）。"""
    prep = _prep_numbers(text or "")
    nums = set(_norm_num(t) for t in NUM_RE.findall(prep))
    for m in re.findall(r"[〇零一二三四五六七八九十百千两]{2,}", prep):
        v = _cn_int(m)
        if v is not None:
            nums.add(f"{v:g}")
    return nums


def _text_cls_set(text: str) -> set:
    return set(_norm_clause(t) for t in CLAUSE_RE.findall(_prep_numbers(text or "")))


def provenance(src: str, out: str) -> dict:
    """逐句核验讲稿的原文依据，返回机器可读明细。

    · added_numbers / added_clauses：**确定性信号**。用 audit 同一套归一化
      （中文数字、条款号、百分比）比较集合，输出里凭空出现的数字或条款号
      在药品监管语境下最危险（"检查了 350 家"被写成"检查了 500 家"），
      归一化后仍对不上就一定是新增，不是写法差异。
    · unverified：**弱信号**。改写幅度大时 3-gram 覆盖率天然偏低，所以阈值
      压到 40。【v2.21 调整】先在原文找最佳锚点句，再只在「该锚点前后各 3 句
      组成的对应原文块」里查片段依据（_partial_ratio 底层为 rapidfuzz 或
      3-gram 覆盖率），避免跨段串号被整稿比对掩盖、跨句合并被单句误伤。
    · local_added_numbers / local_added_clauses：【v2.21 新增】对已经在局部
      原文块找到锚点（local_sim >= 40）的句子，核对其数字/条款是否也出现在
      **该局部原文块**内——防止模型把第 20 段的「500 家」挪用到第 2 段。
      找不到原文锚点的句子已计入 unverified，不再重复刷局部数字告警。
    · source_sha256 / stale：原稿 sha256 指纹；当次结果对应当次原稿恒为
      stale=False，之后原稿一旦修改由 provenance_is_stale() / 前端判过期。
    """
    src_n, out_n = _norm_text(src), _norm_text(out)
    s_nums = _text_nums_set(src)
    o_nums = [_norm_num(t) for t in NUM_RE.findall(_prep_numbers(out))]
    s_cl = _text_cls_set(src)
    o_cl = [_norm_clause(t) for t in CLAUSE_RE.findall(_prep_numbers(out))]
    added_numbers = [t for t in dict.fromkeys(o_nums) if t not in s_nums]
    added_clauses = [t for t in dict.fromkeys(o_cl) if t not in s_cl]

    s_sents = [s.strip() for s in re.split(r"[。！？\n]", src_n)
               if len(s.strip()) >= 6]
    # 与 s_sents 逐条同下标的原文句（用于在局部窗口里算数字/条款集合）
    s_raw_pairs = [s.strip() for s in re.split(r"[。！？\n]", src or "")
                   if len(_norm_text(s).strip()) >= 6]
    if len(s_raw_pairs) != len(s_sents):
        s_raw_pairs = s_sents          # 防御极端切分差异：退化为归一化句
    o_sents = [s.strip() for s in re.split(r"[。！？\n]", out_n)
               if len(s.strip()) >= PROVENANCE_MIN_LEN]
    o_raw_sents = [s.strip() for s in re.split(r"[。！？\n]", out or "")
                   if len(_norm_text(s).strip()) >= PROVENANCE_MIN_LEN]
    if len(o_raw_sents) != len(o_sents):
        o_raw_sents = o_sents

    unverified = []
    local_nums, local_cls = [], []
    for idx_o, s in enumerate(o_sents):
        if not s_sents:
            best_j, local_sim = -1, 0.0
        else:
            scores = [_partial_ratio(s, t) for t in s_sents]
            best_j = max(range(len(scores)), key=lambda j: scores[j])
            lo = max(0, best_j - PROVENANCE_LOCAL_RADIUS)
            hi = min(len(s_sents), best_j + PROVENANCE_LOCAL_RADIUS + 1)
            local_sim = _partial_ratio(s, "。".join(s_sents[lo:hi]))
        if best_j < 0 or local_sim < PROVENANCE_UNVERIFIED:
            unverified.append(s[:40])
            continue
        # 已锚定在原文局部块：再核对该块内的数字与条款号
        lo = max(0, best_j - PROVENANCE_LOCAL_RADIUS)
        hi = min(len(s_sents), best_j + PROVENANCE_LOCAL_RADIUS + 1)
        raw_block = "。".join(s_raw_pairs[lo:hi])
        bn, bc = _text_nums_set(raw_block), _text_cls_set(raw_block)
        for t in dict.fromkeys(_norm_num(x) for x in
                              NUM_RE.findall(_prep_numbers(o_raw_sents[idx_o]))):
            # 只核 ≥2 位数或百分比：单字中文「三个」写成「3 个」时「三」不参与
            # 中文串折算，把一位数放进来会稳定误报；条款号无此问题，全量核。
            core = t.rstrip("%")
            if not ("%" in t or len(core) >= 2):
                continue
            if t not in bn and t not in local_nums:
                local_nums.append(t)
        for t in dict.fromkeys(_norm_clause(x) for x in
                              CLAUSE_RE.findall(_prep_numbers(o_raw_sents[idx_o]))):
            if t not in bc and t not in local_cls:
                local_cls.append(t)
    return {
        "total": len(o_sents),
        "unverified": unverified[:20],
        "unverified_count": len(unverified),
        "ratio": round(len(unverified) / max(1, len(o_sents)), 3),
        "added_numbers": added_numbers[:8],
        "added_clauses": added_clauses[:8],
        # 【新增 v2.21】局部块核对与指纹（均为附加字段，旧前端读取不受影响）
        "local_added_numbers": local_nums[:8],
        "local_added_clauses": local_cls[:8],
        "source_sha256": _source_sha256(src),
        "source_len": len((src or "").strip()),
        "stale": False,
    }


# ---------------------------------------------------------------- 红线
# 【新增 v2.8】数字 / 条款号的归一化比对。
# 模型常把「第一百二十条」写成「第120条」、「百分之九十八点五」写成「98.5%」、
# 「二零二六年」写成「2026年」——语义完全没变，旧实现按字符串比对必然判成
# 「改动了数字」，于是好稿子被挡在采用门外。这里先归一化再比集合。
_CN_DIGIT = {"〇": 0, "零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
             "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_CN_UNIT = {"十": 10, "百": 100, "千": 1000}
YEAR_CN_RE = re.compile(r"[〇零一二三四五六七八九]{4}年")


def _cn_int(s):
    """中文数字转整数（支持 十/百/千）；无法解析返回 None。"""
    if not s:
        return None
    if s.isdigit():
        return int(s)
    total = num = 0
    for ch in s:
        if ch in _CN_DIGIT:
            num = _CN_DIGIT[ch]
        elif ch in _CN_UNIT:
            total += (num or 1) * _CN_UNIT[ch]
            num = 0
        else:
            return None
    return total + num


def _prep_numbers(text):
    """把「二零二六年」这类中文年份先换成阿拉伯数字，便于统一比对。"""
    def rep(m):
        return "".join(str(_CN_DIGIT[c]) for c in m.group(0)[:4]) + "年"
    return YEAR_CN_RE.sub(rep, text or "")


def _norm_num(tok):
    tok = (tok or "").strip().replace("％", "%")
    if tok.startswith("百分之"):
        body = tok[3:].rstrip("%")
        if "点" in body:
            a, _, b = body.partition("点")
            iv, fv = _cn_int(a), _cn_int(b)
            return f"{iv}.{fv}%" if iv is not None and fv is not None else tok
        iv = _cn_int(body)
        return f"{iv}%" if iv is not None else tok
    if tok.endswith("%"):
        try:
            return f"{float(tok[:-1]):g}%"
        except ValueError:
            return tok
    try:
        return f"{float(tok):g}"
    except ValueError:
        return tok


def _norm_clause(tok):
    m = re.match(r"第(.+?)([条款项章节编])$", tok or "")
    if not m:
        return tok
    n = _cn_int(m.group(1))
    return f"第{n}{m.group(2)}" if n is not None else tok


def _norm_text(text):
    """整段文本的数字归一化，用于「是否漏句」这类相似度比对。

    只做三种确定等价的替换：中文年份→阿拉伯、条款号→阿拉伯、百分比→小数。
    不做通用中文数字转换（「三百五十家」这种没有可靠边界，宁可不转）。
    """
    t = _prep_numbers(text)
    t = CLAUSE_RE.sub(lambda m: _norm_clause(m.group(0)), t)
    t = NUM_RE.sub(lambda m: _norm_num(m.group(0)), t)
    return t


def _item(pass_, level, note, hard=None):
    """一条检查结果。level：block=拦住不让采用 / warn=可确认后采用 / info=参考。"""
    return {"pass": bool(pass_), "level": level,
            "hard": bool(level != "info" if hard is None else hard),
            "note": note}


def audit(src, out):
    """红线检查。返回 {项: {pass, level, hard, note}}，保持顺序供前端直接渲染。

    【v2.8 放宽】原来五项全部 hard，任一不过就禁用「采用」——用户实测
    「跑了二十分钟，最后不给采用」，等于白做。现在分三级：
      block：只有「输出严重截断 / 整段复述」这类真的不能用的稿子才拦；
      warn ：术语、条款号、数字、末句、长度——提示待复核，可二次确认后采用；
      info ：覆盖率、残留口语，只作参考。
    不放弃检查，只把「否决权」收窄到真·废稿，判断权还给使用者。
    """
    res = {}

    terms = must_keep_terms(src)
    # 【修改 v2.7】每组允许多种可接受写法（简称 / 全称），命中任一即算保留
    lost = ["／".join(g) for g in terms if not any(x in out for x in g)]
    miss_ratio = len(lost) / max(1, len(terms))
    res["术语保留"] = _item(
        not lost, "block" if miss_ratio > 0.5 else "warn",
        ("原文未命中术语表词条，跳过" if not terms else
         f"{len(terms)} 条全部保留") if not lost
        else f"{len(terms)} 条里丢了 {len(lost)} 条：" + "、".join(lost[:6]))

    sc = [_norm_clause(t) for t in CLAUSE_RE.findall(_prep_numbers(src))]
    oc = [_norm_clause(t) for t in CLAUSE_RE.findall(_prep_numbers(out))]
    same = sorted(sc) == sorted(oc)
    res["条款号保留"] = _item(
        same, "warn",
        ("原文没有条款号，跳过" if not sc else f"{len(sc)} 处一致") if same
        else f"{len(sc)} → {len(oc)}：" + "、".join(sorted(set(sc) - set(oc))[:4]))

    sn = [_norm_num(t) for t in NUM_RE.findall(_prep_numbers(src))]
    on = set(_norm_num(t) for t in NUM_RE.findall(_prep_numbers(out)))
    # 【v2.8】只查「原文的数字有没有被打丢/改掉」：模型把中文数字写成阿拉伯
    # 数字会凭空多出 token（第一百二十条 → 第120条），多出来的不算错。
    missing = [t for t in dict.fromkeys(sn) if t not in on]
    res["数字保留"] = _item(
        not missing, "warn",
        ("原文没有数字，跳过" if not sn else f"{len(sn)} 处一致") if not missing
        else f"原文 {len(sn)} 处，结果缺：" + "、".join(missing[:4]))

    cov, miss = coverage(src, out)
    sents = [s.strip() for s in re.split(r"[。！？\n]", _norm_text(src)) if len(s.strip()) >= 6]
    if sents:
        last = sents[-1]
        keep = _partial_ratio(last, _norm_text(out)) >= 60
        res["末句保留"] = _item(keep, "warn",
                               "保留" if keep else f"疑似被删：{last[:18]}")
    else:
        # modified(v1.8) 新增:原文过短（一句话不到 6 字）时也要给出这一项。
        res["末句保留"] = _item(True, "warn", "原文过短，跳过")

    ratio = len(out) / max(1, len(src))
    if ratio < 0.4 or ratio > 1.8:
        res["长度合理"] = _item(False, "block",
                               f"{len(src)} → {len(out)} 字（{ratio:.2f}×），"
                               "疑似严重截断或复述提示词", hard=True)
    else:
        res["长度合理"] = _item(
            0.6 <= ratio <= 1.25, "warn" if ratio < 0.6 or ratio > 1.25 else "info",
            f"{len(src)} → {len(out)} 字（{ratio:.2f}×）", hard=True)

    # 以下两项只作参考：LLM 会重组句子，覆盖率低不必然等于丢内容；
    # 残留口语是规则层删不掉的（「这个/那个」后面跟名词，删了不通），
    # 正是 LLM 的增量所在，不该反过来当失败。
    res["内容覆盖（参考）"] = _item(
        cov >= 0.6, "info",
        f"{cov * 100:.0f}%" + (
            "；改写较大：" + "；".join(m[:12] for m in miss[:2]) if miss else ""))
    left = [f for f in FILLERS if f in out]
    res["残留口语（参考）"] = _item(
        not left, "info", "无" if not left else "仍有：" + "、".join(left))

    # 【新增 v2.13】出处核验（防新增信息）。刻意给 hard=False：这是"待复核"
    # 提示，不是否决项——提示词允许用户改变句式，相似度低不等于编造，
    # 不能像 v2.8 之前那样把「采用」按钮重新变灰。
    pv = provenance(src, out)
    facts = pv["added_numbers"] + pv["added_clauses"]
    # 【v2.21】局部原文块里查不到的数字/条款（跨段挪用）也提示复核，仍 hard=False
    local_facts = (pv.get("local_added_numbers", []) + pv.get("local_added_clauses", []))
    local_only = [t for t in local_facts if t not in facts]
    weak = pv["ratio"] > 0.15 and pv["total"] >= 5
    fail = bool(facts or local_only or weak)
    bits = []
    if facts:
        bits.append("疑似新增：" + "、".join(facts[:5]))
    if local_only:
        bits.append("对应原文段未见：" + "、".join(local_only[:5]))
    if weak:
        bits.append(f"{pv['unverified_count']}/{pv['total']} 句找不到原文依据")
    res["出处核验（防新增）"] = _item(
        not fail, "warn" if fail else "info",
        "；".join(bits) if bits else
        f"{pv['total']} 句均有原文依据，无新增数字/条款号",
        hard=False)
    return res


def blocked(audit_result):
    """所有「非参考项」里没过关的原因，供前端逐条展示。"""
    return [f"{k}：{v['note']}" for k, v in audit_result.items()
            if v.get("hard") and not v.get("pass")]


def blocking(audit_result):
    """真正的否决项（会禁用「采用」）。只有严重截断 / 整篇复述会进来。"""
    return [f"{k}：{v['note']}" for k, v in audit_result.items()
            if v.get("level") == "block" and not v.get("pass")]


def warnings(audit_result):
    """待复核项：允许采用，但需要用户再确认一次。"""
    return [f"{k}：{v['note']}" for k, v in audit_result.items()
            if v.get("level") == "warn" and not v.get("pass")]


# ---------------------------------------------------------------- diff

def diff_ops(before, after):
    """**句级**差异，不是行级。

    讲稿润色会把十几行合并成整段，行级 diff 就退化成一个巨大的 replace，
    界面上看不出到底改了哪几句。这里按句末标点切分后再对齐，才能逐句对照。

    （v1.3 双轨对照用的 asr_providers.diff_ops 是行级，那个场景下整理稿
    和原文行数接近，行级更直观；这里是重写，语义不同，所以单写。）
    """
    import difflib

    def sents(t):
        return [s for s in re.split(r"(?<=[。！？；!?;\n])", t or "") if s.strip()]

    a, b = sents(before), sents(after)
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    return [{"op": op,
             "before": "".join(a[i1:i2]).strip(),
             "after": "".join(b[j1:j2]).strip()}
            for op, i1, i2, j1, j2 in sm.get_opcodes()]


# ---------------------------------------------------------------- 自检

if __name__ == "__main__":
    print("模型可用:", available())
    demo = ("那么我们说，嗯，这个两品一械的监管，啊，主要依据是药品管理法第一百二十条。\n"
            "就是说，二零二六年我们检查了三百五十家零售药店，合格率百分之九十八点五。\n"
            "那今天就到这里，谢谢大家。")
    chunks = chunk_text(demo)
    print(f"分块：{len(chunks)} 块 → {[len(c) for c in chunks]}")
    r = audit(demo, demo)
    for k, v in r.items():
        print(f"  {'✓' if v['pass'] else '✗'} {k}: {v['note']}")
    # 故意删掉末句，验证闸门能拦住
    bad = "\n".join(demo.splitlines()[:2])
    print("\n删掉末句后：", blocked(audit(demo, bad)) or "没拦住（有问题）")
