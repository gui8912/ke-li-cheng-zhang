#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""课理成章 · 算力设备自适应（v2.20）

有显卡优先显卡；显卡不稳定（驱动丢失、显存不足、后端报错）时自动回退 CPU，
不中断正在进行的转写 / 润色，也不用手工改配置。

设计要点：
1. 只探测，不加载模型权重；探测结果缓存 60 秒，避免反复 import 大包。
2. ASR 走 torch（cuda → xpu → dml），本地润色走 llama_cpp 的 GPU offload
   （Vulkan / CUDA / SYCL 构建由 llama_supports_gpu_offload() 回答）。
3. 当前 Python 环境若是 CPU 版 torch / llama-cpp-python，本模块诚实返回 cpu，
   不会假装能用 A770；装好对应 GPU 后端后无需改代码即自动生效。
4. 显卡异常进黑名单并冷却（首轮 30 分钟，连续失败指数退避，上限 24 小时），
   期间一律 CPU，避免驱动不稳时反复踩雷；冷却后自动重试一次，恢复可自愈。
   冷却状态与连续失败次数持久化到 config/device_state.json，**重启后仍生效**。
5. 进程级保护：GPU 加载 / 推理期间写 config/device_inflight.json 哨兵（记 PID），
   正常结束或正常退出（atexit）清除；若显卡驱动把进程直接带崩，下次启动发现
   哨兵 PID 已死即判定「上次 GPU 阶段异常退出」，自动记冷却并先走 CPU。
   另一个进程仍在跑 GPU（PID 存活）不会误判。
6. 偏好可写 config/device.json（auto / cpu / gpu），也可用 ASR_DEVICE_PREFER
   环境变量覆盖；API /api/device/reset 可立即重新探测并清冷却与退避计数。
"""
import atexit
import json
import os
import re
import threading
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
PREF_FILE = BASE / "config" / "device.json"
STATE_FILE = BASE / "config" / "device_state.json"       # 【新增 v2.20】持久化冷却 / 退避
INFLIGHT_FILE = BASE / "config" / "device_inflight.json"  # 【新增 v2.20】GPU 阶段哨兵

# 【新增 v2.20】让 Intel XPU 的 SYCL 内核编译结果落盘复用，
# 首次调用 XPU 的 JIT 编译约 30 秒，持久化缓存后跨进程不再重编译。
# 必须在 import torch 之前设置；D 盘空间充足，避免占 C 盘。
os.environ.setdefault("SYCL_CACHE_PERSISTENT", "1")
if not os.environ.get("SYCL_CACHE_DIR"):
    _sycl_dir = Path(os.environ.get("ASR_MODEL_ROOT") or r"D:\AI\models") / "sycl_cache"
    try:
        _sycl_dir.mkdir(parents=True, exist_ok=True)
        os.environ["SYCL_CACHE_DIR"] = str(_sycl_dir)
    except Exception:
        pass

# auto=有卡优先卡，cpu=强制 CPU，gpu=优先卡（不可用时仍回退 CPU）
VALID_PREFER = ("auto", "cpu", "gpu")
COOLDOWN_SEC = float(os.environ.get("ASR_GPU_COOLDOWN_SEC") or 1800)
COOLDOWN_MAX_SEC = 86400.0          # 连续失败退避上限 24 小时
PROBE_TTL_SEC = 60.0

# 明确的显卡/加速后端故障特征。刻意不收 "error" / "failed" 这类泛词，
# 也排除文件缺失 / 导入失败，避免把普通异常误判成显卡不稳而错杀 GPU。
# 【修改 v2.20】"oom" 加词边界：原来裸 oom 会命中 room / zoom 这类普通单词；
# MemoryError（宿主内存不足）在 is_device_error 里单独排除。
_DEVICE_ERROR_RE = re.compile(
    r"(cuda|cublas|cudnn|nccl|nvml|gpu\s*out\s*of\s*memory|out\s*of\s*memory|"
    r"\boom\b|xpu|sycl|oneapi|level\s*zero|directml|\bdml\b|vulkan|vk_error|"
    r"ggml_backend|ggml_vk|device\s*lost|illegal\s*memory\s*access|"
    r"accelerator|gpu\s*device|graphics\s*driver|no\s*compatible\s*gpu)",
    re.I,
)
_NON_DEVICE_EXC = (FileNotFoundError, ImportError, ModuleNotFoundError,
                   ValueError, KeyError, TypeError)

_LOCK = threading.RLock()       # 【新增 v2.20】探测 / 冷却 / 哨兵读写共用可重入锁
_BAD = {}                       # kind -> {"reason", "at": monotonic, "until_epoch"}
_CRASH_HITS = {}                # kind -> 连续失败次数（持久化，用于指数退避）
_FALLBACKS = {"asr": 0, "llm": 0}
_PROBE = None                   # 最近一次探测结果
_PROBE_AT = 0.0
_VK_CONFIGURED = False


def _note(msg, log=None):
    if callable(log):
        log(msg)
    else:
        print(f"[device] {msg}", flush=True)


def _atomic_write(path: Path, data: dict) -> None:
    """小 JSON 原子落盘（写 .tmp 再 replace）；失败静默，状态文件不该拖垮业务。"""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, ensure_ascii=False)
        os.replace(tmp, path)
    except Exception:
        pass


def _load_json(path: Path) -> dict:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def configure_vulkan_gpu(log=None) -> str:
    """在导入 llama_cpp 前锁定独显，避免 Vulkan 默认选中核显设备 0。

    本机实测 Vulkan 枚举顺序：0 = Intel(R) Graphics（核显），1 = Arc A770（独显）。
    不用 ctypes 另开 Vulkan instance 枚举——第二个 loader 与 llama.cpp 的
    ggml-vulkan 同进程会 access violation；改为按 torch.xpu 识别到 Intel Arc
    独显后锁定索引 1，可用 ASR_VK_DEVICE / GGML_VK_VISIBLE_DEVICES 覆盖。
    """
    global _VK_CONFIGURED
    with _LOCK:
        if _VK_CONFIGURED:
            return str(os.environ.get("GGML_VK_VISIBLE_DEVICES") or "")
        _VK_CONFIGURED = True
        manual = os.environ.get("ASR_VK_DEVICE") or os.environ.get("GGML_VK_VISIBLE_DEVICES")
        if manual is not None and str(manual).strip() != "":
            return str(manual).strip()
        try:
            import torch
            name = torch.xpu.get_device_name(0) if torch.xpu.is_available() else ""
        except Exception:
            name = ""
        if any(k in name.lower() for k in ("a770", "arc")):
            os.environ["GGML_VK_VISIBLE_DEVICES"] = "1"
            _note("锁定 Vulkan 独显 [1]（跳过核显 0）", log)
            return "1"
        return ""


def get_prefer() -> str:
    """读取算力偏好：环境变量 > config/device.json > auto。"""
    env = str(os.environ.get("ASR_DEVICE_PREFER") or "").strip().lower()
    if env in VALID_PREFER:
        return env
    try:
        raw = PREF_FILE.read_text(encoding="utf-8").strip()
        try:
            val = str(json.loads(raw).get("prefer") or "auto").strip().lower()
        except Exception:
            val = raw.strip().lower()      # 兼容手写成纯文本 "cpu" 的情况
        if val in VALID_PREFER:
            return val
    except Exception:
        pass
    return "auto"


def set_prefer(value: str) -> str:
    """保存算力偏好（仅接受 auto / cpu / gpu）。"""
    val = str(value or "").strip().lower()
    if val not in VALID_PREFER:
        raise ValueError("算力模式只支持 auto / cpu / gpu")
    PREF_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(PREF_FILE, "w", encoding="utf-8", newline="\n") as f:
        f.write('{"prefer": "' + val + '"}\n')
    return val


def is_device_error(exc) -> bool:
    """判断异常是否属于「显卡 / 加速后端不稳定」，用于触发自动回退。"""
    if exc is None:
        return False
    # 【修改 v2.20】MemoryError 是宿主内存不足，不是显卡问题：
    # 误判会白白把 GPU 拉黑 30 分钟且回退 CPU 也解决不了内存不足。
    if isinstance(exc, (_NON_DEVICE_EXC, MemoryError)):
        return False
    seen = set()
    cur = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        text = f"{type(cur).__name__} {cur}"
        if _DEVICE_ERROR_RE.search(text):
            return True
        cur = getattr(cur, "__cause__", None) or getattr(cur, "__context__", None)
    return False


def _torch_backend():
    """轻量探测 torch 加速后端。只查可用性，不分配显存、不加载权重。"""
    try:
        import torch
    except Exception as exc:
        return {"backend": "cpu", "device": "cpu", "name": "", "vram_gb": 0.0,
                "available": False, "reason": f"未安装 torch：{exc.__class__.__name__}"}
    if getattr(torch, "cuda", None) is not None:
        try:
            if torch.cuda.is_available():
                try:
                    name = torch.cuda.get_device_name(0)
                    vram = round(torch.cuda.get_device_properties(0).total_memory / 1024 ** 3, 1)
                except Exception:
                    name, vram = "CUDA GPU", 0.0
                return {"backend": "cuda", "device": "cuda:0", "name": name,
                        "vram_gb": vram, "available": True, "reason": ""}
        except Exception as exc:
            return {"backend": "cpu", "device": "cpu", "name": "", "vram_gb": 0.0,
                    "available": False, "reason": f"CUDA 探测异常：{exc}"}
    if getattr(torch, "xpu", None) is not None:
        try:
            if torch.xpu.is_available():
                try:
                    name = torch.xpu.get_device_name(0)
                    vram = round(torch.xpu.get_device_properties(0).total_memory / 1024 ** 3, 1)
                except Exception:
                    name, vram = "Intel XPU", 0.0
                return {"backend": "xpu", "device": "xpu:0", "name": name,
                        "vram_gb": vram, "available": True, "reason": ""}
        except Exception as exc:
            return {"backend": "cpu", "device": "cpu", "name": "", "vram_gb": 0.0,
                    "available": False, "reason": f"XPU 探测异常：{exc}"}
    try:
        import torch_directml
        torch_directml.device()
        return {"backend": "dml", "device": "dml", "name": "DirectML GPU",
                "vram_gb": 0.0, "available": True, "reason": ""}
    except Exception:
        pass
    # torch 2.12+ 有统一的 accelerator 探测，可作为补充
    try:
        acc = getattr(torch, "accelerator", None)
        if acc is not None and acc.is_available():
            d = acc.device()
            return {"backend": str(d.type), "device": str(d), "name": "",
                    "vram_gb": 0.0, "available": True, "reason": ""}
    except Exception:
        pass
    return {"backend": "cpu", "device": "cpu", "name": "", "vram_gb": 0.0,
            "available": False, "reason": "torch 为 CPU 构建，或显卡驱动未提供加速后端"}


def _llm_backend():
    """探测 llama_cpp 是否带 GPU offload 能力（Vulkan / CUDA / SYCL）。"""
    vk_index = configure_vulkan_gpu()      # 必须在导入 llama_cpp 之前锁定独显
    try:
        import llama_cpp
    except Exception as exc:
        return {"backend": "cpu", "device": "cpu", "name": "", "vram_gb": 0.0,
                "vk_index": vk_index,
                "available": False, "reason": f"未安装 llama-cpp-python：{exc.__class__.__name__}"}
    try:
        ok = bool(llama_cpp.llama_supports_gpu_offload())
    except Exception as exc:
        return {"backend": "cpu", "device": "cpu", "name": "", "vram_gb": 0.0,
                "vk_index": vk_index,
                "available": False, "reason": f"GPU offload 探测异常：{exc}"}
    if ok:
        return {"backend": "gpu_offload", "device": "gpu", "name": "llama.cpp GPU",
                "vram_gb": 0.0, "vk_index": vk_index,
                "available": True, "reason": ""}
    return {"backend": "cpu", "device": "cpu", "name": "", "vram_gb": 0.0,
            "vk_index": vk_index,
            "available": False, "reason": "llama-cpp-python 为 CPU 构建（需 Vulkan / CUDA / SYCL 版）"}


def probe(refresh: bool = False) -> dict:
    """返回 ASR / LLM 两类后端探测结果，带 60 秒缓存（并发串行化）。"""
    global _PROBE, _PROBE_AT
    with _LOCK:
        now = time.monotonic()
        if _PROBE is not None and not refresh and now - _PROBE_AT < PROBE_TTL_SEC:
            return _PROBE
        try:
            asr = _torch_backend()
        except Exception as exc:
            asr = {"backend": "cpu", "device": "cpu", "name": "", "available": False,
                   "vram_gb": 0.0, "reason": f"探测失败：{exc}"}
        try:
            llm = _llm_backend()
        except Exception as exc:
            llm = {"backend": "cpu", "device": "cpu", "name": "", "available": False,
                   "vram_gb": 0.0, "reason": f"探测失败：{exc}"}
        _PROBE = {"asr": asr, "llm": llm, "checked_at": time.time()}
        _PROBE_AT = now
        return _PROBE


# ---------------------------------------------------------------- 冷却 / 退避 / 哨兵

def _load_state() -> None:
    """把持久化的冷却与连续失败计数读回内存（未过期才读）。"""
    now = time.time()
    mono = time.monotonic()
    with _LOCK:
        data = _load_json(STATE_FILE)
        for k, v in (data.get("hits") or {}).items():
            if isinstance(v, (int, float)) and v > 0:
                _CRASH_HITS[k] = int(v)
        for k, v in (data.get("bad") or {}).items():
            if not isinstance(v, dict):
                continue
            # 【修复 v2.23】until 可能是外部编辑坏的非数字串，float() 抛 ValueError
            # 会在 import 期把整个服务带崩；坏条目跳过即可，不影响其余冷却记录。
            try:
                until = float(v.get("until") or 0)
            except (TypeError, ValueError):
                continue
            if until > now:
                _BAD[k] = {"reason": str(v.get("reason") or "历史 GPU 异常")[:300],
                           "at": mono - (until - now), "until_epoch": until}


def _save_state() -> None:
    now = time.time()
    with _LOCK:
        data = {
            "bad": {k: {"until": float(v.get("until_epoch") or 0),
                        "reason": v.get("reason", "")}
                    for k, v in _BAD.items()
                    if float(v.get("until_epoch") or 0) > now},
            "hits": {k: int(v) for k, v in _CRASH_HITS.items() if int(v) > 0},
            "saved_at": now,
        }
        _atomic_write(STATE_FILE, data)


def _cooldown_for(kind: str) -> float:
    """首轮 COOLDOWN_SEC，连续失败指数退避（×2^(hits-1)），封顶 24 小时。"""
    base = max(0.0, COOLDOWN_SEC)
    hits = int(_CRASH_HITS.get(kind) or 0)
    if hits > 1:
        base = min(COOLDOWN_MAX_SEC, base * (2 ** min(hits - 1, 8)))
    return base


def is_disabled(kind: str) -> bool:
    """黑名单里的 GPU 是否仍在冷却期；到期自动放行重试。"""
    with _LOCK:
        item = _BAD.get(kind)
        if not item:
            return False
        until = float(item.get("until_epoch") or 0)
        if until <= time.time():
            _BAD.pop(kind, None)
            _save_state()
            return False
        return True


def disable(kind: str, reason: str, log=None) -> None:
    """记录一次显卡异常，后续自动走 CPU 直到冷却结束；连续失败会延长冷却。"""
    with _LOCK:
        _CRASH_HITS[kind] = int(_CRASH_HITS.get(kind) or 0) + 1
        cd = _cooldown_for(kind)
        _BAD[kind] = {"reason": str(reason)[:300], "at": time.monotonic(),
                      "until_epoch": time.time() + cd}
        _FALLBACKS[kind] = _FALLBACKS.get(kind, 0) + 1
        _save_state()
    mins = int(cd // 60)
    _note(f"{kind} 显卡异常，已自动切回 CPU（{str(reason)[:160]}；冷却约 {mins} 分钟）", log)


def note_success(kind: str) -> None:
    """【新增 v2.20】GPU 阶段成功一次：连续失败计数归零，解除退避。"""
    with _LOCK:
        if _CRASH_HITS.get(kind):
            _CRASH_HITS[kind] = 0
            _save_state()


def _pid_alive(pid: int) -> bool:
    """Windows 下判断 PID 是否存活。不能用 os.kill(pid, 0)：Windows 的 os.kill
    会调 TerminateProcess，直接把人进程杀掉。"""
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, int(pid))   # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        try:
            code = ctypes.c_ulong(0)
            if k32.GetExitCodeProcess(h, ctypes.byref(code)):
                return code.value == 259                 # STILL_ACTIVE
            return True
        finally:
            k32.CloseHandle(h)
    except Exception:
        return False


def mark_inflight(kind: str, detail: str = "") -> None:
    """【新增 v2.20】GPU 加载/推理前写哨兵（记当前 PID）。进程被驱动带崩时
    来不及清理，下次启动据此判定上次 GPU 阶段异常退出。"""
    with _LOCK:
        data = _load_json(INFLIGHT_FILE)
        data[kind] = {"pid": os.getpid(), "at": time.time(), "detail": str(detail)[:120]}
        _atomic_write(INFLIGHT_FILE, data)


def clear_inflight(kind: str) -> None:
    """GPU 阶段结束（无论成功或已识别为 Python 异常）清掉该 kind 的哨兵。"""
    with _LOCK:
        data = _load_json(INFLIGHT_FILE)
        if kind in data:
            data.pop(kind, None)
            if data:
                _atomic_write(INFLIGHT_FILE, data)
            else:
                try:
                    INFLIGHT_FILE.unlink()
                except Exception:
                    pass


def _clear_all_inflight() -> None:
    """正常退出（atexit）时清哨兵：停机不算 GPU 崩溃。强杀/崩溃不执行 atexit。"""
    try:
        INFLIGHT_FILE.unlink()
    except Exception:
        pass


def _recover_inflight(log=None) -> None:
    """启动时检查上次是否在 GPU 阶段异常退出；只认「PID 已死」的哨兵。

    另一个进程（如服务在跑 + 同机 CLI 转写）的哨兵 PID 仍存活，不误判、不删除。
    """
    with _LOCK:
        data = _load_json(INFLIGHT_FILE)
        changed = False
        for kind, v in list(data.items()):
            if kind not in ("asr", "llm") or not isinstance(v, dict):
                data.pop(kind, None)
                changed = True
                continue
            # 【修复 v2.23】pid 可能是外部编辑坏的非数字串，int() 抛 ValueError
            # 会在 import 期把服务带崩；坏 pid 一律当「进程已死」走恢复逻辑。
            try:
                pid = int(v.get("pid") or 0)
            except (TypeError, ValueError):
                pid = 0
            if _pid_alive(pid):
                continue
            data.pop(kind, None)
            changed = True
            reason = "上次进程在 GPU 阶段异常退出（疑似显卡驱动崩溃）"
            _CRASH_HITS[kind] = int(_CRASH_HITS.get(kind) or 0) + 1
            cd = _cooldown_for(kind)
            _BAD[kind] = {"reason": reason, "at": time.monotonic(),
                          "until_epoch": time.time() + cd}
            _FALLBACKS[kind] = _FALLBACKS.get(kind, 0) + 1
            _note(f"{kind} {reason}，先走 CPU，约 {int(cd // 60)} 分钟后重试显卡", log)
            _save_state()
        if changed:
            if data:
                _atomic_write(INFLIGHT_FILE, data)
            else:
                try:
                    INFLIGHT_FILE.unlink()
                except Exception:
                    pass


def reset(kind: str = None, log=None) -> dict:
    """清除黑名单 / 退避计数并立即重新探测（用户手动「重新检测显卡」）。"""
    with _LOCK:
        if kind in (None, "", "all"):
            _BAD.clear()
            _CRASH_HITS.clear()
        else:
            _BAD.pop(kind, None)
            _CRASH_HITS.pop(kind, None)
        _save_state()
    return probe(refresh=True)


# ---------------------------------------------------------------- 选设备

def resolve_asr(device: str = None, log=None) -> tuple:
    """决定 ASR 实际设备，返回 (device_str, meta)。

    device 传具体值（如 "cuda:0"）时尊重显式指定；None / "" / "auto" 走自适应。
    """
    info = probe()["asr"]
    explicit = str(device or "").strip()
    if explicit and explicit.lower() not in ("auto", "default"):
        return explicit, {"mode": "explicit", "backend": explicit.split(":")[0],
                          "fallback": False, "reason": "", "probe": info}
    prefer = get_prefer()
    if prefer == "cpu":
        return "cpu", {"mode": "prefer_cpu", "backend": "cpu",
                       "fallback": False, "reason": "", "probe": info}
    if not info["available"]:
        return "cpu", {"mode": "auto", "backend": "cpu", "fallback": False,
                       "reason": info["reason"], "probe": info}
    if is_disabled("asr"):
        return "cpu", {"mode": "auto", "backend": "cpu", "fallback": True,
                       "reason": _BAD["asr"]["reason"], "probe": info}
    dev = info["device"]
    _note(f"优先使用显卡：{dev}" + (f"（{info['name']}）" if info["name"] else ""), log)
    return dev, {"mode": "auto", "backend": info["backend"],
                 "fallback": False, "reason": "", "probe": info}


def resolve_llm(log=None) -> dict:
    """决定本地 GGUF 润色是否启用 GPU offload，返回 llama_cpp 构造参数片段。"""
    info = probe()["llm"]
    prefer = get_prefer()
    disabled = is_disabled("llm")
    use_gpu = (prefer != "cpu" and info["available"] and not disabled)
    if use_gpu:
        return {"n_gpu_layers": -1, "device_label": "gpu", "fallback": False,
                "reason": "", "probe": info}
    reason = (_BAD["llm"]["reason"] if disabled else
              ("强制 CPU 模式" if prefer == "cpu" else info["reason"]))
    return {"n_gpu_layers": 0, "device_label": "cpu", "fallback": disabled,
            "reason": reason, "probe": info}


def status() -> dict:
    """给 /api/device/status 与自检用的完整状态快照（只读、不加载模型）。"""
    p = probe()
    prefer = get_prefer()
    now = time.time()
    out = {"prefer": prefer, "cooldown_sec": COOLDOWN_SEC,
           "asr": dict(p["asr"]), "llm": dict(p["llm"]),
           "fallbacks": dict(_FALLBACKS), "checked_at": p["checked_at"],
           "vulkan_index": str(os.environ.get("GGML_VK_VISIBLE_DEVICES") or ""),
           "crash_hits": {k: int(v) for k, v in _CRASH_HITS.items() if int(v)}}
    for kind in ("asr", "llm"):
        bad = _BAD.get(kind)
        if bad and is_disabled(kind):
            left = max(0, float(bad.get("until_epoch") or now) - now)
            out[kind]["disabled"] = True
            out[kind]["disabled_reason"] = bad.get("reason", "")
            out[kind]["retry_in_sec"] = int(left)
        else:
            out[kind]["disabled"] = False
            out[kind]["disabled_reason"] = ""
            out[kind]["retry_in_sec"] = 0
    out["asr"]["selected"] = resolve_asr()[0]
    out["llm"]["selected"] = resolve_llm()["device_label"]
    return out


# 模块初始化：读回持久化冷却，检查上次 GPU 阶段是否异常退出
_load_state()
_recover_inflight()
atexit.register(_clear_all_inflight)
