# -*- coding: utf-8 -*-
"""【新增 v2.14】识别分片缓存 —— 长课中断后从最后完成的片续跑。

定位
────
课上到 62 分钟时服务被重启 / 断电 / 原生层崩溃，以前点「重试」会把整节课
从头再识别一遍（Qwen3 约 170s 一片、Paraformer 约 600s 一片，白跑一小时）。
本模块把**每一片识别完的原始结果**（文本 + 字级时间戳 + 分句）原子写盘，
重跑时命中的片直接复用，只补跑没做完的片。

与 v2.12-p10 实时预览的分工
──────────────────────────
`live_state.LiveBuffer` 是**内存里的过程可视**，重启即弃；这里落的是**识别
结果本身**，是用来重建成稿的。两者不混：缓存命中时仍会照常推一次 on_slice，
所以实时预览在续跑时也能立刻接回，不需要另存一份预览副本。

红线
────
- 只缓存「识别原文 + 字级时间戳」，不缓存任何润色 / 清理后的文字，
  字幕轨永不被改写这一条不变。
- 缓存是**小文本**（每片几 KB），不是音频副本；抽帧与 16k wav 一概不复制。
- 只清理自己目录（out/_slices）下自己写的文件，绝不碰 media / 用户源文件。

指纹
────
key 由「源文件身份 + 模型 + 语言 + 切片参数 + 热词」算出，任何一项变了就
另起一份缓存，不会把两节课的结果拼在一起。

【修改 v2.15】源文件身份从「名称 + 字节数 + mtime」换成**采样内容哈希**
（借鉴 coro 的内容寻址缓存）：把同一个课件从网盘同步一次、复制一份、
或者只是被备份软件 touch 了一下，mtime 就变了，以前整份缓存全废、长课
从头再跑一小时。现在只认内容：首 / 中 / 尾各取 1MB 做 SHA-1，
1.4GB 的课也只要几十毫秒。mtime 仍写进 _meta 供排查，但**不进 key**。
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import uuid
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE / "out" / "_slices"

VERSION = 2             # 【修改 v2.15】指纹口径变了，旧缓存自动失效
MAX_AGE_DAYS = 30       # 只清超过 30 天的缓存目录
MAX_DIRS = 60           # 最多留 60 节课的缓存，超出按时间淘汰
SAMPLE_BYTES = 1 << 20  # 采样哈希每段 1MB


def _content_hash(src, sample: int = SAMPLE_BYTES) -> str:
    """首 / 中 / 尾各采 1MB 算 SHA-1；读不到文件时返回空串（退回 mtime 口径）。"""
    try:
        size = os.path.getsize(src)
        h = hashlib.sha1()
        h.update(str(size).encode("ascii"))
        with open(src, "rb") as f:
            for off in (0, max(0, size // 2 - sample // 2), max(0, size - sample)):
                f.seek(off)
                h.update(f.read(sample))
        return h.hexdigest()[:16]
    except OSError:
        return ""


def fingerprint(src, model_key: str, language: str,
                chunk_sec: float, expand_sec: float,
                hotword: str = "", backend: str = "") -> str:
    """算缓存 key。源文件身份优先用内容哈希，拿不到才退回 mtime。

    【新增 v2.14】热词表也进指纹：Paraformer 的 hotword 会改变识别结果，
    用户改完词表后重跑同一节课必须重新识别，不能拿旧片冒充新片。
    【修改 v2.15】内容哈希让「只改了 mtime」的同一份文件继续命中缓存。
    """
    chash = _content_hash(src)
    try:
        st = Path(src).stat()
        if chash:
            identity = f"{Path(src).name}|{st.st_size}|{chash}"
        else:
            identity = f"{Path(src).name}|{st.st_size}|{st.st_mtime_ns}"
    except OSError:
        identity = f"{Path(src).name}|{chash or src}"
    raw = "|".join([
        str(VERSION), identity, str(model_key or ""), str(language or ""),
        f"{float(chunk_sec):.3f}", f"{float(expand_sec):.3f}",
        hashlib.sha1(str(hotword or "").encode("utf-8")).hexdigest()[:12],
        str(backend or ""),
    ])
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:20]


class SliceCache:
    """一个任务一份目录，片文件 p<i>.json，互不覆盖，天然支持并行写入。"""

    def __init__(self, root: Path, key: str, meta: dict | None = None):
        self.root = Path(root)
        self.key = str(key)
        self.dir = self.root / self.key
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self.meta = dict(meta or {})
        self.meta.update({"key": self.key, "v": VERSION,
                          "created": self.meta.get("created") or time.time()})
        self._write_meta()

    # ---------------------------------------------------------------- 元数据
    def _write_meta(self):
        p = self.dir / "_meta.json"
        tmp = p.with_name(f"_meta.{uuid.uuid4().hex[:8]}.tmp")
        try:
            tmp.write_text(json.dumps(self.meta, ensure_ascii=False),
                           encoding="utf-8")
            os.replace(tmp, p)
        except OSError:
            pass

    def _slice_path(self, i: int) -> Path:
        return self.dir / f"p{int(i)}.json"

    # ---------------------------------------------------------------- 读写片
    def get(self, i: int) -> dict | None:
        """取一片；文件半截 / 版本不符 / key 不符一律当未命中，绝不带病复用。"""
        p = self._slice_path(i)
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(d, dict) or d.get("v") != VERSION or d.get("key") != self.key:
            return None
        if not isinstance(d.get("text"), str) or not isinstance(d.get("timestamp"), list):
            return None
        return d

    def put(self, i: int, payload: dict):
        """原子写一片。进程被强杀也不会留下半截 JSON。"""
        d = {"v": VERSION, "key": self.key, "i": int(i),
             "text": payload.get("text") or "",
             "timestamp": payload.get("timestamp") or [],
             "sentence_info": payload.get("sentence_info") or [],
             "sents": payload.get("sents") or [],
             "saved": time.time()}
        p = self._slice_path(i)
        tmp = p.with_name(f"{p.stem}.{uuid.uuid4().hex[:8]}.tmp")
        with self._lock:
            try:
                tmp.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
                # 【修复 v2.23】Windows 瞬时占用重试，对齐 server._atomic_write /
                # edit_state 标准；旧实现 os.replace 撞 PermissionError 直接抛，
                # 会让这一片识别结果丢失、续跑时重跑。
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

    def note(self, hit: bool):
        with self._lock:
            if hit:
                self.hits += 1
            else:
                self.misses += 1

    def done(self) -> int:
        """已落盘片数（不校验 total，用于启动时显示「已有 N 片」）。"""
        try:
            return len(list(self.dir.glob("p*.json")))
        except OSError:
            return 0

    def indices(self) -> list:
        out = []
        try:
            for p in self.dir.glob("p*.json"):
                try:
                    out.append(int(p.stem[1:]))
                except ValueError:
                    continue
        except OSError:
            pass
        return sorted(out)

    def mark_complete(self, total: int):
        self.meta.update({"total": int(total), "complete": True,
                          "finished": time.time()})
        self._write_meta()

    def is_complete(self) -> bool:
        return bool(self.meta.get("complete"))

    def stats(self) -> dict:
        return {"key": self.key, "done": self.done(),
                "hits": self.hits, "misses": self.misses,
                "total": self.meta.get("total") or 0,
                "complete": self.is_complete(),
                "dir": str(self.dir)}

    def clear(self):
        """【新增 v2.14】清掉这一份缓存，只动自己目录下的自家文件。"""
        clear_key(self.root, self.key)


def clear_key(root: Path, key: str) -> bool:
    """【新增 v2.14】按 key 清一份缓存。

    只认带 _meta.json 的目录：万一是用户自己在 out/_slices 下放的东西，
    宁可留着也不误删。供服务端「清缓存」按钮和自检调用。
    """
    root, key = Path(root), str(key or "")
    if not key or "/" in key or "\\" in key or key.startswith("."):
        return False
    d = root / key
    if not d.is_dir() or not (d / "_meta.json").exists():
        return False
    try:
        for p in list(d.glob("p*.json")) + list(d.glob("_meta.json*")):
            p.unlink()
        d.rmdir()          # 只删空目录；里面还有别的文件时会失败，正好保住它
        return True
    except OSError:
        return False


def prune(root: Path = ROOT, max_age_days: int = MAX_AGE_DAYS,
          max_dirs: int = MAX_DIRS) -> dict:
    """启动时清旧缓存：只动 out/_slices 下带本模块 _meta.json 的目录。

    【新增 v2.14】没有 _meta.json 的一律不碰 —— 万一是用户自己放的东西，
    宁可留着也不误删。返回清理统计，供 /api/slices 展示。
    """
    root = Path(root)
    if not root.exists():
        return {"removed": 0, "kept": 0}
    dirs = []
    for d in root.iterdir():
        if not d.is_dir() or not (d / "_meta.json").exists():
            continue
        try:
            dirs.append((d.stat().st_mtime, d))
        except OSError:
            continue
    # 【修改 v2.14】按 (mtime, name) 排序，避免 mtime 相同时拿 Path 去比较；
    # 名次直接用 enumerate，别在循环里 list.index（O(n²) 且元组含 Path）。
    dirs = [(m, str(d.name), d) for m, d in dirs]
    dirs.sort(key=lambda x: (x[0], x[1]), reverse=True)
    cutoff = time.time() - max_age_days * 86400
    removed = 0
    for rank, (mtime, _name, d) in enumerate(dirs):
        too_old = mtime < cutoff
        too_many = rank >= max_dirs
        # 【新增 v2.14】回归测试 / 失败任务常留下「只有 _meta.json、一片都没跑完」
        # 的空目录；放一小时再收，避免把「刚排队、第一片还没出来」的长课误删
        # （Paraformer 一片最长 600 秒）。
        stale_empty = (mtime < time.time() - 3600
                       and not any(d.glob("p*.json")))
        if not (too_old or too_many or stale_empty):
            continue
        try:
            for p in list(d.glob("p*.json")) + list(d.glob("_meta.json*")):
                p.unlink()
            d.rmdir()
            removed += 1
        except OSError:
            pass
    return {"removed": removed, "kept": len(dirs) - removed}


def list_caches(root: Path = ROOT) -> list:
    """给 /api/slices 列缓存概览（不含正文，只有数字）。"""
    root = Path(root)
    out = []
    if not root.exists():
        return out
    # 【修复 v2.23】排序键里直接 x.stat()：并发清理（prune / 用户删目录）时
    # stat 抛 OSError 会让 /api/slices 整个 500。先安全取 mtime 再排序。
    entries = []
    for d in root.iterdir():
        try:
            entries.append((d.stat().st_mtime, d))
        except OSError:
            continue
    for mtime, d in sorted(entries, key=lambda x: x[0], reverse=True):
        mp = d / "_meta.json"
        if not d.is_dir() or not mp.exists():
            continue
        try:
            m = json.loads(mp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        out.append({"key": d.name, "source": m.get("source") or "",
                    "model": m.get("model") or "", "done": len(list(d.glob("p*.json"))),
                    "total": m.get("total") or 0,
                    "complete": bool(m.get("complete")),
                    "updated": round(mtime, 1)})
    return out
