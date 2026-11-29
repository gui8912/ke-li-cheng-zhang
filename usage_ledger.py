# -*- coding: utf-8 -*-
"""【新增 v2.13】云端润色用量账本。

为什么单独一层：`cloud_llm.CloudChat.estimate()` 只统计**这一次润色**的
token 与折算费用，刷新页面或换一节课就看不到历史；README 里一直有「成本账」
章节，却只能靠人自己记。借鉴 video-parser 的「用量看板」（按模型 / 用途 /
时间汇总），这里落一份轻量账本。

边界（刻意收紧）：
  · 只记统计数字、模型名、日期；**不记正文、文件名、API Key**。
  · `config/` 已在 .gitignore 里，不入库。
  · 原子写 + 上限淘汰；任何写失败都吞掉，绝不影响润色本身。
  · 本地 llama.cpp 后端不产生费用，不记账（backend != cloud 时调用方别调）。
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from pathlib import Path

BASE = Path(__file__).resolve().parent
FILE = BASE / "config" / "usage.json"
MAX_ROWS = 2000          # 一条 = 一次整稿润色；2000 条足够覆盖几年
_LOCK = threading.Lock()


def _load() -> dict:
    try:
        raw = json.loads(FILE.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _atomic_write(p: Path, text: str):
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
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def record(token_usage: dict, *, cost_cny=0.0, model="", preset="",
           backend="cloud", calls=0) -> dict:
    """追加一次整稿润色的用量，返回本条记录；失败返回空 dict。"""
    try:
        u = token_usage or {}
        row = {
            "at": round(time.time(), 3),
            "day": time.strftime("%Y-%m-%d"),
            "model": str(model or "")[:80],
            "preset": str(preset or "")[:60],
            "backend": str(backend or "")[:20],
            "calls": int(calls or 0),
            "prompt": int(u.get("prompt_tokens") or 0),
            "completion": int(u.get("completion_tokens") or 0),
            "total": int(u.get("total_tokens") or 0),
            "cost_cny": round(float(cost_cny or 0), 6),
        }
        with _LOCK:
            rows = [r for r in (_load().get("rows") or []) if isinstance(r, dict)]
            rows.append(row)
            if len(rows) > MAX_ROWS:
                rows = rows[-MAX_ROWS:]
            _atomic_write(FILE, json.dumps({"version": 1, "rows": rows},
                                           ensure_ascii=False))
        return row
    except Exception:
        return {}          # 记账失败绝不能让十几分钟的润色白跑


def summary() -> dict:
    """累计 / 本月 / 按模型 / 按天。空账本也返回结构完整的零值。"""
    rows = [r for r in (_load().get("rows") or []) if isinstance(r, dict)]
    by_model, by_day = {}, {}
    total_tokens = total_calls = 0
    total_cost = month_cost = 0.0
    month = time.strftime("%Y-%m")
    last_at = 0.0
    for r in rows:
        t = int(r.get("total") or 0)
        c = int(r.get("calls") or 0)
        fee = float(r.get("cost_cny") or 0)
        total_tokens += t
        total_calls += c
        total_cost += fee
        if str(r.get("day") or "").startswith(month):
            month_cost += fee
        k = str(r.get("model") or r.get("preset") or "未记录")
        m = by_model.setdefault(k, {"calls": 0, "tokens": 0, "cost_cny": 0.0})
        m["calls"] += c
        m["tokens"] += t
        m["cost_cny"] = round(m["cost_cny"] + fee, 6)
        d = str(r.get("day") or "")
        by_day[d] = by_day.get(d, 0) + t
        last_at = max(last_at, float(r.get("at") or 0))
    return {
        "records": len(rows),
        "total_calls": total_calls,
        "total_tokens": total_tokens,
        "cost_cny": round(total_cost, 6),
        "month": month,
        "month_cost_cny": round(month_cost, 6),
        "by_model": by_model,
        "by_day": dict(sorted(by_day.items())[-30:]),
        "last_at": last_at or None,
        "file": str(FILE),
    }
