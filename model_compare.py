"""【新增 v2.18】把一次性对比脚本产品化：同一段稿子，逐个模型跑正式 polish 流程。

之前做 SayIt 4B 评测用的是 D:/temp 下的临时脚本，靠「临时改 cloud_llm.json
→ 跑 → 恢复」切换模型，跑完还把配置写脏过一次（v2.17 已修 test_v216）。
这里改成**注入实例**：`llm_polish.load_local()` 加载独立 gguf，
`polish(..., llm=...)` 直接用它，全程不读也不写用户的润色配置。

统计口径对齐 `samples/eval_clean.py` 与词表：语气词残留是**同口径粗计数**
（单字词可能重叠，如「哎呀」里的「呀」），只用于横向比较，不作绝对质量判定。
"""

import gc
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
# 「我们 / 咱们」是用户固定命令要求无条件删的代词，不是语气词；
# 「然后」是连词。统计语气词残留时排除，避免把正常用词算成缺陷。
_EXCLUDE = {"我们", "咱们", "然后"}


def fillers() -> list:
    try:
        d = json.loads((BASE / "rules" / "filler_words.json").read_text(encoding="utf-8-sig"))
        return [w for w in d["groups"]["语气词"]["words"] if w not in _EXCLUDE]
    except Exception:
        return ["呃", "嗯", "啊", "哦", "呀", "诶", "哎", "唉"]


def filler_hits(text: str):
    """返回 (残留总次数, 逐词明细)，词表跟着 rules/filler_words.json 走。"""
    d = {w: text.count(w) for w in fillers() if w and w in text}
    return sum(d.values()), d


def row_from(label, src, res, target) -> dict:
    """把 polish() 的完整结果压成界面表格用的一行。"""
    import llm_polish as LP
    out = res.get("polished") or ""
    n, detail = filler_hits(out)
    a = res.get("audit") or {}
    return {"label": label, "kind": target.get("kind") or "", "ok": True,
            "elapsed": res.get("elapsed"), "chars": len(out),
            "keep_ratio": round(len(out) / max(1, len(src)), 3),
            "filler": n, "filler_detail": detail,
            "hard": len(LP.blocking(a)), "warn": len(LP.warnings(a)),
            "fallback_chunks": res.get("fallback_chunks", 0),
            "fallback_char_ratio": res.get("fallback_char_ratio", 0.0),
            "chunks": res.get("chunks", 0), "backend": res.get("backend", ""),
            "polished": out}


def run_compare(text, targets, progress=None) -> dict:
    """逐个模型跑正式流程；用注入实例切换，不碰配置、不碰字幕轨。

    targets: [{"kind": "local", "path": "相对 gguf 路径", "label": "..."},
              {"kind": "cloud", "label": "..."}]
    一次只持有一个模型实例，跑完立刻释放，避免 2 个 4B 同时占 5 GB。
    """
    import cloud_llm as CL
    import llm_polish as LP

    text = (text or "").strip()
    if not text:
        raise ValueError("没有可对比的文本")
    if len(text) > LP.MAX_INPUT:
        raise ValueError(f"文本超过硬上限 {LP.MAX_INPUT} 字")
    rows = []
    total = len(targets)
    n_src, _ = filler_hits(text)
    for i, t in enumerate(targets):
        llm = None
        label = t.get("label") or t.get("path") or str(t.get("kind") or "?")
        if callable(progress):
            try:
                progress(i, total, f"正在跑 {label}")
            except Exception:
                pass
        try:
            if t.get("kind") == "local":
                llm = LP.load_local(t.get("path"), log=lambda *_: None)
            elif t.get("kind") == "cloud":
                cfg = CL.load_config()
                if not cfg.get("enabled") or not cfg.get("api_key"):
                    raise RuntimeError("云端未启用或未填 API Key")
                llm = CL.CloudChat(cfg, log=lambda *_: None)
                label = label if t.get("label") else (cfg.get("model") or "云端")
            else:
                raise ValueError(f"未知模型类型 {t.get('kind')}")
            r = LP.polish(text, log=lambda *_: None, llm=llm, model_label=label)
            rows.append(row_from(label, text, r, t))
        except Exception as exc:
            # 【新增 v2.20】注入实例不在 polish 内部回退；这里遇到显卡异常
            # 标记冷却并用 CPU 重跑这同一个模型一次（load_local 会按黑名单走 CPU）。
            import device_auto as DA
            if (t.get("kind") == "local" and not t.get("_gpu_retry")
                    and DA.is_device_error(exc)):
                DA.disable("llm", exc, log=lambda *_: None)
                sub = run_compare(text, [dict(t, _gpu_retry=True)], progress=None)
                row = sub["rows"][0] if sub.get("rows") else {
                    "label": label, "kind": "local", "ok": False,
                    "error": f"{exc.__class__.__name__}: {exc}"[:300]}
                row["retried_cpu"] = True
                rows.append(row)
            else:
                rows.append({"label": label, "kind": t.get("kind") or "",
                             "ok": False, "error": f"{exc.__class__.__name__}: {exc}"[:300]})
        finally:
            try:
                del llm
            except Exception:
                pass
            gc.collect()      # llama.cpp 的实例靠引用计数释放，显式收一次更稳
    if callable(progress):
        try:
            progress(total, total, "完成")
        except Exception:
            pass
    return {"ok": True, "chars": len(text), "filler_src": n_src,
            "rows": rows, "finished_at": __import__("time").strftime("%Y-%m-%d %H:%M:%S")}
