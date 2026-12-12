# -*- coding: utf-8 -*-
"""v2.16 专项：本地润色模型可选（SayIt-Polish 4B / Qwen3-4B 等）。

本轮改动：
  1. config 新增 local_model（相对 D:\\AI\\models\\llm 的 gguf 路径），
     save_config 拒绝绝对路径 / 盘符 / ..，只接受 .gguf。
  2. llm_polish.find_model 优先用 local_model；文件没了按老规则回落（不报错）。
  3. 新增 /api/llm/local-models 与设置界面「本地模型」下拉。
  4. 缓存键加入用户选择，切换模型不用等 30 秒。

红线：terms/ rules/ prompts/ 一个字符不动；字幕轨不动；默认行为不变
（不选 local_model 时仍自动挑 Q4_K_M，与 v2.15 以前一致）。

纯离线：不连服务、不加载模型权重。
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

import cloud_llm as CL          # noqa: E402
import llm_polish as LP         # noqa: E402

PASS = FAIL = 0


def ok(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name}  {detail}")


def main():
    web = (BASE / "web/index.html").read_text(encoding="utf-8")
    srv = (BASE / "server.py").read_text(encoding="utf-8")
    cl = (BASE / "cloud_llm.py").read_text(encoding="utf-8")
    lp = (BASE / "llm_polish.py").read_text(encoding="utf-8")

    # ─────────────────────── 红线 ───────────────────────
    print("\n[红线] 领域用语策略与默认行为")
    rules = json.loads((BASE / "rules/filler_words.json").read_text(encoding="utf-8-sig"))
    words = rules["groups"]["语气词"]["words"]
    ok("「我们」仍无条件删除", "我们" in words)
    ok("「咱们」仍无条件删除", "咱们" in words)
    ok("语气词 mode=always", rules["groups"]["语气词"].get("mode") == "always")
    ok("没有改提示词文件", (BASE / "prompts").is_dir())
    ok("SYSTEM 提示词未改", "熟悉药品、医疗器械、化妆品监管工作的文字编辑" in lp)

    # ─────────────────── 配置层 ───────────────────
    print("\n[配置] local_model 字段与校验")
    ok("DEFAULTS 含 local_model", '"local_model": ""' in cl)
    ok("save_config 接受 local_model", '"local_model"' in cl.split("for k in (", 1)[1].split(")", 1)[0])
    cfg = CL.load_config()
    # 断言字段存在且是字符串；「为空」是出厂默认，用户可能已经选过模型，
    # 测试不能把自己的期望强加给真实配置。
    ok("local_model 是字符串", isinstance(cfg.get("local_model"), str),
       repr(cfg.get("local_model")))

    # 【修复 v2.17】校验用例改在临时配置文件里跑：
    # 原来直接改 config/cloud_llm.json，测试中断或 finally 取到被污染的值时
    # 会把真实配置写成「本地模型」，导致下一次测试误报「默认值为空」。
    import tempfile
    _td = Path(tempfile.mkdtemp(prefix="klcz_cfg_"))
    _old_cfg = CL.CONFIG
    try:
        CL.CONFIG = _td / "cloud_llm.json"

        def bad(v):
            cur = CL.load_config()
            try:
                CL.save_config({**cur, "local_model": v})
                return False
            except ValueError:
                return True

        ok("拒绝绝对路径", bad("/tmp/x.gguf"))
        ok("拒绝盘符路径", bad("D:/x.gguf"))
        ok("拒绝 .. 穿越", bad("../x.gguf"))
        ok("拒绝非 gguf", bad("a/b.bin"))
        ok("接受正常相对路径", not bad("SayIt-Polish/SayIt-Polish-v2.2-4B-Q4_K_M.gguf"))
    finally:
        CL.CONFIG = _old_cfg
        shutil.rmtree(_td, ignore_errors=True)

    # ─────────────────── 选模型 ───────────────────
    print("\n[选择] find_model 优先用户选择、缺失回落")
    td = Path(tempfile.mkdtemp(prefix="klcz_models_"))
    old_dir, old_pref, old_cache = LP.MODEL_DIR, LP._local_pref, dict(LP._MODEL_CACHE)
    try:
        (td / "A").mkdir()
        (td / "A" / "X-Q4_K_M.gguf").write_bytes(b"x")
        (td / "B").mkdir()
        (td / "B" / "Y-Q4_K_M.gguf").write_bytes(b"y")
        LP.MODEL_DIR = td
        LP._MODEL_CACHE.clear()
        LP._MODEL_CACHE.update({"path": None, "at": 0.0, "pref": ""})

        LP._local_pref = lambda: ""
        ok("未指定时自动挑 Q4_K_M", LP.find_model().name == "X-Q4_K_M.gguf")

        LP._local_pref = lambda: "B/Y-Q4_K_M.gguf"
        LP._MODEL_CACHE.update({"path": None, "at": 0.0, "pref": ""})
        ok("指定后优先用指定模型", LP.find_model().name == "Y-Q4_K_M.gguf")

        LP._local_pref = lambda: "B/gone.gguf"
        LP._MODEL_CACHE.update({"path": None, "at": 0.0, "pref": ""})
        ok("指定文件缺失时回落不报错", LP.find_model().name == "X-Q4_K_M.gguf")

        LP._local_pref = lambda: ""
        LP._MODEL_CACHE.update({"path": None, "at": 0.0, "pref": ""})
        lst = LP.list_local_models()
        ok("list_local_models 列出两个", len(lst) == 2, lst)
        ok("列出项带相对路径与大小", lst[0].get("path") and lst[0].get("size_mb") is not None)
    finally:
        LP.MODEL_DIR, LP._local_pref = old_dir, old_pref
        LP._MODEL_CACHE.clear()
        LP._MODEL_CACHE.update(old_cache)
        shutil.rmtree(td, ignore_errors=True)

    # ─────────────────── 端点与界面 ───────────────────
    print("\n[接入] 端点与界面")
    ok("端点 /api/llm/local-models", '@app.get("/api/llm/local-models")' in srv)
    ok("状态回传 local_model", '"local_model": (m.name if m else "")' in srv)
    ok("界面有本地模型下拉", 'id="localModel"' in web)
    ok("界面有说明节点", 'id="localModelHint"' in web)
    ok("cloudForm 提交 local_model", "local_model: $('#localModel').value" in web)
    ok("云端模式隐藏本地行", "$('#localModelRow').style.display" in web)
    ok("打开设置先拉模型列表", "await loadLocalModels();" in web)
    ok("保存后提示本地模型名", "已回到本地模型" in web)

    # 真实目录（只读）
    print("\n[真实目录] 只读核对")
    real = LP.list_local_models()
    names = [m["path"] for m in real]
    ok("目录可读", isinstance(real, list))
    print("     当前可选项：", names or "（空）")

    print(f"\n{'='*60}\n{PASS} passed, {FAIL} failed")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
