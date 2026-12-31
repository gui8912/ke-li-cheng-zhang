# -*- coding: utf-8 -*-
"""v2.20 专项：算力设备自适应 / 有显卡优先显卡 / 显卡异常自动回退 CPU。

覆盖（含审核补强的缺陷修正）：
  1. device_auto：后端探测、故障特征识别（oom 词边界 / 排除 MemoryError）、
     黑名单 + 冷却 + 持久化 + 连续失败指数退避、崩溃哨兵恢复（仅认死 PID）；
  2. transcribe.transcribe()：GPU 异常 → 自动切 CPU 重跑、清理坏 GPU 模型缓存、
     哨兵清理与成功计数归零；
  3. llm_polish.polish()：GPU 润色中途异常 → 自动切 CPU 重载并重跑当前块；
     注入实例（模型对比）不触发全局回退、不替换实例；
  4. server.py：/api/device/status、/api/device/prefer、/api/device/reset 与 health 标记。

**不加载真实模型、不碰真实配置、不依赖外网**；偏好 / 冷却 / 哨兵文件全部重定向到临时目录。
"""
import json
import sys
import tempfile
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

import device_auto as DA      # noqa: E402
import llm_polish as LP       # noqa: E402
import transcribe as T        # noqa: E402

PASS = FAIL = 0


def ok(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
    else:
        FAIL += 1
        print(f"  [FAIL] {name}" + (f" · {detail}" if detail else ""))


class FakeObj:
    """用于注入的最小对象，避免加载真实 llama.cpp 模型。"""
    def __init__(self, **kw):
        self.__dict__.update(kw)


def wipe_state():
    DA._BAD.clear()
    DA._CRASH_HITS.clear()
    DA._FALLBACKS.update(asr=0, llm=0)
    DA._PROBE = None
    DA._PROBE_AT = 0.0
    try:
        DA.STATE_FILE.unlink()
    except Exception:
        pass
    try:
        DA.INFLIGHT_FILE.unlink()
    except Exception:
        pass


def test_probe_and_errors():
    p = DA.probe(refresh=True)
    for kind in ("asr", "llm"):
        x = p[kind]
        ok(f"probe.{kind} 字段齐全",
           all(k in x for k in ("backend", "device", "available", "reason", "name")))
    ok("probe 带探测时间", isinstance(p.get("checked_at"), (int, float)))

    bad = [
        RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"),
        RuntimeError("Device lost during inference"),
        Exception("ggml_vk_queue_submit: VK_ERROR_DEVICE_LOST"),
        RuntimeError("SYCL runtime error on XPU"),
        RuntimeError("DirectML device removed"),
        RuntimeError("ggml_backend_load failed"),
        RuntimeError("ZE_RESULT_ERROR_DEVICE_LOST (Level Zero)"),
    ]
    for i, exc in enumerate(bad):
        ok(f"is_device_error 命中 #{i + 1}", DA.is_device_error(exc))
    good = [
        FileNotFoundError("gguf 文件不存在"),
        ValueError("路径不合法"),
        ImportError("no module named x"),
        RuntimeError("识别返回空结果：音频可能是静音或过短"),
        RuntimeError("输出达到 2400 token 上限被截断"),
        # 【审核新增】oom 必须整词匹配；宿主内存不足不算显卡故障
        RuntimeError("no room left in buffer"),
        RuntimeError("zoom level invalid"),
        RuntimeError("boom"),
        MemoryError("out of memory"),
        None,
    ]
    for i, exc in enumerate(good):
        ok(f"is_device_error 不误判 #{i + 1}", not DA.is_device_error(exc))


def test_prefer_and_resolve():
    saved = DA.get_prefer()
    wipe_state()
    try:
        ok("set_prefer auto", DA.set_prefer("auto") == "auto")
        ok("set_prefer cpu", DA.set_prefer("cpu") == "cpu")
        dev, meta = DA.resolve_asr()
        ok("强制 cpu 时 ASR 走 cpu", dev == "cpu" and meta["mode"] == "prefer_cpu")
        ok("强制 cpu 时 LLM 不卸载", DA.resolve_llm()["n_gpu_layers"] == 0)

        DA.set_prefer("gpu")
        expected = -1 if DA.probe()["llm"]["available"] else 0
        ok("prefer=gpu 时按探测结果决定是否 offload",
           DA.resolve_llm()["n_gpu_layers"] == expected)
        ok("status 含 vulkan_index / crash_hits 字段",
           "vulkan_index" in DA.status() and "crash_hits" in DA.status())
        try:
            DA.set_prefer("invalid")
            ok("set_prefer 拒绝非法值", False)
        except ValueError:
            ok("set_prefer 拒绝非法值", True)

        # 模拟 GPU 可用（不改探测缓存外的真实环境）
        def inject_gpu_probe():
            DA._PROBE = {
                "asr": {"backend": "cuda", "device": "cuda:0", "name": "Intel Arc A770",
                        "vram_gb": 15.6, "available": True, "reason": ""},
                "llm": {"backend": "gpu_offload", "device": "gpu", "name": "llama.cpp GPU",
                        "vram_gb": 0.0, "vk_index": "1", "available": True, "reason": ""},
                "checked_at": 1.0,
            }
            DA._PROBE_AT = 1e9
        inject_gpu_probe()
        dev, meta = DA.resolve_asr()
        ok("有显卡优先显卡", dev == "cuda:0" and meta["backend"] == "cuda")
        ok("显式 cpu 覆盖 auto", DA.resolve_asr("cpu")[0] == "cpu")
        ok("GPU 可用时开启 llama.cpp offload", DA.resolve_llm()["n_gpu_layers"] == -1)

        DA.set_prefer("cpu")
        ok("改回 cpu 后不再用显卡", DA.resolve_asr()[0] == "cpu"
           and DA.resolve_llm()["n_gpu_layers"] == 0)
        DA.set_prefer("auto")
        ok("auto 恢复优先显卡", DA.resolve_asr()[0] == "cuda:0")

        # 黑名单与持久化
        DA.disable("asr", "CUDA out of memory")
        ok("显卡异常后自动切 cpu", DA.resolve_asr()[0] == "cpu"
           and DA.resolve_asr()[1]["fallback"])
        DA.disable("llm", "VK_ERROR_DEVICE_LOST")
        ok("LLM 显卡异常后关闭 offload", DA.resolve_llm()["n_gpu_layers"] == 0)
        st = DA.status()
        ok("status 暴露禁用原因与回退次数",
           st["asr"]["disabled"] and st["llm"]["disabled"]
           and st["fallbacks"]["asr"] >= 1 and st["fallbacks"]["llm"] >= 1)
        saved_state = json.loads(DA.STATE_FILE.read_text(encoding="utf-8"))
        ok("冷却状态持久化到 state 文件",
           "asr" in saved_state.get("bad", {}) and saved_state["hits"].get("asr") >= 1)

        # 连续失败指数退避：hits=2 时冷却翻倍
        first_until = DA._BAD["asr"]["until_epoch"] - time.time()
        DA.disable("asr", "CUDA out of memory")
        second_until = DA._BAD["asr"]["until_epoch"] - time.time()
        ok("连续失败冷却翻倍（指数退避）", second_until > first_until * 1.8,
           f"{first_until:.0f}s → {second_until:.0f}s")
        DA.note_success("asr")
        ok("成功一次后连续失败计数归零", int(DA._CRASH_HITS.get("asr") or 0) == 0)

        DA.reset("asr")
        inject_gpu_probe()
        ok("reset 单类后 ASR 恢复", DA.resolve_asr()[0] == "cuda:0"
           and DA.status()["llm"]["disabled"])
        DA.reset()
        inject_gpu_probe()
        ok("reset all 后两类都恢复", not DA.status()["asr"]["disabled"]
           and not DA.status()["llm"]["disabled"])

        # 冷却到期自动放行
        DA._BAD["asr"] = {"reason": "driver lost", "at": time.monotonic(),
                          "until_epoch": time.time() - 1}
        ok("冷却到期自动放行 GPU", not DA.is_disabled("asr"))
    finally:
        wipe_state()
        DA.set_prefer(saved)


def test_inflight_crash_recovery():
    """进程级崩溃保护：死 PID 的哨兵 → 判定崩溃并冷却；活 PID 不误判。"""
    wipe_state()
    try:
        # 活着进程（当前 PID）的哨兵：不误判
        DA.mark_inflight("asr", "xpu:0")
        raw = json.loads(DA.INFLIGHT_FILE.read_text(encoding="utf-8"))
        ok("meta 哨兵写入 pid 与时间", raw["asr"]["pid"] == DA.os.getpid()
           and raw["asr"]["at"] > 0)
        DA._recover_inflight()
        ok("活 PID 哨兵不误判为崩溃", not DA._BAD.get("asr")
           and DA.INFLIGHT_FILE.exists())

        # 伪造一个已死 PID 的哨兵（上次进程崩了）
        DA._atomic_write(DA.INFLIGHT_FILE,
                         {"llm": {"pid": 999999, "at": time.time() - 60,
                                  "detail": "load SayIt"}})
        DA._recover_inflight()
        ok("死 PID 哨兵触发崩溃冷却", DA._BAD.get("llm") is not None
           and DA._CRASH_HITS.get("llm") == 1)
        ok("恢复后清理死哨兵", not DA.INFLIGHT_FILE.exists())
        state = json.loads(DA.STATE_FILE.read_text(encoding="utf-8"))
        ok("崩溃冷却持久化", "llm" in state.get("bad", {}))
        ok("崩溃恢复后默认走 CPU", DA.resolve_llm()["n_gpu_layers"] == 0)

        # 清理
        DA.clear_inflight("asr")
        ok("clear_inflight 清空文件", not DA.INFLIGHT_FILE.exists())
    finally:
        wipe_state()


def test_asr_fallback():
    saved_once = T._transcribe_once
    saved_resolve = DA.resolve_asr
    wipe_state()
    calls = []
    try:
        DA.resolve_asr = lambda dev=None, log=None: ("cuda:0", {"mode": "auto", "fallback": False})
        T._QWEN3_CACHE[("fake-model", "cuda:0")] = FakeObj()
        T._QWEN3_CACHE[("fake-model", "cpu")] = FakeObj()
        T._MODEL_CACHE[("fake-model", "cuda:0")] = FakeObj()

        def fake_once(wav, cfg, hotword, device, language, log, progress=None,
                      on_slice=None, cache=None):
            calls.append(device)
            if device == "cuda:0":
                raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
            return {"text": "测试文本", "timestamp": [], "_cost_s": 0.1}
        T._transcribe_once = fake_once
        item = T.transcribe(Path("x.wav"), {"backend": "qwen3"}, "", "auto")
        ok("GPU 异常自动重跑 CPU", calls == ["cuda:0", "cpu"], str(calls))
        ok("结果标记实际设备 cpu", item.get("_device") == "cpu")
        ok("ASR 回退进黑名单", DA.status()["asr"]["disabled"])
        ok("回退后清掉坏 GPU 模型缓存",
           ("fake-model", "cuda:0") not in T._QWEN3_CACHE
           and ("fake-model", "cuda:0") not in T._MODEL_CACHE
           and ("fake-model", "cpu") in T._QWEN3_CACHE)
        ok("回退后清掉 ASR 哨兵", not DA.INFLIGHT_FILE.exists())
        ok("回退 CPU 成功不清零退避计数", int(DA._CRASH_HITS.get("asr") or 0) >= 1)

        # 正常 GPU 路径：成功一次应清零退避计数并清哨兵
        wipe_state()
        calls.clear()
        def fake_gpu_ok(wav, cfg, hotword, device, language, log, progress=None,
                        on_slice=None, cache=None):
            calls.append(device)
            return {"text": "GPU正常", "timestamp": [], "_cost_s": 0.2}
        T._transcribe_once = fake_gpu_ok
        DA.resolve_asr = lambda dev=None, log=None: ("cuda:0", {"mode": "auto", "fallback": False})
        DA._CRASH_HITS["asr"] = 2
        T.transcribe(Path("x.wav"), {"backend": "qwen3"}, "", "auto")
        ok("GPU 成功时清零退避计数", int(DA._CRASH_HITS.get("asr") or 0) == 0)
        ok("GPU 成功时清哨兵", not DA.INFLIGHT_FILE.exists())

        # 非显卡异常不应触发回退，但要清哨兵
        calls.clear()
        DA._BAD.clear()
        DA._CRASH_HITS.clear()
        DA.resolve_asr = lambda dev=None, log=None: ("cuda:0", {"mode": "auto", "fallback": False})
        def fake_normal_err(*a, **kw):
            calls.append(a[3])
            raise RuntimeError("识别返回空结果：音频可能是静音或过短")
        T._transcribe_once = fake_normal_err
        try:
            T.transcribe(Path("x.wav"), {"backend": "qwen3"}, "", "auto")
            ok("普通异常不误触发回退", False)
        except RuntimeError:
            ok("普通异常不误触发回退", calls == ["cuda:0"], str(calls))
            ok("普通异常清哨兵", not DA.INFLIGHT_FILE.exists())
        ok("普通异常不拉黑 GPU", not DA._BAD.get("asr"))
    finally:
        T._transcribe_once = saved_once
        DA.resolve_asr = saved_resolve
        T._QWEN3_CACHE.pop(("fake-model", "cuda:0"), None)
        T._QWEN3_CACHE.pop(("fake-model", "cpu"), None)
        T._MODEL_CACHE.pop(("fake-model", "cuda:0"), None)
        wipe_state()


def test_llm_fallback():
    saved_ensure = LP._ensure
    saved_split = LP._polish_with_split
    saved_release = LP.release
    wipe_state()
    calls = []
    try:
        gpu_llm = FakeObj(_klcz_gpu_offload=True)
        cpu_llm = FakeObj(_klcz_gpu_offload=False)
        LP._ensure = lambda log=print: gpu_llm if not calls else cpu_llm
        LP.release = lambda: None
        def fake_split(llm, text):
            calls.append(llm._klcz_gpu_offload)
            if llm._klcz_gpu_offload:
                raise RuntimeError("CUDA out of memory during llama eval")
            return text
        LP._polish_with_split = fake_split
        src = "依据药品经营质量管理规范开展飞行检查，核对购进记录与温湿度监测数据。"
        r = LP.polish(src, log=lambda *a: None)
        ok("润色 GPU 异常自动切 CPU 重跑", calls == [True, False], str(calls))
        ok("润色结果不丢内容", r["polished"] == src)
        ok("LLM 回退进黑名单", DA.status()["llm"]["disabled"])

        # 注入实例（模型对比）遇显卡异常：不替换实例、不切全局、把异常抛给调用方
        calls.clear()
        DA._BAD.clear()
        DA._CRASH_HITS.clear()
        injected = FakeObj(_klcz_gpu_offload=True, tag="injected")
        LP._ensure = lambda log=print: (_ for _ in ()).throw(AssertionError("不应调用 _ensure"))
        try:
            LP.polish(src, log=lambda *a: None, llm=injected)
            ok("注入实例显卡异常原样抛出", False)
        except RuntimeError as exc:
            ok("注入实例显卡异常原样抛出", "CUDA out of memory" in str(exc))
        ok("注入实例失败不调用 release / 不拉黑全局", not DA.status()["llm"]["disabled"])
    finally:
        LP._ensure = saved_ensure
        LP._polish_with_split = saved_split
        LP.release = saved_release
        wipe_state()


def test_api():
    from fastapi.testclient import TestClient
    import server as S
    with TestClient(S.app) as c:
        h = c.get("/api/health").json()
        ok("health 版本 2.20+ 且带 device_auto",
           h.get("version") in ("2.20", "2.21", "2.22", "2.23")
           and h.get("device_auto"))
        d = c.get("/api/device/status").json()
        ok("device/status 结构完整",
           "prefer" in d and "asr" in d and "llm" in d and "fallbacks" in d)
        ok("device/status 带 crash_hits", isinstance(d.get("crash_hits"), dict))
        d2 = c.post("/api/device/prefer", json={"prefer": "cpu"}).json()
        ok("device/prefer 可设置", d2.get("ok") and d2.get("prefer") == "cpu")
        bad = c.post("/api/device/prefer", json={"prefer": "bad"})
        ok("device/prefer 拒绝非法值", bad.status_code == 400)
        d3 = c.post("/api/device/reset", json={"kind": "asr"}).json()
        ok("device/reset 正常", d3.get("ok") and "status" in d3)
        c.post("/api/device/prefer", json={"prefer": "auto"})


def main():
    # 偏好 / 冷却 / 哨兵全部重定向到临时目录，绝不写真实 config/
    tmp = tempfile.TemporaryDirectory(prefix="v220_")
    DA.PREF_FILE = Path(tmp.name) / "device.json"
    DA.STATE_FILE = Path(tmp.name) / "device_state.json"
    DA.INFLIGHT_FILE = Path(tmp.name) / "device_inflight.json"
    wipe_state()
    print("[v2.20] 算力自适应 / 显卡优先与自动回退")
    try:
        test_probe_and_errors()
        test_prefer_and_resolve()
        test_inflight_crash_recovery()
        test_asr_fallback()
        test_llm_fallback()
        test_api()
    finally:
        tmp.cleanup()
    print(f"[v2.20] PASS {PASS} / FAIL {FAIL}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
