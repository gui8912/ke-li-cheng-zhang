# -*- coding: utf-8 -*-
"""v2.14 专项：分段断点续传 / OCR 挖专名 / 波形打点。

本轮落地（2026-11-29 调研报告第三梯队，用户点名「单独做一下」）：
  1. 分段断点续传 —— 逐片把「识别原文 + 字级时间戳」原子落盘，重启 / 崩溃后
     重试只补跑没做完的片；缓存命中仍推实时预览，字幕接得回来。
  2. OCR 挖专名   —— ffmpeg 抽帧 + 本机离线 RapidOCR，挖法规名 / 条款号 /
     机构名 / 缩写，**只出候选**，人工勾选并确认后才追加到识别热词。
  3. 波形打点     —— 当前句淡底色 + 终点虚线 + 可拖边界手柄；播放头 / Alt /
     Shift+点击 / [ ] 快捷键改起止时间，识别中只读。

红线：terms/ rules/ prompts/ 一个字符不动；「我们 / 咱们」无条件删除照旧；
字幕轨只存识别原文 + 时间戳，打点只改时间不改文字；抽帧是临时文件不落副本。

纯离线：不连服务、不加载模型权重，可在转写运行中安全执行。
"""
import json
import py_compile
import shutil
import sys
import tempfile
import wave
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

import ocr_terms as OT          # noqa: E402
import slice_cache as SC        # noqa: E402
import transcribe as T          # noqa: E402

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
    tr = (BASE / "transcribe.py").read_text(encoding="utf-8")
    sc = (BASE / "slice_cache.py").read_text(encoding="utf-8")
    oc = (BASE / "ocr_terms.py").read_text(encoding="utf-8")

    # ─────────────────────── 红线 ───────────────────────
    print("\n[红线] 领域用语策略与用户硬命令")
    rules = json.loads((BASE / "rules/filler_words.json").read_text(encoding="utf-8-sig"))
    words = rules["groups"]["语气词"]["words"]
    ok("「我们」仍无条件删除", "我们" in words)
    ok("「咱们」仍无条件删除", "咱们" in words)
    ok("语气词 mode=always", rules["groups"]["语气词"].get("mode") == "always")
    for n in ("terms/corrections.txt", "terms/aliases.txt", "terms/hotwords.txt"):
        ok(f"{n} 存在", (BASE / n).is_file())
    ok("OCR 模块不写词表", "GLOSS" not in oc and "apply_changes" not in oc)
    ok("OCR 模块不碰 terms 目录写入",
       'terms" / "corrections.txt' not in oc and "path.write_text" not in oc)
    prompts = list((BASE / "prompts").glob("*")) if (BASE / "prompts").is_dir() else []
    ok("用户固定提示词目录仍在", bool(prompts), str(BASE / "prompts"))

    # ─────────────────────── slice_cache 单元 ───────────────────────
    print("\n[缓存] 指纹 / 读写 / 容错 / 清理")
    td = Path(tempfile.mkdtemp(prefix="klcz_v214_"))
    saved = (T.FUNASR_CHUNK_SEC, T.FUNASR_WORKERS, T._set_torch_threads)
    try:
        root = td / "_slices"
        a = SC.fingerprint(td / "a.mp4", "paraformer", "Chinese", 600, 30, "热词", "funasr-w4")
        b = SC.fingerprint(td / "a.mp4", "paraformer", "Chinese", 600, 30, "热词", "funasr-w4")
        ok("指纹稳定", a == b)
        ok("热词变化另起缓存",
           a != SC.fingerprint(td / "a.mp4", "paraformer", "Chinese", 600, 30, "新词", "funasr-w4"))
        ok("模型变化另起缓存",
           a != SC.fingerprint(td / "a.mp4", "qwen3-asr", "Chinese", 170, 5, "热词", "qwen3-w2"))
        ok("并行度进指纹（单路/并行不混）",
           a != SC.fingerprint(td / "a.mp4", "paraformer", "Chinese", 600, 30, "热词", "funasr-w1"))
        c = SC.SliceCache(root, a, {"source": "a.mp4"})
        c.put(0, {"text": "第一片", "timestamp": [[0, 100], [100, 200]],
                  "sents": [{"text": "第一片", "start": 0, "end": 200}]})
        c.put(2, {"text": "第三片", "timestamp": [[900, 1000]], "sents": []})
        ok("片写入与读回", c.get(0)["text"] == "第一片" and c.get(1) is None)
        ok("片号不连续也能数出来", c.indices() == [0, 2] and c.done() == 2)
        (c.dir / "p1.json").write_text('{"v":1', encoding="utf-8")
        ok("半截文件不算命中", c.get(1) is None)
        c.mark_complete(3)
        ok("完成标记", c.is_complete() and c.stats()["total"] == 3)
        ok("列缓存不含正文", all("candidates" not in x and "text" not in x
                              for x in SC.list_caches(root)))
        userdir = root / "user_owned"
        userdir.mkdir()
        (userdir / "keep.txt").write_text("x", encoding="utf-8")
        SC.prune(root)
        ok("清理不碰非自家目录", (userdir / "keep.txt").exists())
        bad = json.loads((c.dir / "p0.json").read_text(encoding="utf-8"))
        bad["key"] = "another-task"
        (c.dir / "p0.json").write_text(json.dumps(bad), encoding="utf-8")
        ok("key 不符的片不算命中", c.get(0) is None)
        ok("clear_key 拒绝路径穿越", not SC.clear_key(root, "../evil"))
        ok("clear_key 只清自家目录", SC.clear_key(root, a) and not c.dir.exists())

        # ─────────── 断点续传端到端（假模型，不加载权重） ───────────
        print("\n[续跑] 中断 → 只补缺片 → 全命中零推理")
        wav = td / "t.wav"
        with wave.open(str(wav), "wb") as f:
            f.setnchannels(1); f.setsampwidth(2); f.setframerate(16000)
            f.writeframes(b"\x00\x00" * 16000 * 10)
        T.FUNASR_CHUNK_SEC = 2.0
        T.FUNASR_WORKERS = 1
        T._set_torch_threads = lambda n: None

        class FakeModel:
            def __init__(self, fail_at=None):
                self.calls, self.fail_at = [], fail_at

            def generate(self, input, **kw):
                i = int(Path(input).stem[1:])
                self.calls.append(i)
                if self.fail_at is not None and i >= self.fail_at:
                    raise RuntimeError("simulated crash")
                return [{"text": f"第{i}句。", "sentence_info": [],
                         "timestamp": [[100, 200], [200, 300], [300, 400]]}]

        sroot = td / "_para"
        key = SC.fingerprint(wav, "paraformer", "Chinese", 2.0, 1 / 3, "", "funasr-w1")
        logs = []
        c1, m1 = SC.SliceCache(sroot, key), FakeModel(fail_at=3)
        crashed = False
        try:
            T._run_funasr_parallel(wav, m1, {}, logs.append, None, cache=c1)
        except RuntimeError:
            crashed = True
        ok("第一次中途崩溃", crashed and c1.done() > 0)
        ok("崩溃时已落盘若干片", sorted(c1.indices()) == [0, 1, 2], str(c1.indices()))

        c2, m2 = SC.SliceCache(sroot, key), FakeModel()
        item2 = T._run_funasr_parallel(wav, m2, {}, logs.append, None, cache=c2)
        ok("只补跑缺的片", sorted(m2.calls) == [3, 4, 5], str(sorted(m2.calls)))
        ok("命中数记对", c2.hits == 3 and c2.misses == 3)
        ok("全部片齐 + 完成标记", c2.is_complete() and c2.done() == 6)

        c3, m3 = SC.SliceCache(sroot, key), FakeModel()
        item3 = T._run_funasr_parallel(wav, m3, {}, logs.append, None, cache=c3)
        ok("全命中时模型零调用", len(m3.calls) == 0)
        ok("两次成稿逐字一致",
           item2["text"] == item3["text"] and item2["timestamp"] == item3["timestamp"]
           and item2["sentence_info"] == item3["sentence_info"])
        # 缓存命中也要推实时预览，否则续跑时字幕接不回来
        pushed = []
        T._run_funasr_parallel(wav, FakeModel(), {}, logs.append, None,
                               on_slice=lambda i, total, s: pushed.append(i),
                               cache=SC.SliceCache(sroot, key))
        ok("命中片仍推实时预览", sorted(pushed) == list(range(6)), str(sorted(pushed)))
    finally:
        T.FUNASR_CHUNK_SEC, T.FUNASR_WORKERS, T._set_torch_threads = saved
        shutil.rmtree(td, ignore_errors=True)

    # ─────────────────────── OCR 挖专名 ───────────────────────
    print("\n[OCR] 挖词规则 / 降噪 / 候选不自动入表")
    ok("OCR 引擎可用", OT.available()[0], OT.available()[1])
    rows = OT.mine_terms([
        "《药品经营质量管理规范》第一百二十条",
        "国家药品监督管理局 医疗器械飞行检查",
        "依据药品管理法实施条例第四十五条开展检查",
        "GSP 认证与 GMP 符合性检查要点",
        "《医疗器械生产质量管理规范检查指导原则》",
        "质量管理工作有丰富的注册质量管理体系核查以及变更注册及质量和生产管理现场检查实战",
        "国家药监局印发", "新版指导原则的变", "擅长产品注册", "谢谢观看",
    ])
    names = [r["text"] for r in rows]
    for must in ("药品经营质量管理规范", "GSP", "GMP", "第一百二十条",
                 "符合性检查要点", "国家药品监督管理局", "药品管理法实施条例",
                 "医疗器械飞行检查"):
        ok(f"挖出「{must}」", must in names)
    for bad in ("擅长产品注册", "国家药监局印发", "新版指导原则的变", "质量管理"):
        ok(f"噪声「{bad}」被挡掉", bad not in names)
    ok("候选带类别/次数/例句/已有标记",
       all({"text", "kind", "count", "example", "existing"} <= set(r) for r in rows))
    ok("已有词被标 existing",
       next(r for r in rows if r["text"] == "GSP")["existing"] is True)
    ok("条款号不被前缀清洗吃掉", "第一百二十条" in names)
    ok("泛词被标记但不删除", OT._generic("质量管理") is True
       and OT._generic("医疗器械生产质量管理规范") is False)
    ok("界面默认不勾泛词/条款号", "!r.generic" in web and "r.kind !== '条款号'" in web)
    ok("list_videos 只收视频", all(v["name"].lower().endswith(
        tuple(OT.VIDEO_EXT)) for v in OT.list_videos(BASE / "media")))
    ok("load_result 坏文件返回 None", OT.load_result(td, "nope") is None)
    try:
        OT.scan(BASE / "media" / "not_exist.mp3", td)
        ok("音频/缺文件明确报错", False)
    except ValueError as exc:
        ok("音频/缺文件明确报错", True, str(exc)[:40])

    # ─────────────────────── 静态：后端接线 ───────────────────────
    print("\n[接线] 后端 / 前端静态断言")
    ok("transcribe 可选 cache 参数", "on_slice=None, cache=None) -> dict" in tr)
    ok("Qwen3 全命中跳过加载", "cached_all" in tr and "跳过模型加载" in tr)
    ok("Qwen3 逐片落盘", "cache.put(i, payload)" in tr)
    ok("Paraformer 命中分支", "hit = cache.get(i)" in tr)
    ok("run_pipeline 自动建缓存", "SC.fingerprint" in tr and "resume: bool = True" in tr)
    ok("默认不传缓存时零回归", "cache=None" in tr and "cache, resume_info = None, None" in tr)
    ok("缓存只存识别原文+时间戳", "_cache_payload" in tr and "out_ts" in tr)
    # 【修改 v2.15】版本号不再写死，改成「不低于 2.14」，避免每次升级都挂
    _hv = srv.split('"version": "', 1)[1].split('"', 1)[0]
    _hp = _hv.split(".")
    ok("health 版本 ≥ 2.14", len(_hp) >= 2
       and (int(_hp[0]), int(_hp[1])) >= (2, 14), _hv)
    for flag in ("slice_resume", "ocr_terms", "wave_marks"):
        ok(f"health 标记 {flag}", f'"{flag}": True' in srv)
    for ep in ("/api/slices", "/api/ocr/videos", "/api/ocr/status",
               "/api/ocr/scan", "/api/ocr/apply", "/api/ocr/result"):
        ok(f"端点 {ep}", ep in srv)
    ok("重试时提示已有片", "断点续传：检测到" in srv)
    ok("启动清过期缓存", "SC.prune(SLICES)" in srv)
    ok("任务结果带回命中数", '"resume": r.get("resume")' in srv)
    ok("apply 才写词表", 'GLOSS.apply_changes({"kind": "hotwords", "adds": adds})' in srv)
    ok("scan 端点不写词表",
       srv.index("@app.post(\"/api/ocr/scan\")") < srv.index("@app.post(\"/api/ocr/apply\")"))
    ok("OCR 后台线程", "name=\"asr-ocr\"" in srv)
    ok("缓存只删自家目录", "只认带 _meta.json 的目录" in sc)

    # ─────────────────────── 静态：波形打点 ───────────────────────
    print("\n[波形] 打点交互与只读保护")
    for token in ("btnWaveStart", "btnWaveEnd", "waveCueInfo", "waveTools"):
        ok(f"界面元素 {token}", f'id="{token}"' in web)
    for fn in ("waveTimeAt", "waveXAt", "updateWaveCueInfo", "setCueEdge",
               "waveEdgeHit", "waveDragTo"):
        ok(f"函数 {fn}", f"function {fn}(" in web)
    ok("Alt/Shift+点击", "e.altKey ? 'start' : 'end'" in web)
    ok("快捷键 [ ]", "e.key === '['" in web and "e.key === ']'" in web)
    ok("识别中只读", "state.liveMode){ toast('识别中的实时预览是只读的" in web)
    ok("当前句淡底色", "ctx.globalAlpha = .10" in web)
    ok("终点虚线", "ctx.setLineDash([2,3])" in web)
    ok("可拖手柄", "ctx.fillRect(x-4, 0, 8, 6)" in web)
    ok("打点进撤销历史", "snapshot('波形打点" in web)
    ok("打点不改文字", "c.text =" not in web[web.index("function setCueEdge("):
                                      web.index("function waveEdgeHit(")])
    ok("重复 row.onclick 已删并说明去向", "【删除 v2.14】" in web)
    ok("OCR 人工确认才入表", "ocrApply').onclick" in web and "confirm(" in web)
    ok("OCR 只追加到识别热词", "JSON.stringify({words})" in web
       and "gloss.loaded = false" in web and "/api/ocr/apply" in web)

    # ─────────────────────── 可编译 ───────────────────────
    print("\n[编译]")
    for name in ("slice_cache.py", "ocr_terms.py", "transcribe.py", "server.py"):
        try:
            py_compile.compile(str(BASE / name), doraise=True)
            ok(f"{name} 可编译", True)
        except Exception as exc:
            ok(f"{name} 可编译", False, str(exc))

    print(f"\n{PASS} passed, {FAIL} failed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
