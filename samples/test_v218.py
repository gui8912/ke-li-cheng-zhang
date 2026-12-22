# -*- coding: utf-8 -*-
"""v2.18 专项：模型清单自动对账 / 国内镜像回退 / 模型对比产品化。

本轮落地的第 1 组（用户「落地第 1 组」）：
  1. `model_packs.py`：清单 ↔ 磁盘逐文件对账、国内 modelscope 优先 + HF 兜底、
     按镜像顺序补下、SHA-256 与体积下限校验、写 .part 后原子替换、
     `check_update()` 只读比对远端清单。
  2. `model_compare.py`：同一段文字逐个模型跑正式 polish 流程，
     靠**注入实例**切换，不读也不写 cloud_llm.json。
  3. `llm_polish.polish(..., llm=..., model_label=...)` 与 `load_local()`。

测试用本机临时 HTTP server 模拟镜像，**不依赖外网、不下载真实模型、
不改任何真实配置或词表**。
"""
import functools
import hashlib
import http.server
import inspect
import json
import shutil
import sys
import tempfile
import threading
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

import llm_polish as LP      # noqa: E402
import model_compare as MC   # noqa: E402
import model_packs as MP     # noqa: E402

PASS = FAIL = SKIP = 0
GOOD = b"model file content " * 30


def ok(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name}  {detail}")


def skip(name, why):
    global SKIP
    SKIP += 1
    print(f"  SKIP {name}  {why}")


class Handler(http.server.BaseHTTPRequestHandler):
    def _send(self, code, body, ranges=False, weird200=False):
        rng = self.headers.get("Range")
        if ranges and rng and rng.startswith("bytes="):
            try:
                start = int(rng.split("=", 1)[1].split("-", 1)[0])
            except ValueError:
                start = 0
            if start >= len(body):
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{len(body)}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            chunk = body[start:]
            self.send_response(200 if weird200 else 206)
            self.send_header("Content-Range", f"bytes {start}-{len(body) - 1}/{len(body)}")
            self.send_header("Content-Length", str(len(chunk)))
            self.end_headers()
            self.wfile.write(chunk)
            return
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/good/"):
            self._send(200, GOOD)
        elif self.path.startswith("/wrong/"):
            self._send(200, b"wrong content " * 20)   # 体积够，专门用来触发哈希不符
        elif self.path.startswith("/ranged/"):
            self._send(200, GOOD, ranges=True)        # 支持 Range（206 / 416）
        elif self.path.startswith("/norange/"):
            self._send(200, GOOD, ranges=False)       # 忽略 Range，永远回 200 全量
        elif self.path.startswith("/weird/"):
            # modelscope 的真实行为：200 状态 + Content-Range + 分片内容
            self._send(200, GOOD, ranges=True, weird200=True)
        else:
            self._send(404, b"not found")

    def log_message(self, *a):
        pass


def main():
    srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    tmp = Path(tempfile.mkdtemp(prefix="klcz_v218_"))
    try:
        _run(port, tmp)
    finally:
        srv.shutdown()
        srv.server_close()
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{'='*60}\n{PASS} passed, {FAIL} failed, {SKIP} skipped")
    return 0 if FAIL == 0 else 1


def _cat(root, port, path_ok=True):
    """临时清单：镜像1 故意 404，镜像2 正常；另备一个内容错误的镜像。"""
    dest = root / "repo" / "m1"
    return {
        "version": 1, "modelRoots": [str(root)],
        "catalogUrl": "http://127.0.0.1:1/never.json",
        "mirrors": [
            f"http://127.0.0.1:{port}/dead/{{repo}}/{{file}}",
            f"http://127.0.0.1:{port}/{'good' if path_ok else 'wrong'}/{{file}}",
        ],
        "items": [{
            "id": "probe", "title": "探测模型", "required": False,
            "path": str(dest), "source": "https://modelscope.cn/models/iic/probe",
            "files": [{"path": "config.yaml", "minBytes": 100}],
            "sha256": {"config.yaml": hashlib.sha256(GOOD).hexdigest()},
        }],
    }


def _run(port, tmp):
    cat = MP.load_catalog()
    print("\n-- 清单与镜像顺序 --")
    ok("清单 version=1", cat.get("version") == 1)
    ok("登记了远端清单地址", bool(cat.get("catalogUrl")), cat.get("catalogUrl"))
    ok("登记了镜像模板", len(cat.get("mirrors") or []) >= 2, cat.get("mirrors"))
    ok("国内镜像排第一", "modelscope.cn" in cat["mirrors"][0])
    ok("repo_of 解析 modelscope 页",
       MP.repo_of({"source": "https://modelscope.cn/models/Qwen/Qwen3-4B-GGUF"})
       == "Qwen/Qwen3-4B-GGUF")

    item = {"source": "https://modelscope.cn/models/Qwen/Qwen3-4B-GGUF"}
    m1 = MP.mirrors_for(item, "a.gguf", cat)
    ok("无 hfRepo 时跳过 HF", len(m1) == 1 and "modelscope.cn" in m1[0], m1)
    m2 = MP.mirrors_for({**item, "hfRepo": "Qwen/Qwen3-4B-GGUF"}, "a.gguf", cat)
    ok("有 hfRepo 时 HF 镜像 2 个（hf-mirror 在前）",
       len(m2) == 3 and "hf-mirror.com" in m2[1] and "huggingface.co" in m2[2], m2)
    ok("hf-mirror 排在 huggingface 前", m2.index(next(u for u in m2 if "hf-mirror" in u))
       < m2.index(next(u for u in m2 if "huggingface.co" in u)), m2)
    hf_src = {"source": "https://huggingface.co/Qwen/Qwen3-4B-GGUF"}
    ok("source 是 HF 时自动推导仓库名",
       MP._hf_repo_of(hf_src) == "Qwen/Qwen3-4B-GGUF", MP._hf_repo_of(hf_src))
    m3 = MP.mirrors_for(item, "a.gguf", {"mirrors": ["http://x/{repo}/{file}"]})
    ok("item.mirrors 可覆盖", m3 == ["http://x/Qwen/Qwen3-4B-GGUF/a.gguf"], m3)
    ok("目标越界被拒", not MP._safe_dest(Path("C:/Windows/x"), cat["modelRoots"]))
    ok("登记路径内目标放行", MP._safe_dest(Path("D:/AI/models/llm/x.gguf"), cat["modelRoots"]))

    print("\n-- 对账与修复（本地 HTTP 模拟镜像）--")
    test_cat = _cat(tmp, port)
    dest_dir = Path(test_cat["items"][0]["path"])
    st = MP.inspect(test_cat)
    ok("目录不存在判 missing", st["items"][0]["state"] == "missing", st["items"][0])
    ok("need 列出缺的文件", st["items"][0]["need"] == ["config.yaml"])

    dry = MP.repair(cat=test_cat, dry_run=True)
    ok("预演不真下载", dry["dry_run"] and not (dest_dir / "config.yaml").exists())
    ok("预演列出完整镜像顺序",
       len(dry["rows"][0]["would_try"]) == 2
       and dry["rows"][0]["would_try"][1].endswith("/good/config.yaml"),
       dry["rows"][0])

    r = MP.repair(cat=test_cat)
    row = r["rows"][0]
    ok("第一个镜像失败后自动换第二个", row["ok"] and len(row["attempts"]) == 2, row["attempts"])
    ok("最终用了国内/备用镜像", "/good/" in row.get("used", ""), row.get("used"))
    f = dest_dir / "config.yaml"
    ok("文件已落盘且哈希正确", f.is_file() and MP.sha256(f) == test_cat["items"][0]["sha256"]["config.yaml"])
    ok("无 .part 残留", not list(dest_dir.glob("*.part")))
    ok("修复后状态 ok", MP.inspect(test_cat, do_hash=True)["items"][0]["state"] == "ok")
    ok("二次修复无事可做", len(MP.repair(cat=test_cat)["rows"]) == 0)

    f.write_bytes(b"corrupted")
    ok("哈希不符被识别",
       MP.inspect(test_cat, do_hash=True)["items"][0]["state"] == "hash_bad")
    ok("哈希不符会重新下载", MP.repair(cat=test_cat)["ok"] == 1 and MP.sha256(f) == hashlib.sha256(GOOD).hexdigest())

    bad_cat = _cat(tmp, port, path_ok=False)
    bad_cat["items"][0]["path"] = str(tmp / "repo" / "m2")
    bad_cat["items"][0]["sha256"] = {"config.yaml": "0" * 64}
    rb = MP.repair(cat=bad_cat)
    ok("哈希校验失败判失败", rb["failed"] == 1 and rb["ok"] == 0, rb["rows"])
    ok("校验失败不落盘", not (tmp / "repo" / "m2" / "config.yaml").exists())
    ok("校验失败无 .part 残留", not list((tmp / "repo" / "m2").glob("*.part")))

    u = MP.check_update(test_cat, timeout=2)
    ok("远端不可达只报告不抛", u["reachable"] is False and "跳过" in u["message"], u)

    print("\n-- Range 断点续传 --")
    sha_ok = hashlib.sha256(GOOD).hexdigest()
    d1 = tmp / "range1" / "f.bin"
    d1.parent.mkdir(parents=True)
    (d1.with_name("f.bin.part")).write_bytes(GOOD[:len(GOOD) // 2])
    r1 = MP.download_file(f"http://127.0.0.1:{port}/ranged/f.bin", d1,
                          expect_sha=sha_ok, min_bytes=100)
    ok("206 续传拼成完整文件", r1["ok"] and d1.read_bytes() == GOOD, r1)
    ok("结果标记 resumed", r1.get("resumed") is True, r1)
    ok("续传成功后无 .part", not d1.with_name("f.bin.part").exists())

    d2 = tmp / "range2" / "f.bin"
    d2.parent.mkdir(parents=True)
    (d2.with_name("f.bin.part")).write_bytes(b"X" * 500)
    r2 = MP.download_file(f"http://127.0.0.1:{port}/norange/f.bin", d2,
                          expect_sha=sha_ok, min_bytes=100)
    ok("200 忽略 Range 时从头重写", r2["ok"] and d2.read_bytes() == GOOD
       and r2.get("resumed") is False, r2)

    d3 = tmp / "range3" / "f.bin"
    d3.parent.mkdir(parents=True)
    (d3.with_name("f.bin.part")).write_bytes(GOOD + b"tail-tail-tail")
    r3 = MP.download_file(f"http://127.0.0.1:{port}/ranged/f.bin", d3,
                          expect_sha=sha_ok, min_bytes=100)
    ok("416 后清掉重下成功", r3["ok"] and d3.read_bytes() == GOOD, r3)

    d4 = tmp / "range4" / "f.bin"
    d4.parent.mkdir(parents=True)
    (d4.with_name("f.bin.part")).write_bytes(GOOD)
    r4 = MP.download_file(f"http://127.0.0.1:{port}/ranged/f.bin", d4,
                          expect_sha=sha_ok, min_bytes=100)
    ok("part 已完整时直接采用", r4["ok"] and d4.read_bytes() == GOOD and r4.get("resumed"), r4)

    d5 = tmp / "range5" / "f.bin"
    d5.parent.mkdir(parents=True)
    (d5.with_name("f.bin.part")).write_bytes(GOOD[:len(GOOD) // 2])
    r5 = MP.download_file(f"http://127.0.0.1:{port}/weird/f.bin", d5,
                          expect_sha=sha_ok, min_bytes=100)
    ok("200+Content-Range（modelscope 行为）也能续传",
       r5["ok"] and d5.read_bytes() == GOOD, r5)

    print("\n-- 模型对比（注入实例，不碰配置）--")
    hits, detail = MC.filler_hits("我们然后嗯啊呃")
    ok("filler_hits 排除我们/咱们/然后",
       hits == 3 and "我们" not in detail and "然后" not in detail, (hits, detail))
    ok("fillers 来自词表", "呃" in MC.fillers() and "我们" not in MC.fillers())
    # audit 的真实形状是 {检查项: {level, pass, note}}，不是 items 数组
    fake = {"polished": "嗯，第一段。呃，第二段。", "elapsed": 12.3,
            "audit": {"严重截断": {"level": "block", "pass": True, "note": ""},
                      "出处核验": {"level": "warn", "pass": False, "note": "待复核"}},
            "fallback_chunks": 0, "chunks": 1, "backend": "local"}
    row = MC.row_from("测试模型", "原文三百字", fake, {"kind": "local"})
    ok("row 字数/耗时/保留率", row["chars"] == len(fake["polished"])
       and row["elapsed"] == 12.3 and row["keep_ratio"] == round(len(fake["polished"]) / 5, 3), row)
    ok("row 语气词计数", row["filler"] == 2, row["filler_detail"])
    ok("row 硬检查/警告计数", row["hard"] == 0 and row["warn"] == 1,
       (row["hard"], row["warn"]))
    ok("row 带输出全文", row["polished"] == fake["polished"])
    sig = inspect.signature(LP.polish)
    ok("polish 支持 llm 注入", "llm" in sig.parameters and "model_label" in sig.parameters)
    ok("polish 默认参数不变", sig.parameters["llm"].default is None
       and sig.parameters["model_label"].default is None)

    for bad in ("/tmp/x.gguf", "D:/x.gguf", "../x.gguf", "a/b.bin", ""):
        try:
            LP.load_local(bad, log=lambda *_: None)
            ok(f"load_local 拒绝 {bad!r}", False, "未抛异常")
        except ValueError:
            ok(f"load_local 拒绝 {bad!r}", True)
    try:
        LP.load_local("nope/not-there.gguf", log=lambda *_: None)
        ok("load_local 拒绝不存在的文件", False, "未抛异常")
    except ValueError:
        ok("load_local 拒绝不存在的文件", True)

    cfg_before = json.loads((BASE / "config" / "cloud_llm.json").read_text(encoding="utf-8-sig"))
    try:
        MC.run_compare("", [{"kind": "local", "path": "x.gguf"}])
        ok("run_compare 空文本有校验", False, "未抛异常")
    except ValueError:
        ok("run_compare 空文本有校验", True)
    cfg_after = json.loads((BASE / "config" / "cloud_llm.json").read_text(encoding="utf-8-sig"))
    ok("对比模块不写真实配置", cfg_before == cfg_after)


if __name__ == "__main__":
    sys.exit(main())
