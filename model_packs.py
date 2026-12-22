"""【新增 v2.18】模型包清单：对账 / 国内镜像优先下载 / SHA-256 校验 / 清单更新检查。

借鉴 say-it 的「模型包自动检查更新、国内镜像优先下载、断点续传」与
Voxt 的「模型按需下载 + SHA-256 + 镜像回退」，按本项目现状落地：

- `inspect()` 拿 `assets/model-catalog.json` 与磁盘实况逐文件对账，
  分清「目录没找到 / 缺文件 / 体积过小 / 哈希不符」；
- `mirrors_for()` 生成有序镜像列表，国内 modelscope 优先，HF 兜底
  （只有显式登记 `hfRepo` 的条目才走 HF，因为 `iic/...` 这类仓库名不通用）；
- `repair()` 只补缺失或损坏的文件，按镜像顺序尝试，写 `.part` 临时文件，
  SHA-256 与体积下限都通过才原子替换；
- `check_update()` 只读远端清单、比对差异并报告，不覆盖本地清单。

设计红线：
1. **绝不覆盖校验通过的现存文件**，也不改 terms/ rules/ prompts/；
2. 所有网络动作都由用户显式触发（命令行或界面按钮），后台不偷偷下大文件；
3. 下载目标必须落在 `modelRoots` 之内，防止清单被改后写到任意位置；
4. 清单更新只报告，是否采用由人决定。
"""

import argparse
import hashlib
import http.client
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import quote, urlparse

BASE = Path(__file__).resolve().parent
CATALOG = BASE / "assets" / "model-catalog.json"
CHUNK = 8 * 1024 * 1024
# 【新增 v2.19】镜像顺序：modelscope（国内）→ hf-mirror（国内）→ huggingface。
# hf-mirror 只对登记了 hfRepo 的条目生效，与 modelscope 的 `iic/...` 仓库名无关。
DEFAULT_MIRRORS = (
    "https://modelscope.cn/models/{repo}/resolve/master/{file}",
    "https://hf-mirror.com/{repo}/resolve/main/{file}",
    "https://huggingface.co/{repo}/resolve/main/{file}",
)
# 国内镜像直连；HF 走环境代理（若配置了的话），代理不通就换下一个镜像。
ENV_PROXY = (os.environ.get("ASR_MODEL_PROXY")
             or os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY") or "")


def load_catalog():
    return json.loads(CATALOG.read_text(encoding="utf-8-sig"))


def sha256(path, chunk=CHUNK) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def repo_of(item) -> str:
    """从 modelscope 模型页 URL 里取 `<owner>/<name>`；也允许 item.repo 覆盖。"""
    if item.get("repo"):
        return str(item["repo"]).strip("/")
    src = str(item.get("source") or "")
    parts = urlparse(src).path.strip("/").split("/")
    if len(parts) >= 3 and parts[0] == "models":
        return "/".join(parts[1:3])
    return ""


def _hf_repo_of(item) -> str:
    """【新增 v2.19】HF 仓库名：`hfRepo` 优先；source 指向 huggingface 时也能推导。"""
    r = str(item.get("hfRepo") or "").strip("/")
    if r:
        return r
    src = urlparse(str(item.get("source") or ""))
    if "huggingface" in (src.netloc or "").lower():
        parts = src.path.strip("/").split("/")
        if len(parts) >= 2:
            return "/".join(parts[:2])
    return ""


def mirrors_for(item, fname, cat=None) -> list:
    """有序镜像 URL：国内优先，失败自动换下一个。

    HF 的仓库名与 modelscope 的 `iic/...` 不通用，所以只有登记了
    `hfRepo`（或 source 是 huggingface 模型页）的条目才加 HF 镜像
    （hf-mirror 在前、huggingface 兜底）；item.mirrors 可整体覆盖模板。
    """
    cat = cat or load_catalog()
    templates = item.get("mirrors") or cat.get("mirrors") or list(DEFAULT_MIRRORS)
    ms_repo = repo_of(item)
    hf_repo = _hf_repo_of(item)
    f = quote(str(fname), safe="/")
    out = []
    for tpl in templates:
        is_hf = ("huggingface.co" in str(tpl)) or ("hf-mirror.com" in str(tpl))
        repo = hf_repo if is_hf else ms_repo
        if not repo:
            continue
        url = str(tpl).replace("{repo}", repo).replace("{file}", f)
        if url not in out:
            out.append(url)
    return out


def _resolve_dir(item, roots):
    """优先用登记 path；找不到再用 find 在 modelRoots 下按目录名兜底。"""
    p = Path(item.get("path") or "")
    if p.is_dir() and any(p.iterdir()):
        return p, "path"
    pat = item.get("find")
    if not pat:
        return None, ""
    best = None
    for root in roots:
        rp = Path(root)
        if not rp.is_dir():
            continue
        try:
            for cand in rp.rglob(pat):
                if not cand.is_dir():
                    continue
                score = sum(1 for f in item.get("files") or []
                            if (cand / f["path"]).is_file())
                if score and (best is None or score > best[0]):
                    best = (score, cand)
        except OSError:
            continue
    return (best[1], "find") if best else (None, "")


def _safe_dest(dest: Path, roots) -> bool:
    """下载目标必须落在登记的 modelRoots 之内，防止清单被改后乱写。"""
    try:
        d = dest.resolve()
        for root in roots:
            r = Path(root).resolve()
            if d == r or r in d.parents:
                return True
    except OSError:
        return False
    return False


def inspect(cat=None, do_hash=False) -> dict:
    """清单 ↔ 磁盘逐文件对账。do_hash=True 时才读大文件算 SHA-256。"""
    cat = cat or load_catalog()
    roots = [str(x) for x in (cat.get("modelRoots") or [])]
    items = []
    for it in cat.get("items") or []:
        d, how = _resolve_dir(it, roots)
        # 目录没找到时用登记位置作下载目标（repair 会创建）
        target = d or Path(str(it.get("path") or ""))
        rec = {"id": it.get("id") or "?", "title": it.get("title") or it.get("id"),
               "kind": it.get("kind") or "", "required": bool(it.get("required")),
               "path": str(target), "resolved_by": how or "未找到",
               "state": "ok", "bytes": 0, "files": len(it.get("files") or []),
               "missing": [], "small": [], "hash_bad": [], "need": []}
        if d is None:
            rec["state"] = "missing"
            rec["missing"] = [f["path"] for f in it.get("files") or []]
            rec["need"] = list(rec["missing"])
            items.append(rec)
            continue
        hashes = it.get("sha256") or {}
        for f in it.get("files") or []:
            name = f["path"]
            fp = d / name
            if not fp.is_file():
                rec["missing"].append(name)
                continue
            size = fp.stat().st_size
            rec["bytes"] += size
            low = int(f.get("minBytes") or 0)
            if low and size < low:
                rec["small"].append(name)
            if do_hash and name in hashes:
                try:
                    if sha256(fp).lower() != str(hashes[name]).lower():
                        rec["hash_bad"].append(name)
                except OSError:
                    rec["hash_bad"].append(name)
        need = []
        for name in rec["missing"] + rec["small"] + rec["hash_bad"]:
            if name not in need:
                need.append(name)
        rec["need"] = need
        if rec["hash_bad"]:
            rec["state"] = "hash_bad"
        elif rec["missing"] or rec["small"]:
            rec["state"] = "incomplete"
        items.append(rec)
    return {"version": cat.get("version"), "generatedFor": cat.get("generatedFor"),
            "catalog_url": cat.get("catalogUrl") or "",
            "mirrors": cat.get("mirrors") or list(DEFAULT_MIRRORS),
            "model_roots": roots, "hashed": bool(do_hash), "items": items,
            "summary": {"total": len(items),
                        "ok": sum(1 for x in items if x["state"] == "ok"),
                        "need_files": sum(len(x["need"]) for x in items),
                        "bad_items": sum(1 for x in items if x["state"] != "ok")}}


def _opener(proxy: str = ""):
    if proxy:
        return urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _unlink_quiet(p: Path):
    try:
        p.unlink()
    except OSError:
        pass


class _BadSource(Exception):
    """这个地址不可用（如远端大小明显不对），应直接换下一个镜像，不重试。"""


class _Interrupted(Exception):
    """读一半断了；保留 .part，下次用 Range 续传。"""


def _verify_part(part: Path, expect_sha="", min_bytes=0):
    """已有的 .part 是否已是一份合格文件。返回 (ok, why)。"""
    if not part.is_file():
        return False, "没有 .part"
    n = part.stat().st_size
    if min_bytes and n < int(min_bytes):
        return False, f"体积 {n} B 小于下限 {min_bytes} B"
    if expect_sha:
        got = sha256(part)
        if got.lower() != str(expect_sha).lower():
            return False, f"SHA-256 不符：期望 {str(expect_sha)[:12]}…，实际 {got[:12]}…"
    return True, ""


def download_file(url, dest: Path, expect_sha="", min_bytes=0,
                  timeout=60, progress=None, retries=1) -> dict:
    """流式下载到 .part，**支持 HTTP Range 断点续传**，校验通过才原子替换。

    【新增 v2.19】借鉴 SphDownloader 的续传做法：
    - `.part` 已有字节时发 `Range: bytes=<已有>-`：206 追加、200 从头写；
    - 416（本地已有不小于远端）→ 已合格就直接采用，否则清掉重下；
    - 断流/网络错**保留** `.part` 以便续传；SHA 不符或体积过小才删（数据已坏）；
    - 4xx（除 408/429）直接换源不重试；网络错误最多重试 retries 次。
    """
    dest = Path(dest)
    part = dest.with_name(dest.name + ".part")
    proxy = ENV_PROXY if "huggingface.co" in urlparse(url).netloc.lower() else ""
    t0 = time.time()
    retries = max(1, int(retries))       # 至少留一次机会：416 清掉后要能重下
    n = 0
    last_err = ""
    for attempt in range(retries + 1):
        have = part.stat().st_size if part.is_file() else 0
        headers = {"User-Agent": "klcz-model-packs"}
        if have > 0:
            headers["Range"] = f"bytes={have}-"
        req = urllib.request.Request(url, headers=headers)
        try:
            # 【修复 v2.18】目录要在使用 .part 之前建好：清单登记了但本机没这个
            # 模型目录时，「按需下载」正是主场景，晚一步会直接 FileNotFoundError。
            dest.parent.mkdir(parents=True, exist_ok=True)
            with _opener(proxy).open(req, timeout=timeout) as r:
                # 【修复 v2.19】不能只看 206：实测 modelscope 对 Range 请求回的是
                # HTTP 200 + Content-Range（+ 分片内容，Content-Length 只是分片长）。
                # 只认状态码会把分片当全量写，所以以 Content-Range 为准。
                total = None
                cr = r.headers.get("Content-Range")
                if cr:
                    m = re.match(r"bytes\s+(\d+)-(\d+)/(\d+|\*)", cr)
                    if not m or int(m.group(1)) != have:
                        # 服务端给的起点和本地不一致：不能拼，清掉重来
                        _unlink_quiet(part)
                        return {"ok": False, "bytes": 0, "url": url,
                                "error": f"续传起点不一致（本地 {have} B）"}
                    if m.group(3) != "*":
                        total = int(m.group(3))
                    mode = "ab"
                else:
                    have = 0                 # 200 无 Content-Range：不支持 Range，从头写
                    mode = "wb"
                    cl = r.headers.get("Content-Length")
                    if cl and cl.isdigit() and not r.headers.get("Content-Encoding"):
                        total = int(cl)
                if total is not None and min_bytes and total < int(min_bytes):
                    raise _BadSource(f"远端大小 {total} B 小于下限 {min_bytes} B（可能是错误页）")
                h = hashlib.sha256()
                if have > 0:
                    with open(part, "rb") as fh:
                        for blk in iter(lambda: fh.read(CHUNK), b""):
                            h.update(blk)
                n = have
                with open(part, mode) as fh:
                    while True:
                        blk = r.read(CHUNK // 8)
                        if not blk:
                            break
                        fh.write(blk)
                        h.update(blk)
                        n += len(blk)
                        if callable(progress):
                            try:
                                progress(n)
                            except Exception:
                                pass
            got = h.hexdigest()
            if total is not None and n != total:
                raise _Interrupted(f"下载中断（{n}/{total} B），续传时会接着下")
            if expect_sha and got.lower() != str(expect_sha).lower():
                _unlink_quiet(part)
                return {"ok": False, "bytes": n, "url": url,
                        "error": f"SHA-256 不符：期望 {str(expect_sha)[:12]}…，实际 {got[:12]}…"}
            if min_bytes and n < int(min_bytes):
                _unlink_quiet(part)
                return {"ok": False, "bytes": n, "url": url,
                        "error": f"体积 {n} B 小于下限 {min_bytes} B（可能是错误页）"}
            os.replace(str(part), str(dest))
            return {"ok": True, "bytes": n, "sha256": got,
                    "elapsed": round(time.time() - t0, 1), "url": url,
                    "resumed": have > 0, "attempts": attempt + 1}
        except urllib.error.HTTPError as he:
            try:
                he.close()
            except Exception:
                pass
            if he.code == 416 and part.is_file():
                size = part.stat().st_size
                ok, why = _verify_part(part, expect_sha, min_bytes)
                if ok:
                    os.replace(str(part), str(dest))
                    return {"ok": True, "bytes": size, "sha256": sha256(dest),
                            "elapsed": round(time.time() - t0, 1), "url": url,
                            "resumed": True, "attempts": attempt + 1}
                _unlink_quiet(part)      # 已下完但不合格：清掉，下一轮从头下
                last_err = f"HTTP 416：{why}"
            else:
                last_err = f"HTTP {he.code}"
                if 400 <= he.code < 500 and he.code not in (408, 429):
                    return {"ok": False, "bytes": n, "url": url,
                            "error": f"HTTPError: HTTP Error {he.code}"}
        except _BadSource as exc:
            return {"ok": False, "bytes": n, "url": url, "error": str(exc)}
        except _Interrupted as exc:
            last_err = str(exc)
        except http.client.IncompleteRead as exc:
            last_err = f"连接中断：{exc}"
        except Exception as exc:
            last_err = f"{exc.__class__.__name__}: {exc}"
        if attempt < retries:
            time.sleep(0.3)
    return {"ok": False, "bytes": n, "url": url, "error": last_err or "下载失败"}


def repair(ids=None, cat=None, dry_run=False, progress=None, inspect_first=True) -> dict:
    """按镜像顺序补齐缺失 / 哈希不符的文件；返回逐文件明细。"""
    cat = cat or load_catalog()
    # 【新增 v2.18】预演只列清单，不必读 10 GB 权重算哈希；真修复才校验。
    st = inspect(cat, do_hash=not dry_run) if inspect_first else None
    roots = [str(x) for x in (cat.get("modelRoots") or [])]
    want = set(ids) if ids else None
    by_id = {it.get("id"): it for it in cat.get("items") or []}
    hashes_by_id = {it.get("id"): (it.get("sha256") or {})
                    for it in cat.get("items") or []}
    min_by_id = {it.get("id"): {f["path"]: int(f.get("minBytes") or 0)
                                for f in it.get("files") or []}
                 for it in cat.get("items") or []}
    rows = []
    for rec in (st or inspect(cat, do_hash=not dry_run))["items"]:
        mid = rec["id"]
        if want is not None and mid not in want:
            continue
        it = by_id.get(mid) or {}
        base = Path(rec["path"])
        for name in rec["need"]:
            dest = base / name
            urls = mirrors_for(it, name, cat)
            row = {"id": mid, "file": name, "mirrors": len(urls),
                   "attempts": [], "ok": False}
            if not _safe_dest(dest, roots):
                row["error"] = "目标不在 modelRoots 内，拒绝写入"
                rows.append(row)
                continue
            if not urls:
                row["error"] = "没有可用镜像（未登记 repo / hfRepo）"
                rows.append(row)
                continue
            if dry_run:
                row["ok"] = True
                row["dry_run"] = True
                row["would_use"] = urls[0]
                row["would_try"] = urls      # 完整顺序：失败会自动往后换
                rows.append(row)
                continue
            if callable(progress):
                try:
                    progress(f"{rec['title']} / {name}", len(rows))
                except Exception:
                    pass
            for url in urls:
                r = download_file(url, dest,
                                  expect_sha=(hashes_by_id.get(mid) or {}).get(name, ""),
                                  min_bytes=(min_by_id.get(mid) or {}).get(name, 0))
                row["attempts"].append({"url": url, "ok": r["ok"],
                                        "error": r.get("error", "")})
                if r["ok"]:
                    row.update(ok=True, used=url, bytes=r["bytes"],
                               elapsed=r["elapsed"])
                    break
            if not row["ok"]:
                row["error"] = "；".join(a["error"] for a in row["attempts"] if a["error"])[:300]
            rows.append(row)
    ok = sum(1 for r in rows if r["ok"])
    return {"ok": ok, "failed": len(rows) - ok, "dry_run": bool(dry_run),
            "rows": rows, "after": inspect(cat, do_hash=bool(not dry_run))["summary"]}


def check_update(cat=None, timeout=15) -> dict:
    """只读远端清单，比对版本与条目差异；网络不通就明确报「跳过」。"""
    cat = cat or load_catalog()
    url = str(cat.get("catalogUrl") or "")
    out = {"reachable": False, "url": url,
           "local_version": cat.get("version"), "remote_version": None,
           "changed": False, "changes": [], "message": ""}
    if not url:
        out["message"] = "未登记 catalogUrl，跳过远端检查"
        return out
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "klcz-model-packs"})
        with _opener(ENV_PROXY if "github" in url else "").open(req, timeout=timeout) as r:
            remote = json.loads(r.read().decode("utf-8-sig"))
        out["reachable"] = True
        out["remote_version"] = remote.get("version")
        if remote.get("version") != cat.get("version"):
            out["changes"].append(f"清单版本 {cat.get('version')} → {remote.get('version')}")
        lid = {x.get("id") for x in cat.get("items") or []}
        rid = {x.get("id") for x in remote.get("items") or []}
        for x in sorted(rid - lid):
            out["changes"].append(f"新增条目 {x}")
        for x in sorted(lid - rid):
            out["changes"].append(f"远端缺少条目 {x}")
        local_items = {x.get("id"): x for x in cat.get("items") or []}
        for x in remote.get("items") or []:
            a = local_items.get(x.get("id"))
            if not a:
                continue
            af = {f["path"] for f in a.get("files") or []}
            bf = {f["path"] for f in x.get("files") or []}
            if af != bf:
                out["changes"].append(f"{x.get('id')} 文件清单有变")
            ah, bh = a.get("sha256") or {}, x.get("sha256") or {}
            diff = [k for k in set(ah) & set(bh) if ah[k] != bh[k]]
            if diff:
                out["changes"].append(f"{x.get('id')} 有 {len(diff)} 个文件哈希更新")
        out["changed"] = bool(out["changes"])
        out["message"] = ("远端清单有变化（只报告，不自动覆盖）" if out["changed"]
                          else "已是最新")
    except Exception as exc:
        out["message"] = f"远端清单不可达，跳过：{exc.__class__.__name__}: {exc}"[:200]
    return out


def _print_status(st):
    print(f"清单 v{st['version']} · {st['generatedFor']} · "
          f"{st['summary']['ok']}/{st['summary']['total']} 项完好 · "
          f"待补 {st['summary']['need_files']} 个文件"
          + ("（已校验哈希）" if st["hashed"] else ""))
    print("镜像顺序：" + " → ".join(st["mirrors"]))
    for x in st["items"]:
        flag = {"ok": "OK  ", "missing": "缺失", "incomplete": "不全",
                "hash_bad": "哈希"}.get(x["state"], "?")
        extra = ""
        if x["need"]:
            extra = " · 需补 " + "、".join(x["need"][:4])
            if len(x["need"]) > 4:
                extra += f" 等 {len(x['need'])} 个"
        print(f"  [{flag}] {x['title']}（{x['id']}）{extra}")


def main():
    ap = argparse.ArgumentParser(description="模型包清单对账 / 镜像回退下载 / 更新检查")
    ap.add_argument("cmd", nargs="?", default="check",
                    choices=["check", "verify", "update", "repair"])
    ap.add_argument("--id", action="append", help="只处理指定条目（可重复）")
    ap.add_argument("--dry-run", action="store_true", help="只列出将要下载的文件，不真下")
    a = ap.parse_args()
    cat = load_catalog()
    if a.cmd in ("check", "verify"):
        _print_status(inspect(cat, do_hash=(a.cmd == "verify")))
    elif a.cmd == "update":
        u = check_update(cat)
        print(f"远端：{'可达' if u['reachable'] else '不可达'} · {u['message']}")
        for c in u["changes"]:
            print("  -", c)
    else:
        r = repair(a.id, cat=cat, dry_run=a.dry_run)
        print(f"{'预演' if a.dry_run else '修复'}：成功 {r['ok']} · 失败 {r['failed']}")
        for row in r["rows"]:
            line = f"  {row['id']} / {row['file']}"
            if row.get("dry_run"):
                print(line + " → " + row["would_use"])
            elif row["ok"]:
                print(line + f" ✓ {row['bytes'] / 1048576:.1f} MB / {row['elapsed']}s · "
                      + urlparse(row["used"]).netloc)
            else:
                print(line + " ✗ " + row.get("error", ""))
        print(f"修复后：{r['after']['ok']}/{r['after']['total']} 项完好，"
              f"待补 {r['after']['need_files']} 个文件")


if __name__ == "__main__":
    main()
