import os, sys, time, json, urllib.parse, urllib.request, urllib.error
import fcntl
# 内核 现在 跑 在 11251 (11250 那 条 老 plist 已经 不用 了) —— 
# 端口 写 死 11250 的 时候, 跑批 直接 "Connection refused", 一 片 都 出 不 来.
BASE = os.environ.get("MLX_BASE") or "http://127.0.0.1:11251"
DONE=os.path.expanduser("~/.ours/mlx_server/done.json")
BATCH_LOCK=os.path.expanduser("~/.ours/.mlx-batch.lock")


def _take_batch_lock():
    """**跑批 排他锁** —— 一台 机器 只 允许 一个 跑批.

    为什么: 之前 点 两次 「批量出片」 就会 起 **两个** run_full.py —— 两个 都 往
    同一个 视频 服务 发 请求, 画面 上 就是 "两个 在 跑". GPU 锁 会 让 它们 排队,
    但 两个 批次 互相 插队, done.json 还会 互相 覆盖.
    用 fcntl.flock: 进程 死 了 锁 自动 释放, 不会 留 死锁.
    """
    os.makedirs(os.path.dirname(BATCH_LOCK), exist_ok=True)
    fh=open(BATCH_LOCK,"a+")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        try:
            fh.seek(0); who=fh.read().strip()
        except Exception:
            who=""
        fh.close()
        print("已经有 一个 跑批 在 跑 (%s) —— 一次 只 跑 一个, 不 起 第二个." % (who or "未知"),
              file=sys.stderr, flush=True)
        sys.exit(3)
    try:
        fh.seek(0); fh.truncate()
        fh.write("%d %s\n" % (os.getpid(), time.strftime("%H:%M:%S")))
        fh.flush()
    except Exception:
        pass
    return fh
def load_done():
    try:
        d=json.load(open(DONE))
        return d if isinstance(d,dict) else {}
    except Exception: return {}
def save_done(d):
    json.dump(d,open(DONE,"w"))
def get(path, timeout=7200, retries=4):
    for a in range(retries):
        try:
            return json.loads(urllib.request.urlopen(BASE+path, timeout=timeout).read())
        except urllib.error.HTTPError as e:
            if e.code==409:
                print("  409, 等 30s 重试",file=sys.stderr,flush=True); time.sleep(30); continue
            raise
        except Exception as e:
            print("  重试:",e,file=sys.stderr,flush=True); time.sleep(10)
    return {"error":"超时/失败"}
def read_params():
    import os
    p=os.path.expanduser("~/.ours/mlx_server/batch_params.json")
    d={"shots":["/tmp/mv_zh_shots.txt","/tmp/mv_en_shots.txt"],"sec":5,"steps":12,"resume":True}
    if os.path.exists(p):
        try:
            import json as _j
            d.update(_j.load(open(p)))
            print("[run_full] 读 到 batch_params:",d,flush=True)
        except Exception as e:
            print("[run_full] batch_params 解 析 失 败, 用 默 认:",e,flush=True)
    return d
def parse_shots(path):
    """镜头 脚 本 行 格式: [N] prompt. 无 前 缀 的 裸 prompt 也 收."""
    out=[]
    for l in open(path).read().split("\n"):
        l=l.strip()
        if not l: continue
        if "] " in l and l[0]=="[":
            out.append(l.split("] ",1)[1].strip())
        else:
            out.append(l)
    return out
def main():
    _batch_fh=_take_batch_lock()      # 一次 只 跑 一个 跑批 (见 _take_batch_lock)
    _ = _batch_fh                      # 保住 文件句柄 (flock 靠 它 活着)
    P=read_params()
    shots=P.get("shots",["/tmp/mv_zh_shots.txt","/tmp/mv_en_shots.txt"])
    # 每 个 脚 本 自 成 一 组, 组 名 取 文 件 名 干 (去 掉 _shots.txt 尾 缀)
    groups=[]
    for sp in shots:
        gname=os.path.splitext(os.path.basename(sp))[0].replace("_shots","") or "g"
        ps=parse_shots(sp)
        groups.append((gname,ps))
    sec=float(P.get("sec",5)); steps=int(P.get("steps",12)); resume=bool(P.get("resume",True))
    # ⚠ 条 与 条 之间 的 冷却 —— **这条 是 产能 的 关键**, 不 是 内存.
    # 实测 (249, 249 号 机, 832x480 / 12 步 / 14,863 行):
    #   连着 出:  第 1 条 538 秒 (32~53 秒/步) -> 第 2 条 2054 秒
    #             (56 -> 252 -> 123 秒/步, 一路 爬 4 倍).
    #   空 180 秒: 第 3 条 又 回到 32.2 / 31.4 / 31.5 秒/步 —— 满血 恢复.
    # 原因: Apple 平台 在 GPU **持续 满载** 时 进入 低功耗 状态 (空载 150 秒
    # 就 完全 恢复). 这是 平台 行为, 代码 改 不动 —— 只能 用 冷却 换 频率.
    # 不 冷却: 一条 ~2050 秒 -> 240 条 ≈ 137 小时.
    # 冷却:   一条 ~540 秒  + 180 秒 -> 240 条 ≈ 48 小时.
    cooldown=float(P.get("cooldown",180))
    jobs=[]
    for gname,ps in groups:
        for i,p in enumerate(ps):
            jobs.append((gname,p,i))
    done=load_done()
    if resume:
        jobs=[j for j in jobs if f"{j[0]}-{j[2]:02d}" not in done]
    else:
        done={}
    if not jobs:
        print("全量已完成, 无剩余",flush=True); return
    print(f"全量 {len(jobs)+len(done)} 片, 已完成 {len(done)}, 剩余 {len(jobs)}",flush=True)
    sid=get("/session?kind=video")["session"]; print("sid=",sid,flush=True)
    t0=time.time()
    if cooldown>0 and len(jobs)>1:
        print(f"条 与 条 之间 冷却 {cooldown:.0f} 秒 (让 GPU 回到 满频)",flush=True)
    for idx,(lang,prompt,pi) in enumerate(jobs):
        if idx>0 and cooldown>0:
            print(f"冷却 {cooldown:.0f} 秒 ...",flush=True)
            time.sleep(cooldown)
        q=urllib.parse.urlencode({"session":sid,"prompt":prompt,"sec":sec,"steps":steps,"seed":pi%50})
        d=get("/video?"+q, retries=6)
        if "url" in d:
            print(f"[{lang} {pi:02d}] -> {d['url']}  ({idx+1}/{len(jobs)}, {int((time.time()-t0)//60)}min)",flush=True)
            done[f"{lang}-{pi:02d}"]={"url":d["url"],"ts":time.time()}
            save_done(done)
        else:
            print(f"[{lang} {pi:02d}] 失败 {d} — 保留 sid, 不 close, 退出 (重启续跑)",flush=True)
            break
    else:
        print(get(f"/session/close?sid={sid}"),flush=True)
        print("全量完成",int((time.time()-t0)//60),"min",flush=True)
if __name__=="__main__": main()
