import json,sys,time,urllib.request
model=sys.argv[1]; n=int(sys.argv[2]) if len(sys.argv)>2 else 128
body={"model":model,"messages":[{"role":"user","content":("A small red boat drifts slowly past the old stone harbor wall. "*150)+"Summarize."}],"max_tokens":n,"stream":True,"reasoning_effort":"none","stream_options":{"include_usage":True}}
req=urllib.request.Request("http://127.0.0.1:10100/inference/v1/chat/completions",data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
t0=time.time();first=None;chunks=0;usage=None;last=None
with urllib.request.urlopen(req,timeout=1800) as r:
    for line in r:
        line=line.decode().strip()
        if not line.startswith("data:") or line.endswith("[DONE]"): continue
        d=json.loads(line[5:])
        if d.get("usage"): usage=d["usage"]
        for c in d.get("choices",[]):
            dl=c.get("delta",{})
            if dl.get("content") or dl.get("reasoning_content") or dl.get("reasoning"):
                chunks+=1; last=time.time()
                if first is None: first=last
t1=time.time()
ct=(usage or {}).get("completion_tokens",chunks); pt=(usage or {}).get("prompt_tokens")
print(f"prompt_tokens={pt} completion_tokens={ct} chunks={chunks} ttft={first-t0:.2f}s decode={(ct-1)/(last-first):.1f} tok/s total={t1-t0:.1f}s")
print("usage:",usage)
