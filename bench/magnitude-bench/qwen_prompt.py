import json,sys,time,urllib.request
q="Write a Python function is_palindrome(s) that returns True if s reads the same forwards and backwards ignoring case and non-alphanumeric characters, followed by 3 assert statements testing it. Reply with only one ```python code block."
body={"model":sys.argv[1],"messages":[{"role":"user","content":q}],"max_tokens":600,"stream":True,"reasoning_effort":"none","stream_options":{"include_usage":True}}
req=urllib.request.Request("http://127.0.0.1:10100/inference/v1/chat/completions",data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
t0=time.time();first=last=None;out="";usage=None
with urllib.request.urlopen(req,timeout=3600) as r:
    for line in r:
        line=line.decode().strip()
        if not line.startswith("data:") or line.endswith("[DONE]"): continue
        d=json.loads(line[5:]); usage=d.get("usage") or usage
        for c in d.get("choices",[]):
            t=c.get("delta",{}).get("content")
            if t:
                out+=t; last=time.time(); first=first or last
ct=usage["completion_tokens"]; pt=usage["prompt_tokens"]
print(f"palindrome: prompt={pt} tok ttft={first-t0:.1f}s pp~{pt/(first-t0):.1f} tok/s completion={ct} decode={(ct-1)/(last-first):.2f} tok/s wall={time.time()-t0:.1f}s")
code=out.split("```python")[-1].split("```")[0] if "```" in out else out
open("/tmp/magnitude-smoke/qwen_is_palindrome.py","w").write(code); print(code)
