"""Run a fixed SOB split through a standard OpenAI-compatible inference API."""
import argparse,base64,mimetypes,os,time
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request,build_opener,HTTPRedirectHandler
from urllib.error import HTTPError
from sob_contract import diagnostic,dump,loads,messages,read_jsonl,response,write_jsonl

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

def benchmark(rows,base,model,max_tokens,constrain,image_root,key=None,timeout=180,no_think=False):
    parsed=urlsplit(base)
    if parsed.username or parsed.password or parsed.query or parsed.fragment or not (
       parsed.scheme=="https" or parsed.scheme=="http" and parsed.hostname in {"127.0.0.1","localhost","::1"}):
        raise ValueError("Use an HTTPS inference endpoint or local loopback HTTP.")
    endpoint=base.rstrip("/")+"/chat/completions"
    opener=build_opener(NoRedirect())
    for row in rows:
        start=time.perf_counter()
        url=None
        if row.get("image"):
            root=image_root.resolve()
            image=(root/row["image"]).resolve()
            mime=mimetypes.guess_type(image.name)[0]
            if not image.is_relative_to(root) or mime not in {"image/png","image/jpeg","image/webp"} or image.stat().st_size>10_000_000:
                raise ValueError("Expected local PNG/JPEG/WebP inside image root, <=10 MB.")
            url="data:"+mime+";base64,"+base64.b64encode(image.read_bytes()).decode("ascii")
        body={"model":model,"messages":messages(row,url),"temperature":0,"max_tokens":max_tokens,"stream":False}
        if no_think:body["chat_template_kwargs"]={"enable_thinking":False}
        if constrain:
            body["response_format"]={"type":"json_schema","json_schema":{"name":"sob_extract","schema":row["json_schema"]}}
        headers={"Content-Type":"application/json"}
        if key:headers["Authorization"]="Bearer "+key
        candidate=None;tokens=None;error=None
        try:
            with opener.open(Request(endpoint,data=dump(body).encode("utf-8"),headers=headers,method="POST"),timeout=timeout) as f:
                v=loads(f.read(4_000_000).decode("utf-8"))
            choice=v["choices"][0]
            candidate=choice["message"]["content"]
            tokens=(v.get("usage") or {}).get("prompt_tokens")
            if choice.get("finish_reason")=="length":error="output_limit"
        except HTTPError as e:
            error=f"HTTP {e.code}"
        except (OSError,ValueError,KeyError,TypeError,IndexError) as e:
            error=type(e).__name__
        yield response(row,model,candidate,time.perf_counter()-start,error,tokens)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("input",type=Path); p.add_argument("--out",type=Path,required=True)
    p.add_argument("--base-url",default="http://127.0.0.1:8000/v1")
    p.add_argument("--model",default="Qwen/Qwen3.5-4B")
    p.add_argument("--limit",type=int,default=10);p.add_argument("--max-output",type=int,default=2048)
    p.add_argument("--constrain",action="store_true")
    p.add_argument("--qwen-no-think",action="store_true",help="vLLM/Qwen extension; omit for strict standard API servers.")
    a=p.parse_args()
    if a.limit<0 or a.max_output<1:p.error("Invalid limits.")
    rows=read_jsonl(a.input)
    if a.limit:rows=rows[:a.limit]
    if not rows:p.error("No evaluation records.")
    if a.out.exists():p.error("Output already exists.")
    result=list(benchmark(rows,a.base_url,a.model,a.max_output,a.constrain,a.input.parent,os.environ.get("SOB_API_KEY"),no_think=a.qwen_no_think))
    write_jsonl(a.out,result); print(dump(diagnostic(result)))
