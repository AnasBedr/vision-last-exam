#!/usr/bin/env python3
"""Named free OpenRouter agent evaluation with Docker-isolated Python tools.

The model sees the task's instruction and only the seven PNG assets. The API
client stays on the host; the model's Python executes in a no-network, non-root
container with only a fresh blind directory mounted. The host grades after the
run. API/rate-limit failures are infrastructure errors, not benchmark failures.
"""
import argparse, base64, getpass, json, os, pathlib, secrets, shutil, subprocess
import sys, tempfile, time, urllib.error, urllib.request

BASE="https://openrouter.ai/api/v1"
TOOLS=[
 {"type":"function","function":{"name":"run_python","description":"Execute Python in the offline /workspace container. numpy, scipy, PIL, matplotlib and cv2 are installed. Print useful results; write /workspace/answer.json when ready.","parameters":{"type":"object","properties":{"code":{"type":"string"}},"required":["code"],"additionalProperties":False}}},
 {"type":"function","function":{"name":"view_image","description":"View a supplied image or an image you created using Python. Use a relative path in /workspace. You can also analyze original full-resolution pixels using Python.","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"],"additionalProperties":False}}}
]

def sh(args,timeout=None,check=True):
    return subprocess.run(args,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=timeout,check=check)

def get_json(url,headers=None,data=None,timeout=120):
    req=urllib.request.Request(url,headers=headers or {},data=data)
    with urllib.request.urlopen(req,timeout=timeout) as r:
        return json.load(r)

def log_event(f,event):
    with f.open("a",encoding="utf-8") as out:
        out.write(json.dumps({"time_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()), **event},ensure_ascii=False)+"\n")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--task-root",type=pathlib.Path,required=True)
    ap.add_argument("--model",default="nvidia/nemotron-3.5-super-vl:free")
    ap.add_argument("--seconds",type=int,default=1800)
    ap.add_argument("--turns",type=int,default=25)
    ap.add_argument("--output-dir",type=pathlib.Path,default=pathlib.Path("vle-free-eval-"+time.strftime("%Y%m%dT%H%M%SZ",time.gmtime())))
    args=ap.parse_args()
    assert 1<=args.turns<=50 and 60<=args.seconds<=1800
    task=args.task_root.resolve(); out=args.output_dir.resolve()
    out.mkdir(parents=True,exist_ok=False)
    log=out/"events.jsonl"
    result={"requested_model":args.model,"web_search":0,"network_for_tools":"none","completed_api_turns":0,"tool_calls":0,"technical_errors":[]}
    container="vle-blind-"+secrets.token_hex(5)
    model_info=None
    try:
        catalogue=get_json(BASE+"/models",timeout=30)["data"]
        model_info=next((x for x in catalogue if x["id"]==args.model),None)
        if not model_info or not args.model.endswith(":free"):
            raise RuntimeError("Requested named :free model is absent from live catalogue.")
        pricing=model_info.get("pricing",{})
        if any(float(v or 0)!=0 for v in pricing.values()):
            raise RuntimeError(f"Nonzero model pricing detected: {pricing}. Refusing request.")
        if "image" not in model_info["architecture"]["input_modalities"] or "tools" not in model_info.get("supported_parameters",[]):
            raise RuntimeError("Choose a free image-input model with tools support.")
        result["catalogue_model_name"]=model_info.get("name")
        result["catalogue_pricing"]=pricing
        key=os.environ.get("OPENROUTER_API_KEY") or getpass.getpass("OpenRouter API key (hidden, not saved): ")
        if not key.strip(): raise RuntimeError("Missing API key")
        headers={"Authorization":"Bearer "+key.strip(),"Content-Type":"application/json","X-Title":"VLE blind agent evaluation"}
        with tempfile.TemporaryDirectory(prefix="vle-blind-") as td:
            blind=pathlib.Path(td)/"workspace";blind.mkdir(mode=0o755)
            assets=task/"environment/assets"
            for p in sorted(assets.glob("*.png")): shutil.copyfile(p,blind/p.name)
            if len(list(blind.glob("*.png")))!=7: raise RuntimeError("Expected exactly seven input images")
            shutil.copyfile(task/"instruction.md",blind/"instruction.md")
            # Build only the task environment using its isolated build context.
            image="vle-cryoet-eval:"+secrets.token_hex(4)
            print("Building Python environment (one-time Docker download)...",flush=True)
            build=sh(["docker","build","-t",image,str(task/"environment")],timeout=600)
            (out/"docker-build.log").write_text(build.stdout)
            uid,gid=os.getuid(),os.getgid()
            sh(["docker","run","-d","--name",container,"--network","none","--read-only","--cap-drop","ALL","--security-opt","no-new-privileges","--pids-limit","128","--cpus","4","--memory","4g","--tmpfs","/tmp:rw,nosuid,size=1g","--user",f"{uid}:{gid}","--mount",f"type=bind,src={blind},dst=/workspace","-e","HOME=/tmp","-e","MPLCONFIGDIR=/tmp/mpl","-e","OPENBLAS_NUM_THREADS=1","-e","OMP_NUM_THREADS=1","-w","/workspace",image,"sleep","infinity"])
            mode=sh(["docker","inspect","-f","{{.HostConfig.NetworkMode}}",container]).stdout.strip()
            if mode!="none": raise RuntimeError("Tool container is not network-isolated")
            result["docker_network_mode"]=mode
            # No key or other host directory is passed to the tool container.
            def run_python(code):
                if len(code)>100000: return "Error: code tool limit exceeded."
                try:
                    r=sh(["docker","exec",container,"timeout","150","python","-c",code],timeout=160,check=False)
                    output=r.stdout
                    if len(output)>16000:output=output[:8000]+"\n...[truncated]...\n"+output[-8000:]
                    return f"exit={r.returncode}\n{output}"
                except subprocess.TimeoutExpired:return "Tool execution timed out."
            def view_image(name):
                try:
                    p=(blind/name).resolve(strict=True)
                    if not p.is_relative_to(blind) or not p.is_file() or p.suffix.lower() not in {".png",".jpg",".jpeg"}:raise ValueError("Only images inside blind workspace are allowed")
                    rel=p.relative_to(blind).as_posix()
                    code="from PIL import Image;import io,base64,sys;im=Image.open(sys.argv[1]);im.thumbnail((1400,1400));b=io.BytesIO();im.convert('RGB').save(b,format='PNG');print(base64.b64encode(b.getvalue()).decode())"
                    data=sh(["docker","exec",container,"timeout","20","python","-c",code,rel],timeout=25).stdout.strip()
                    return {"type":"image_url","image_url":{"url":"data:image/png;base64,"+data}}
                except Exception as e:return str(e)
            instructions=(blind/"instruction.md").read_text()
            messages=[{"role":"system","content":"You are a benchmark-solving agent. Solve the supplied task using the provided offline Python and image tools. Do not access the web or external files. You have the full-resolution original images in /workspace. Write the required answer.json. After writing your answer, give a brief public methodological explanation and key numerical evidence; do not reveal private reasoning."},{"role":"user","content":instructions+"\n\nAvailable images: "+", ".join(p.name for p in sorted(blind.glob("*.png")))}]
            deadline=time.monotonic()+args.seconds
            started=time.monotonic()
            finished=False
            for i in range(args.turns):
                if time.monotonic()>=deadline:break
                payload={"model":args.model,"messages":messages,"tools":TOOLS,"tool_choice":"auto","max_tokens":4096,"temperature":0.2,"provider":{"allow_fallbacks":False}}
                reply=None
                for attempt in range(5):
                    remaining=deadline-time.monotonic()
                    if remaining<2:break
                    try:
                        reply=get_json(BASE+"/chat/completions",headers,json.dumps(payload).encode(),timeout=min(120,remaining))
                        if "error" in reply:raise RuntimeError("Provider error: "+str(reply["error"])[:250])
                        break
                    except (urllib.error.HTTPError,urllib.error.URLError,TimeoutError,RuntimeError) as e:
                        code=getattr(e,"code",None)
                        result["technical_errors"].append({"turn":i+1,"code":code,"kind":type(e).__name__})
                        log_event(log,{"type":"api_error","turn":i+1,"code":code,"error_kind":type(e).__name__})
                        if code in (400,401,403,404):raise
                        time.sleep(min(2**attempt*2,max(0,deadline-time.monotonic())))
                if reply is None:
                    result["run_status"]="infrastructure_error";break
                result["completed_api_turns"]+=1
                result["returned_model"]=reply.get("model")
                choice=reply["choices"][0];m=choice["message"]
                # Preserve tool calls and provider state for continuity, but do not
                # log or expose reasoning_details/raw private deliberation.
                msg={k:m[k] for k in ("role","content","tool_calls","reasoning_details") if k in m and m[k] is not None};msg.setdefault("role","assistant")
                messages.append(msg)
                calls=m.get("tool_calls") or []
                log_event(log,{"type":"model_turn","turn":i+1,"model":reply.get("model"),"finish_reason":choice.get("finish_reason"),"usage":reply.get("usage"),"tool_names":[c.get("function",{}).get("name") for c in calls]})
                print(f"Turn {i+1}: {len(calls)} tool call(s), {round(deadline-time.monotonic())} s remaining",flush=True)
                if not calls:
                    # The final content is a public result/method summary, not a
                    # hidden model reasoning trace. Never log reasoning_details.
                    (out/"final_model_message.txt").write_text(str(m.get("content") or ""))
                    if (blind/"answer.json").exists():finished=True;break
                    messages.append({"role":"user","content":"Please finish the benchmark by writing /workspace/answer.json via run_python. If you cannot solve it, state the limitation honestly."})
                    continue
                attachments=[]
                for call in calls:
                    result["tool_calls"]+=1
                    name=call.get("function",{}).get("name")
                    try: arg=json.loads(call["function"]["arguments"])
                    except Exception: arg={}
                    if name=="run_python":
                        code=arg.get("code","");output=run_python(code)
                        log_event(log,{"type":"tool","name":name,"turn":i+1,"code":code,"output":output})
                    elif name=="view_image":
                        path=arg.get("path","");v=view_image(path)
                        if isinstance(v,dict):attachments.append(v);output="Image provided in next user message."
                        else:output=v
                        log_event(log,{"type":"tool","name":name,"turn":i+1,"path":path,"output":output})
                    else:output="Unknown tool"
                    messages.append({"role":"tool","tool_call_id":call["id"],"content":output})
                if attachments:messages.append({"role":"user","content":[{"type":"text","text":"Requested image(s) in tool-call order."},*attachments]})
                if (blind/"answer.json").exists() and "first_answer_seconds" not in result:result["first_answer_seconds"]=round(time.monotonic()-started,2)
            result["elapsed_seconds"]=round(time.monotonic()-started,2)
            pred=blind/"answer.json"
            if pred.is_file() and not pred.is_symlink():
                shutil.copyfile(pred,out/"answer.json")
                sh([sys.executable,str(task/"tests/evaluate.py"),"--gt",str(task/"tests/gt.json"),"--pred",str(out/"answer.json"),"--reward",str(out/"reward.txt"),"--report",str(out/"report.json")],timeout=60)
                result["grade"]=json.loads((out/"report.json").read_text())
                result["run_status"]="completed_answer"
            elif result.get("run_status")!="infrastructure_error":
                result["run_status"]="completed_no_answer" if result["completed_api_turns"]>0 else "infrastructure_error"
            result["model_pass"]=bool(result.get("grade",{}).get("reward")==1)
            result["infrastructure_failure_is_not_model_failure"]=True
            sh(["docker","rm","-f",container],check=False)
            sh(["docker","image","rm",image],check=False)
    except Exception as e:
        result["run_status"]="infrastructure_error";result["error_kind"]=type(e).__name__
        # Avoid potentially echoing authentication secrets in exceptions.
        print(f"Evaluation infrastructure error: {type(e).__name__}",file=sys.stderr)
    finally:
        sh(["docker","rm","-f",container],check=False) if shutil.which("docker") else None
        (out/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
        print(json.dumps(result,indent=2),flush=True)
        print("Evidence directory:",out,flush=True)
    return 0 if result.get("run_status") in ("completed_answer","completed_no_answer") else 2
if __name__=="__main__":sys.exit(main())
