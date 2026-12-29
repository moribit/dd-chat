"""Offline native/C/reference verification. Requires Zig-built binaries and a C compiler."""
import argparse, hashlib, json, os, re, subprocess, sys, tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
def run(args,**kw):return subprocess.run([str(x) for x in args],check=True,**kw)
run([sys.executable,"deps/zinn/tools/recurrent_lut.py"])
parser=argparse.ArgumentParser()
parser.add_argument("--model",action="append",default=[])
arguments=parser.parse_args()
cc=os.environ.get("CC","cc")
with tempfile.TemporaryDirectory() as tmp:
    tmp=Path(tmp)
    for name,sources in [("trace",["deps/zinn/portable-c/tests/trace.c"]),("parser",["deps/zinn/portable-c/tests/parser.c"]),("chat-test",["tests/c_chat.c","examples/portable-c/dd_chat.c"]),("chat",["examples/portable-c/main.c","examples/portable-c/dd_chat.c"])]:
        flags=["-fsanitize=address,undefined"] if os.environ.get("SANITIZE")=="1" else []
        run([cc,"-std=c99","-O2","-Wall","-Wextra","-Werror","-pedantic",*flags,"-Ideps/zinn/portable-c","-Iexamples/portable-c",*sources,"deps/zinn/portable-c/zinn_recurrent.c","-o",tmp/name])
    models=[Path("src/test_model.zinn")]+[Path(f"models/gru{h}.zinn") for h in (32,64,128)]+[Path(p) for p in arguments.model]
    smoke=ROOT/"runs/smoke/smoke.zinn"
    if smoke.exists(): models.append(smoke)
    for model in models:
        run([sys.executable,"deps/zinn/tools/recurrent_reference.py",model,tmp/"reference.bin"])
        expected=(tmp/"reference.bin").read_bytes()
        zig=run(["zig-out/bin/dd-trace",model],stdout=subprocess.PIPE).stdout
        c=run([tmp/"trace",model],stdout=subprocess.PIPE).stdout
        assert expected==zig==c,model
        run([tmp/"parser",model])
        print(model,"64-step all-logit/state parity PASS",hashlib.sha256(expected).hexdigest())
    run([tmp/"chat-test","models/gru64.zinn"])
    for h in (32,64,128):
        args=["zig-out/bin/dd-chat","--model",f"models/gru{h}.zinn","--prompt","HELLO","--temperature","0"]
        raw=run(args,stdout=subprocess.PIPE,text=True).stdout
        native=raw.split("Init+BOS_ms:",1)[1].splitlines()[1]
        c=run([tmp/"chat",f"models/gru{h}.zinn","HELLO"],stdout=subprocess.PIPE,text=True).stdout.rstrip("\n")
        assert native==c,(native,c)
    base=["zig-out/bin/dd-chat","--model","models/gru64.zinn"]
    for bad in ["nan","-1","11","0.001"]:
        assert subprocess.run(base+["--temperature",bad],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode!=0
    a=run(base+["--prompt","HELLO","--seed","42","--max-length","1"],stdout=subprocess.PIPE,text=True).stdout
    assert "chars=1 " in a
    interactive=run(base+["--temperature","0"],input="hello\n/reset\n\n"+"A"*129+"\n/quit\n",stdout=subprocess.PIPE,text=True).stdout
    assert "Conversation reset." in interactive and "EmptyInput" in interactive and "InputTooLong" in interactive
print("All offline checks PASS")
