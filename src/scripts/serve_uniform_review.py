"""Loopback-only review server. All logs/PID metadata stay in the server project."""
import json,socket,subprocess
from pathlib import Path
from cvgte.uniform_experiment import OUT
from cvgte.training import atomic_json
port=18770
s=socket.socket();s.settimeout(1)
in_use=s.connect_ex(("127.0.0.1",port))==0;s.close()
if in_use:
    print("PORT_ALREADY_IN_USE",port);raise SystemExit(0)
python="/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/envs/selfmvgte/bin/python"
log=open(OUT/"http.log","ab")
process=subprocess.Popen([python,"-m","http.server",str(port),"--bind","127.0.0.1","--directory",str(OUT)],
    stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
atomic_json(OUT/"http_server.json",{"pid":process.pid,"port":port,"bind":"127.0.0.1","root":str(OUT)})
print("REVIEW_SERVER",process.pid,port)
