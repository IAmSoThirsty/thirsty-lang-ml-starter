from __future__ import annotations
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
from pathlib import Path
import random
import shutil
import subprocess
import sys

from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, mean_absolute_error, silhouette_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
CAP=65536
KIND=("logistic","linear","tree","cluster","neural")
CONFIGS={"logistic":[0.1,1.0,10.0],"linear":[None],"tree":[2,3,5],"cluster":[2,3,4],"neural":[4,8,12]}


class Refused(Exception):
    pass


def wire(v):
    return json.dumps(v,sort_keys=True,allow_nan=False,separators=(",",":"))


def unique(entries):
    result={}
    for k,v in entries:
        if k in result:
            raise ValueError
        result[k]=v
    return result


def invalid(_):
    raise ValueError


def parse(raw):
    if len(raw)>CAP:
        raise ValueError
    return json.loads(raw.decode("utf-8"),object_pairs_hook=unique,parse_constant=invalid)


def scalar(v):
    if type(v) not in (int,float) or not -10000<=v<=10000 or not math.isfinite(v):
        raise ValueError
    return float(v)


def vector(values):
    if type(values) is not list or len(values)!=2:
        raise ValueError
    return tuple(scalar(x) for x in values)


def fixture(kind):
    result=[]
    for i in range(120):
        bucket=i%3
        a=8*bucket+((i*13)%17)/50+i/10000
        b=5*bucket+((i*7)%19)/70
        y=3*a+2*b+1 if kind=="linear" else int(bucket>0)
        result.append({"x":[a,b],"y":y})
    return result


def dataset(raw,kind):
    if type(raw) is not list or not 30<=len(raw)<=512:
        raise ValueError
    seen=set(); clean=[]
    for row in raw:
        if type(row) is not dict or set(row)!={"x","y"}:
            raise ValueError
        x=vector(row["x"]); y=scalar(row["y"])
        if x in seen:
            raise Refused("duplicate_features_across_splits")
        if kind not in ("linear","cluster") and y not in (0,1):
            raise ValueError
        seen.add(x); clean.append((x,y))
    return clean


class Rule:
    def __init__(self,grants):
        self.grants=grants
        self.bin=shutil.which("thirsty")
        if not self.bin or self.run(["--version"])!=b"Thirsty-Lang 0.9.25\n":
            raise Refused("runtime_mismatch")

    def run(self,argv,incoming=b""):
        try:
            p=subprocess.run([self.bin,*argv],input=incoming,capture_output=True,timeout=30)
        except (OSError,subprocess.TimeoutExpired) as exc:
            raise Refused("runtime_unavailable") from exc
        if p.returncode or p.stderr:
            raise Refused("runtime_refused")
        return p.stdout

    def gate(self,op,count,trials=1):
        data={"op":op,"rows":count,"features":2,"trials":trials,"valid":True,
              **{x:x in self.grants for x in ("train","predict")}}
        p=self.run(["run","--policy",str(ROOT/"runner.tarl"),"--authority","local-ml",
                    "--max-stdin-bytes","1024","--max-stdout-bytes","1024","--max-steps","6000",
                    str(ROOT/"guard.thirsty")],wire(data).encode()+b"\n")
        if parse(p)!={"allow":True}:
            raise Refused("training_or_prediction_not_authorized")


def estimator(kind, param, seed):
    if kind=="linear":
        machine=LinearRegression()
    elif kind=="logistic":
        machine=LogisticRegression(C=param,max_iter=150,random_state=seed)
    elif kind=="tree":
        machine=DecisionTreeClassifier(max_depth=param,random_state=seed)
    elif kind=="cluster":
        machine=KMeans(n_clusters=param,n_init=5,max_iter=80,random_state=seed)
    else:
        machine=MLPClassifier(hidden_layer_sizes=(param,),solver="lbfgs",max_iter=220,
                              max_fun=3000,random_state=seed,alpha=.01)
    return make_pipeline(StandardScaler(),machine)


def score(kind,model,x,y):
    prediction=model.predict(x)
    if kind=="cluster":
        if len(set(prediction))<2 or len(set(prediction))>=len(x):
            return "silhouette",-1.0
        return "silhouette",float(silhouette_score(model[0].transform(x),prediction))
    if kind=="linear":
        return "mae",float(mean_absolute_error(y,prediction))
    return "accuracy",float(accuracy_score(y,prediction))


def train(kind,rows,seed,trials,rule):
    config=CONFIGS[kind][:trials]
    rule.gate("train",len(rows),len(config))
    order=list(range(len(rows))); random.Random(seed).shuffle(order)
    test_n=max(6,len(rows)//5); tune_n=test_n
    masks={"train":order[test_n+tune_n:],"validation":order[test_n:test_n+tune_n],"test":order[:test_n]}
    def block(key):
        return tuple(zip(*(rows[i] for i in masks[key])))
    training=block("train")
    val_x,val_y=block("validation")
    test_x,test_y=block("test")
    if kind in ("logistic","tree","neural") and any(set(ys)!={0.,1.} for ys in (training[1],val_y,test_y)):
        raise Refused("each_split_needs_both_classes")
    best=None; best_value=None; attempts=[]
    with threadpool_limits(limits=1):
        for param in config:
            model=estimator(kind,param,seed)
            model.fit(training[0],None if kind=="cluster" else training[1])
            met,value=score(kind,model,val_x,val_y)
            attempts.append({"parameter":param,"validation":round(value,8)})
            ranking=-value if met=="mae" else value
            if best_value is None or ranking>best_value:
                best,best_value=model,ranking
                selected=param
        metric,result=score(kind,best,test_x,test_y)
    hashes={k:hashlib.sha256(wire([rows[i][0] for i in indices]).encode()).hexdigest()
            for k,indices in masks.items()}
    report={"kind":kind,"seed":seed,"metric":metric,"held_out":round(result,8),
            "sizes":{k:len(z) for k,z in masks.items()},"feature_partition_sha256":hashes,
            "attempts":attempts,"parameter":selected,
            "preprocessing_fit":"training_only","algorithm_provider":"scikit-learn 1.8.0"}
    return best,report


def predict(model,rows,rule):
    if type(rows) is not list or not 1<=len(rows)<=16:
        raise ValueError
    x=[vector(row) for row in rows]
    rule.gate("predict",len(x))
    with threadpool_limits(limits=1):
        y=[round(float(val),8) for val in model.predict(x)]
    return {"predictions":y}


def serve(model,rule,port):
    rule.gate("predict",1)
    class Handler(BaseHTTPRequestHandler):
        timeout=3
        def log_message(self,*_):
            pass
        def result(self,status,data):
            payload=wire(data).encode()
            self.send_response(status); self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(payload))); self.end_headers()
            self.wfile.write(payload)
        def do_POST(self):
            if self.path!="/predict":
                self.result(404,{"error":"not_found"}); return
            try:
                n=int(self.headers.get("Content-Length","-1"))
                if not 1<=n<=4096 or self.headers.get("Transfer-Encoding"):
                    raise ValueError
                data=parse(self.rfile.read(n))
                if type(data) is not dict or set(data)!={"x"}:
                    raise ValueError
                self.result(200,predict(model,data["x"],rule))
            except (ValueError,RecursionError):
                self.result(400,{"error":"invalid_input"})
            except Refused:
                self.result(403,{"error":"prediction_refused"})
    with HTTPServer(("127.0.0.1",port),Handler) as server:
        print(wire({"listening":"127.0.0.1","port":server.server_port}),flush=True)
        server.serve_forever()


def bounded(lo,hi):
    def decode(value):
        n=int(value)
        if not lo<=n<=hi:
            raise argparse.ArgumentTypeError(f"choose {lo} through {hi}")
        return n
    return decode


def main(argv=None):
    p=argparse.ArgumentParser(description="Governed reproducible local ML starter")
    p.add_argument("--grant",action="append",choices=("train","predict"),default=[])
    p.add_argument("--kind",choices=KIND,default="logistic")
    p.add_argument("--seed",type=bounded(0,2**31-1),default=925)
    p.add_argument("--trials",type=bounded(1,3),default=3)
    p.add_argument("--stdin",action="store_true",help="Read a bounded JSON dataset instead of the fixture")
    s=p.add_subparsers(dest="op",required=True)
    s.add_parser("train")
    pred=s.add_parser("predict");pred.add_argument("features",help="JSON array of feature pairs")
    server=s.add_parser("serve");server.add_argument("--port",type=bounded(0,65535),default=0)
    args=p.parse_args(argv)
    try:
        rule=Rule(args.grant)
        rows=dataset(parse(sys.stdin.buffer.read(CAP+1)) if args.stdin else fixture(args.kind),args.kind)
        model,report=train(args.kind,rows,args.seed,args.trials,rule)
        if args.op=="serve":
            serve(model,rule,args.port)
        else:
            print(wire(report if args.op=="train" else predict(model,parse(args.features.encode()),rule)))
        return 0
    except Refused as exc:
        print(wire({"error":str(exc)})); return 2
    except (ValueError,OverflowError,RecursionError):
        print(wire({"error":"invalid_dataset_or_input"})); return 2
    except OSError:
        print(wire({"error":"local_host_error"}));return 3
    except KeyboardInterrupt:
        return 0


if __name__=="__main__":
    raise SystemExit(main())
