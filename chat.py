"""Hibiscus chat on a local Ollama endpoint; the classifier remains separate."""
import argparse
import json
import math
import sys
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, build_opener, ProxyHandler, HTTPRedirectHandler

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from train import CAT, NUM, features

MODEL = "gpt-oss:20b"
PREDICT = "predict_survival"
SYSTEM = (
    "你是 Hibiscus 的对话层。默认用简体中文，结论先说，自然简短。"
    "可以普通聊天和解释表格机器学习。不可把猜测说成史实。"
    "用户要求预测时，先问缺少的参数，不编造；如果用户明确说某项未知才传 null，"
    "后续追问可以沿用本会话用户给过的条件。需要计算时只调用 predict_survival 一次。"
    "不自行捏造预测或声称预测代表因果。"
)
SPEC = {
    "sex": {"type":"string", "enum":["male","female"], "description":"数据集中的性别"},
    "pclass": {"type":"integer", "enum":[1,2,3], "description":"舱等"},
    "age": {"type":["number","null"], "minimum":0, "maximum":120},
    "fare": {"type":["number","null"], "minimum":0},
    "embarked": {"type":["string","null"], "enum":["C","Q","S",None]},
    "sibsp": {"type":"integer", "minimum":0, "maximum":99},
    "parch": {"type":"integer", "minimum":0, "maximum":99},
    "title": {"type":["string","null"], "enum":["Mr","Mrs","Miss","Master","Other",None]},
}
TOOLS = [{"type":"function","function":{
    "name":PREDICT,"description":"Estimate Titanic survival using Hibiscus, not historical lookup.",
    "parameters":{"type":"object","properties":SPEC,"required":list(SPEC),
                  "additionalProperties":False}}}]

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None

def ollama(messages, model=MODEL):
    opts = {"model":model,"messages":messages,"tools":TOOLS,"think":"low","stream":False,
            "options":{"num_ctx":4096,"num_predict":900}}
    req = Request("http://127.0.0.1:11434/api/chat", data=json.dumps(opts).encode(),
                  headers={"Content-Type":"application/json"}, method="POST")
    with build_opener(ProxyHandler({}),NoRedirect()).open(req,timeout=120) as response:
        return json.loads(response.read(1_000_000))["message"]

def validate(args):
    if not isinstance(args,dict) or set(args) != set(SPEC):
        raise ValueError("请补齐性别、舱等、年龄、票价、登船港、同行两类人数和称谓。")
    a = args
    if a["sex"] not in ("male","female") or type(a["pclass"]) is not int or a["pclass"] not in (1,2,3):
        raise ValueError("性别或舱等格式不对。")
    for key in ("sibsp","parch"):
        if type(a[key]) is not int or not 0 <= a[key] <= 99:
            raise ValueError("同行人数必须是 0 到 99 的整数。")
    for key, upper in (("age",120),("fare",100000)):
        value = a[key]
        if value is not None and (type(value) not in (int,float) or
                                  not 0 <= value <= upper or not math.isfinite(value)):
            raise ValueError("年龄或票价不在支持的范围内。")
    for key in ("title","embarked"):
        if a[key] not in SPEC[key]["enum"]:
            raise ValueError("称谓或登船港格式不对。")
    return pd.DataFrame([{
        "Sex":a["sex"], "Pclass":a["pclass"], "Age":float("nan") if a["age"] is None else a["age"],
        "Fare":float("nan") if a["fare"] is None else a["fare"],
        "Embarked":float("nan") if a["embarked"] is None else a["embarked"],
        "FamilySize":1+a["sibsp"]+a["parch"],"Title":a["title"] or "Other",
    }])

def fit_classifier(path):
    data = pd.read_csv(path)
    pre = ColumnTransformer([
        ("num",make_pipeline(SimpleImputer(strategy="median"),StandardScaler()),NUM),
        ("cat",make_pipeline(SimpleImputer(strategy="most_frequent"),
                             OneHotEncoder(handle_unknown="ignore")),CAT),
    ])
    rf = RandomForestClassifier(n_estimators=250,max_depth=8,min_samples_leaf=3,random_state=42)
    fitted = make_pipeline(pre,rf).fit(features(data),data["Survived"])
    return lambda x: float(fitted.predict_proba(x)[0,list(fitted.classes_).index(1)])

class Chat:
    def __init__(self, predict, backend=ollama, style=""):
        self.backend = backend
        self.predict = predict
        self.style = style
        self.turns = []

    def reply(self, prompt):
        system = SYSTEM + ("\n本地表达偏好：" + self.style if self.style else "")
        context = [{"role":"system","content":system}]
        for turn in self.turns[-6:]:
            context.extend(turn)
        current = [{"role":"user","content":prompt}]
        answer = self.backend(context+current)
        calls = answer.get("tool_calls") or []
        if calls:
            try:
                if not isinstance(calls,list) or len(calls) != 1:
                    raise ValueError("一次只计算一组乘客条件。")
                fn = calls[0]["function"]
                if fn["name"] != PREDICT:
                    raise ValueError("这个工具不可用。")
                args = fn["arguments"]
                if isinstance(args,str):
                    args = json.loads(args)
                p = self.predict(validate(args))
                output = (f"Hibiscus 估计的生还概率：{p:.1%}。"
                          "这是表格模型的估计，不是历史事实或因果结论。")
                current.extend([
                    {"role":"assistant","content":"","tool_calls":calls},
                    {"role":"tool","tool_name":PREDICT,"content":json.dumps({"survival_probability":p})},
                ])
            except (KeyError,TypeError,ValueError) as err:
                output = f"没有生成预测：{err}"
        else:
            output = answer.get("content","").strip() or "这次没有收到可显示的答复。"
        current.append({"role":"assistant","content":output})
        self.turns.append(current)
        self.turns = self.turns[-6:]
        return output

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train",type=Path,default=Path("data/train.csv"))
    parser.add_argument("--style",type=Path,help="Local text file of response preferences, not training data")
    parser.add_argument("--once",help="One prompt, then exit")
    args = parser.parse_args()
    try:
        style = args.style.read_text(encoding="utf-8")[:1600] if args.style else ""
        session = Chat(fit_classifier(args.train),style=style)
        if args.once:
            print(session.reply(args.once))
        else:
            while True:
                prompt = input("你> ").strip()
                if prompt.lower() in ("quit","exit","退出"):
                    return
                if prompt:
                    print("Hibiscus>",session.reply(prompt))
    except (EOFError,KeyboardInterrupt):
        return
    except (OSError,ValueError,KeyError) as err:
        print(f"无法完成：{err}。请确认 Kaggle 训练表存在、Ollama 正在运行且已下载 {MODEL}。",file=sys.stderr)
        raise SystemExit(1)

if __name__ == "__main__":
    main()
