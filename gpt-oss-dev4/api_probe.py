"""Verify a locally authorized OpenAI-compatible text API; no public host or credentials."""
import argparse, json, urllib.request, urllib.parse
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):return None

def request_json(url, payload=None):
    r=urllib.request.Request(url,data=(json.dumps(payload).encode() if payload else None),
      headers={"Content-Type":"application/json"},method="POST" if payload else "GET")
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
    with opener.open(r,timeout=30) as res:
        raw=res.read(1_000_001)
        if len(raw)>1_000_000:raise ValueError("API response too large")
        return json.loads(raw)
def endpoint(base):
    p=urllib.parse.urlsplit(base)
    if p.scheme!="http" or p.hostname not in {"127.0.0.1","localhost","::1"} or p.username or p.password or p.query or p.fragment or p.path.rstrip("/")!="/v1":
        raise ValueError("only explicitly selected local loopback /v1 endpoint")
    return base.rstrip("/")
def verify(base,model,fetch=request_json):
    base=endpoint(base)
    listed=fetch(base+"/models")
    if model not in [x.get("id") for x in listed["data"]]:raise ValueError("requested model not listed")
    # Test history payload transport; this is not a model quality test.
    prompt=[{"role":"user","content":"此测试记录的颜色叫湖蓝。"},{"role":"assistant","content":"这次记录是湖蓝。"},
            {"role":"user","content":"刚才的颜色？只回答颜色。"}]
    result=fetch(base+"/chat/completions",{"model":model,"messages":prompt,"stream":False,"temperature":0})
    message=result["choices"][0]["message"]
    content=message.get("content")
    if not isinstance(content,str) or not content.strip() or "<|" in content or "<think>" in content:
        raise ValueError("missing final text or invalid reasoning envelope")
    return {"models_ok":True,"chat_schema_ok":True,"history_sent":3,
            "exact_fixture_answer":content.strip()=="湖蓝",
            "limitations":"One fixture; not evidence of model promotion or streaming."}
def self_test():
    def fixture(url,payload=None):
        if url.endswith("/models"):return {"data":[{"id":"fixture"}]}
        if len(payload["messages"])!=3:raise RuntimeError("history missing")
        return {"choices":[{"message":{"role":"assistant","content":"湖蓝"}}]}
    assert verify("http://127.0.0.1:7777/v1","fixture",fixture)["exact_fixture_answer"]
    for forbidden in ("https://example.com/v1","http://127.0.0.1/v1?key=x","http://localhost@evil.com/v1"):
        try:endpoint(forbidden)
        except ValueError:continue
        raise AssertionError("invalid endpoint accepted")
    print("offline API contract fixture passed; no model/server contacted")
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url");p.add_argument("--model");p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:self_test()
    else:
        if not a.base_url or not a.model:p.error("--base-url and --model required")
        print(json.dumps(verify(a.base_url,a.model),ensure_ascii=False))
if __name__=="__main__":main()
