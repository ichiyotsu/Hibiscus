import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from chat import Chat, validate

ARGS = dict(sex="male",pclass=3,age=22,fare=7.25,embarked="S",sibsp=1,parch=0,title="Mr")

def call(args=ARGS,name="predict_survival"):
    return {"thinking":"hidden","content":"wrong number 99%",
            "tool_calls":[{"function":{"name":name,"arguments":args}}]}

class Tests(unittest.TestCase):
    def test_predict_and_keep_history(self):
        received = []
        responses = iter([call(), {"content":"这是概率估计。", "thinking":"hidden"}])
        def backend(messages):
            received.append(list(messages))
            return next(responses)
        chat = Chat(lambda x: .37,backend,style="先说结论")
        self.assertIn("37.0%",chat.reply("预测"))
        self.assertEqual(chat.reply("什么意思？"),"这是概率估计。")
        self.assertIn("先说结论",received[0][0]["content"])
        self.assertEqual(received[1][3]["role"],"tool")
        self.assertNotIn("hidden",str(received))

    def test_restrictions(self):
        for msg in (call(name="shell"),call({}),call(dict(ARGS,age=float("nan")))):
            c = Chat(lambda _: self.fail("Must not predict"),lambda *_:msg)
            self.assertTrue(c.reply("predict").startswith("没有生成预测"))

    def test_unknowns_and_group_count(self):
        frame = validate(dict(ARGS,age=None,embarked=None,title=None))
        self.assertTrue(frame.Age.isna().all())
        self.assertEqual(frame.FamilySize.iloc[0],2)
        self.assertEqual(frame.Title.iloc[0],"Other")

    def test_loopback_ollama_contract(self):
        from chat import ollama
        records = []
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                records.append((self.path,json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                response = json.dumps({"message":call()}).encode()
                self.send_response(200)
                self.send_header("Content-Length",str(len(response)))
                self.end_headers()
                self.wfile.write(response)
            def log_message(self,*args):
                pass
        # If a real service is already present, do not claim or replace its port.
        try:
            server = HTTPServer(("127.0.0.1",11434),Handler)
        except OSError:
            self.skipTest("Ollama port is already in use")
        thread = threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        try:
            result = Chat(lambda _: .42,ollama).reply("预测一下")
            self.assertIn("42.0%",result)
            self.assertEqual(records[0][0],"/api/chat")
            self.assertEqual(records[0][1]["model"],"gpt-oss:20b")
            self.assertFalse(records[0][1]["stream"])
            self.assertEqual(len(records[0][1]["tools"]),1)
        finally:
            server.shutdown()
            thread.join()
            server.server_close()

if __name__ == "__main__":
    unittest.main()
