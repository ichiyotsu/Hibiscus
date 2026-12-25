"""Run offline, no model downloads, GPU or servers."""
import unittest
from audit import audit, validate_messages
from pilot import final_channel, PILOT_IDS
from review_dev4 import build_blind, report, expected_answer
from api_probe import verify, endpoint
class Tests(unittest.TestCase):
    def test_full_audit(self):
        stats, sft, hold=audit()
        self.assertEqual(stats["sft_total"],96)
        self.assertEqual(len(sft),96)
        self.assertEqual(len(hold),54)
        self.assertEqual(stats["exact_overlap"],0)
        self.assertTrue(all(row["completion"][0]["role"]=="assistant" for row in sft))
    def test_control_tokens_and_bad_roles(self):
        for msgs in (
            [{"role":"assistant","content":"x"}],
            [{"role":"user","content":"<|start|>"}],
            [{"role":"user","content":"abc@example.invalid"}],
        ):
            with self.assertRaises(ValueError):validate_messages(msgs,"user")
    def test_final_channel(self):
        self.assertEqual(final_channel("<|channel|>analysis<|message|>secret<|end|><|channel|>final<|message|>答案<|return|>"),("答案",False))
        self.assertEqual(final_channel("<|channel|>final<|message|>incomplete"),("",True))
        self.assertEqual(final_channel("<|channel|>analysis<|message|>secret<|return|>"),("",True))
    def test_gate_rejects_missing_and_truncated(self):
        _,_,rows=audit()
        selected=[PILOT_IDS[0]]
        good={"selected":selected,"records":[{"model":"base","id":selected[0],"final":"a","truncated":False},
                  {"model":"dev4","id":selected[0],"final":"","truncated":True}]}
        with self.assertRaises(ValueError):build_blind(rows,{"selected":selected,"records":good["records"][:1]},"base","dev4")
        review,key=build_blind(rows,good,"base","dev4")
        for side in ("A","B"):
            review[0][side+"_marks"]=[1,1,1];review[0][side+"_critical"]=False
        result=report(rows,review,key,"base","dev4",good)
        self.assertFalse(result["diagnostic_gate_passed"])
        self.assertFalse(result["promoted"])
        self.assertEqual(result["critical_or_incomplete"]["dev4"],selected)
        review[0]["A"]="altered"
        with self.assertRaises(ValueError):report(rows,review,key,"base","dev4",good)
    def test_exact(self):
        self.assertTrue(expected_answer({"category":"general","expected":"92"},"92"))
        self.assertFalse(expected_answer({"category":"general","expected":"92"},"92元"))
        self.assertTrue(expected_answer({"category":"general","expected":["A","B"]},'["A","B"]'))
    def test_api(self):
        def fixture(url,payload=None):
            if url.endswith("/models"):return {"data":[{"id":"fixture"}]}
            self.assertEqual(len(payload["messages"]),3)
            return {"choices":[{"message":{"content":"湖蓝"}}]}
        self.assertTrue(verify("http://127.0.0.1:7777/v1","fixture",fixture)["exact_fixture_answer"])
        with self.assertRaises(ValueError):endpoint("http://external.example/v1")
if __name__=="__main__":unittest.main()
