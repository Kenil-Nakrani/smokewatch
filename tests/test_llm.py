"""LLM layer tests with a fake client, so they run without Ollama or a GPU."""
from backend.llm import NOT_FOUND, alert_facts, answer_question, fact_check, write_report

ALERT = {"id": 7, "created": 1700000000.0, "source": "cam1", "frame_index": 42,
         "level": "Confirmed Fire", "reason": "smoke grew 25% over 5 frames",
         "snapshot": "x.jpg", "feedback": None}


class FakeClient:
    def __init__(self, reply=None, error=None):
        self.reply, self.error = reply, error

    def generate(self, model, prompt):
        if self.error:
            raise self.error
        return self.reply


def test_good_report_passes():
    text = "Confirmed Fire on camera cam1 at frame 42: smoke grew 25% over 5 frames."
    r = write_report(ALERT, "m", FakeClient(text))
    assert r["source"] == "llm" and r["text"] == text


def test_made_up_number_falls_back_to_template():
    r = write_report(ALERT, "m", FakeClient("Confirmed Fire, 300 acres burning on cam1."))
    assert r["source"] == "template" and "Alert 7" in r["text"]


def test_changed_level_falls_back():
    ok, why = fact_check("Possible Fire on cam1.", alert_facts(ALERT))
    assert not ok


def test_timeout_falls_back():
    r = write_report(ALERT, "m", FakeClient(error=TimeoutError()))
    assert r["source"] == "template"


def test_qa_blocks_made_up_numbers_and_handles_errors():
    assert answer_question("wind?", [ALERT], "m", FakeClient("Wind is 35 mph."))["text"] == NOT_FOUND
    assert answer_question("q", [ALERT], "m", FakeClient(error=OSError()))["text"] == NOT_FOUND
    assert answer_question("q", [], "m", FakeClient("x"))["text"] == NOT_FOUND
    ok = answer_question("How many alerts?", [ALERT], "m", FakeClient("There is 1 alert."))
    assert ok["source"] == "llm"


def test_qa_prompt_has_python_totals():
    class Spy(FakeClient):
        def generate(self, model, prompt):
            self.prompt = prompt
            return "ok"
    spy = Spy()
    answer_question("How many?", [ALERT, {**ALERT, "id": 8}], "m", spy)
    assert '"total_alerts": 2' in spy.prompt and '"Confirmed Fire": 2' in spy.prompt
