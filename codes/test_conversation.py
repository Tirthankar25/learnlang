"""Tests for conversation.py (AuTutA's conversation mode). Run: python -m pytest test_conversation.py -q"""

import asyncio
import json
import os

import conversation as cv

LESSONS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lessons")
CHECKED = cv.default_checked(LESSONS_DIR)


def run(coro):
    return asyncio.run(coro)


def fake_llm(*replies):
    """An LLM that answers with these dicts (as JSON) in order, and remembers what it was sent."""
    queue = list(replies)
    calls = []

    async def llm(messages, temperature=0.3):
        calls.append(messages)
        r = queue.pop(0)
        if isinstance(r, Exception):
            raise r
        return r if isinstance(r, str) else json.dumps(r, ensure_ascii=False)

    llm.calls = calls
    return llm


def reply(status="clear", meant_en="My name is Ram.", reply_en="Nice to meet you! Where is your house?", pick=0):
    return {"status": status, "meant_en": meant_en, "reply_en": reply_en, "pick": pick}


def new(scenario="classroom", *replies, translate=None, checked=CHECKED):
    return cv.Conversation(cv.SCENARIOS_BY_ID[scenario], fake_llm(*replies), checked=checked, translate=translate)


async def sarvam(en):
    return {"Nice to meet you! Where is your house?": "ನಿಮ್ಮನ್ನು ನೋಡಿ ಸಂತೋಷ ಆಯ್ತು! ನಿಮ್ಮ ಮನೆ ಎಲ್ಲಿದೆ?"}.get(en, "ಸರಿ.")


# ---- scenarios and the opening

def test_scenarios_are_the_seven_tracks_with_kannada_openers():
    assert [s.id for s in cv.SCENARIOS] == ["classroom", "family", "shopping", "travel", "education",
                                             "religious", "entertainment"]
    for s in cv.SCENARIOS:
        assert cv.has_kannada(s.opener_kn) and cv.clean_kn(s.opener_kn) == s.opener_kn
        assert not cv.has_kannada(s.opener_en)
        assert len(CHECKED.lines_for(s.id)) >= 10, s.id


def test_opening_is_the_hand_written_line():
    c = new("shopping")
    t = c.opening()
    assert t.kn == cv.SCENARIOS_BY_ID["shopping"].opener_kn and t.status == "open"
    assert t.to_json()["roman"].startswith("Banni banni!")


# ---- the prompt: English letters only, and small

def test_prompt_has_no_kannada_script():
    c = new("classroom", reply())
    c.opening()
    run(c.handle("ನಾನು ಜಯನಗರದಿಂದ ಬಂದೆ", "kn"))
    msgs = c.llm.calls[0]
    assert not any(cv.has_kannada(m["content"]) for m in msgs)
    assert msgs[0]["role"] == "system" and "Bengaluru" in msgs[0]["content"] and "0. " in msgs[0]["content"]
    assert [m["role"] for m in msgs[1:]] == ["assistant", "user"]
    assert json.loads(msgs[1]["content"])["meaning"].startswith("Hello!")
    assert msgs[2]["content"] == 'The learner said: "Nānu jayanagaradinda bande"'


def test_prompt_stays_small_and_picks_lines_about_the_talk():
    c = new("shopping")
    c.opening()
    for _ in range(8):
        c.history += [{"role": "assistant", "kn": "ಸರಿ.", "en": "Okay."}, {"role": "user", "kn": "ಹಾಲು, ಮೊಸರು ಎಷ್ಟು?", "en": ""}]
    msgs = c.messages()
    assert sum(cv.estimate_tokens(m["content"]) for m in msgs) <= cv.PROMPT_TOKENS
    assert "ಹಾಲು" in c.prompt_bank[0][0]


def test_a_long_talk_never_overruns_the_prompt_budget():
    for sc in cv.SCENARIOS:
        c = new(sc.id)
        c.opening()
        for _ in range(20):
            c.history += [{"role": "user", "kn": "ಮಿಲನಕ್ಕೆ ಶಿಕ್ಷಕ ಶಿಕ್ಷಕಗಳು ವಿದ್ಯಾರ್ಥಿಗಳು ಭೇಟಿ ಮಾಡಿ", "en": ""},
                          {"role": "assistant", "kn": "ಚೆನ್ನಾಗಿದೆ! ನಿಮಗೆ ಯಾವ ಸಿನಿಮಾ ಇಷ್ಟ?", "en": "Nice! What film do you like?"}]
        msgs = c.messages()
        assert sum(cv.estimate_tokens(m["content"]) + 5 for m in msgs) <= cv.PROMPT_TOKENS, sc.id


# ---- what AuTutA says: never the model's own Kannada

def test_reply_is_the_checked_line_the_model_picked():
    c = new("classroom", reply(pick=1))
    c.opening()
    t = run(c.handle("ನಾನು ಜಯನಗರದಿಂದ ಬಂದೆ", "kn"))
    assert t.kn.startswith(c.prompt_bank[1][0]) and c.last_llm["source"] == "bank" and t.status == "reply"


def test_reply_is_a_sarvam_translation_when_there_is_one():
    c = new("classroom", reply(), translate=sarvam)
    c.opening()
    t = run(c.handle("ನಾನು ಜಯನಗರದಿಂದ ಬಂದೆ", "kn"))
    assert t.kn == "ನಿಮ್ಮನ್ನು ನೋಡಿ ಸಂತೋಷ ಆಯ್ತು! ನಿಮ್ಮ ಮನೆ ಎಲ್ಲಿದೆ?" and t.en == "Nice to meet you! Where is your house?"


def test_no_pick_means_the_checked_line_closest_in_meaning():
    c = new("classroom", reply(reply_en="What is your name?", pick=-1))
    c.opening()
    t = run(c.handle("ನಮಸ್ಕಾರ", "kn"))
    assert c.last_llm["source"] == "closest" and "name" in t.en.lower()


def test_a_line_just_said_is_not_said_again():
    c = new("classroom", reply(pick=0), reply(pick=0))
    c.opening()
    t1 = run(c.handle("ನಮಸ್ಕಾರ", "kn"))
    t2 = run(c.handle("ನಮಸ್ಕಾರ", "kn"))
    assert t1.kn != t2.kn


# ---- "Better:" only for the student's own sentence with small slips

def test_better_is_the_students_sentence_fixed():
    c = new("classroom", reply())
    c.opening()
    assert run(c.handle("ನಿಮ್ ಹೆಸ್ರು ಏನು", "kn")).better_kn == "ನಿಮ್ಮ ಹೆಸರು ಏನು?"


def test_no_better_when_said_well_or_with_a_name_or_a_different_sentence():
    for said in ("ನಿಮ್ಮ ಹೆಸರು ಏನು", "ನನ್ನ ಹೆಸರು ತೀರ್ಥಂಕರ್", "ನಮಸ್ಕಾರ ಸನ್ನಾಗೆ", "ಮಿಲನಕ್ಕೆ ಶಿಕ್ಷಕ ಶಿಕ್ಷಕಗಳು ವಿದ್ಯಾರ್ಥಿಗಳು ಭೇಟಿ ಮಾಡಿ"):
        c = new("classroom", reply())
        c.opening()
        assert run(c.handle(said, "kn")).better_kn == "", said


# ---- not sure / not clear

def test_guess_is_checked_with_a_checked_sentence_then_yes_answers_it():
    c = new("classroom", reply(status="guess", meant_en="What is your name?", pick=2))
    c.opening()
    t = run(c.handle("ನಿಮ್ ಹೆಸ್ರು ಏನು", "kn"))
    assert t.status == "check" and t.kn == "ನಿಮ್ಮ ಹೆಸರು ಏನು ಅಂತ ಹೇಳಿದ್ರಾ?" and "What is your name" in t.en
    t = run(c.handle("ಹೌದು", "kn"))
    assert t.status == "confirmed" and t.kn.startswith(cv.CONFIRMED[0])
    assert c.history[-2]["kn"] == "ನಿಮ್ಮ ಹೆಸರು ಏನು?" and len(c.llm.calls) == 1


def test_guess_with_nothing_that_sounds_alike_is_unclear():
    c = new("classroom", reply(status="guess"))
    c.opening()
    assert run(c.handle("ಮಿಲನಕ್ಕೆ ಶಿಕ್ಷಕ ಶಿಕ್ಷಕಗಳು ವಿದ್ಯಾರ್ಥಿಗಳು", "kn")).status == "unclear"


def test_guess_then_no_asks_again():
    c = new("classroom", reply(status="guess"))
    c.opening()
    run(c.handle("ನಿಮ್ ಹೆಸ್ರು ಏನು", "kn"))
    t = run(c.handle("illa", "kn"))
    assert t.status == "denied" and t.kn == cv.DENIED[0] and c.pending is None


def test_unclear_and_not_heard_are_hand_written_with_a_tip_the_second_time():
    c = new("family", reply(status="unclear", meant_en="", reply_en="", pick=-1),
            reply(status="unclear", meant_en="", reply_en="", pick=-1))
    c.opening()
    t1 = run(c.handle("ಗ್ರ್", "kn"))
    t2 = run(c.handle("ಮ್ಮ್", "kn"))
    assert t1.kn == cv.UNCLEAR[0] and t1.tip == "" and t2.tip == cv.TIP_UNCLEAR
    assert run(c.handle("", "kn")).kn == cv.NOT_HEARD[0]


# ---- a broken model: errors, "!!!!", random words

def test_bang_bang_and_gibberish_are_retried_with_a_short_prompt():
    for junk in ("!" * 200, '{"status": "guess", "meant_en": "loglex;,jargs, ggs,;gs, g, i vents,jar;,gs", '
                            '"reply_en": "good", "pick": 1}'):
        c = new("classroom", junk, reply())
        c.opening()
        t = run(c.handle("ನಿಮ್ಮ ಹೆಸರು ಏನು", "kn"))
        assert t.status == "reply" and len(c.llm.calls) == 2


def test_an_llm_error_is_retried():
    c = new("family", RuntimeError("HTTP 400: maximum context length"), reply())
    c.opening()
    assert run(c.handle("ಎಲ್ಲಾ ಚೆನ್ನಾಗಿದ್ದಾರೆ", "kn")).status == "reply" and len(c.llm.calls) == 2


def test_the_go_on_line_is_never_the_same_twice_in_a_row():
    c = new("family", *[RuntimeError("down")] * 12)
    c.opening()
    said = [run(c.handle("ಅದು ಊಟ ಚೆನ್ನಾಗಿದೆ", "kn")).kn for _ in range(6)]
    assert all(a != b for a, b in zip(said, said[1:])) and len(set(said)) >= 3
    assert all(kn in {k for k, _ in cv.KEEP_GOING} for kn in said)


def test_plain_english_and_degenerate():
    assert cv.plain_english("Hello, nice to meet you, Tirthankar!") and cv.plain_english("Do you want 2 kilos?")
    assert not cv.plain_english("good timing, correctorate, plug plugs, HIRTOMÉIRTÉIRTÉICOPseedkadew Lyonseedkadew")
    assert cv.degenerate("!" * 50) and not cv.degenerate('{"a": 1}')


# ---- goodbye, yes / no, text helpers

def test_goodbye_ends_with_matte_sigona():
    for said in ("ಮತ್ತೆ ಸಿಗೋಣ", "matte sigona", "Matte sigoNa!", "ಸರಿ, ಹೋಗಿ ಬರ್ತೀನಿ", "ok bye", "ನಾಳೆ ಸಿಗೋಣ", "ಸಿಗೋಣ"):
        c = new("entertainment")
        c.opening()
        t = run(c.handle(said, "kn"))
        assert t.end and t.kn == "ಮತ್ತೆ ಸಿಗೋಣ!" and c.done, said


def test_meeting_plans_and_grandpa_are_not_goodbye():
    for said in ("ಎಲ್ಲಿ ಸಿಗೋಣ?", "ಯಾವಾಗ ಸಿಗೋಣ", "ನನ್ನ ತಾತ ಮನೇಲಿ ಇದ್ದಾರೆ", "ನಾನು ಐದು ಗಂಟೆಗೆ ಬರ್ತೀನಿ"):
        assert not cv.is_goodbye(said), said


def test_yes_or_no():
    assert cv.yes_or_no("ಹೌದು") == "yes" and cv.yes_or_no("haudu, adE") == "yes" and cv.yes_or_no("yes") == "yes"
    assert cv.yes_or_no("ಇಲ್ಲ") == "no" and cv.yes_or_no("alla") == "no"
    assert cv.yes_or_no("ನಾನು ಜಯನಗರಕ್ಕೆ ಹೋಗ್ಬೇಕು") is None


def test_kannada_is_cleaned_and_kept_short():
    assert cv.shorten(cv.clean_kn("ಸರಿ (sari). ಟೊಮೇಟೊ ಕೆಜಿಗೆ ನಲವತ್ತು ರೂಪಾಯಿ. ಎಷ್ಟು ಬೇಕು? ಈರುಳ್ಳಿ ಬೇಕಾ?")) == \
        "ಸರಿ. ಟೊಮೇಟೊ ಕೆಜಿಗೆ ನಲವತ್ತು ರೂಪಾಯಿ."
    assert cv.clean_en("Okay (ಸರಿ). Tomatoes are forty rupees a kilo.") == "Okay. Tomatoes are forty rupees a kilo."


# ---- logging

def test_log_writes_events_audio_and_a_dataset_line(tmp_path, monkeypatch):
    monkeypatch.setenv("LOG_CONVERSATION", "1")
    s = cv.SCENARIOS_BY_ID["classroom"]
    c = new("classroom", reply())
    log = cv.ConversationLog(str(tmp_path), "ram", "Ram", s, c.system, enabled=cv.log_enabled())
    log.start()
    log.tutor(c.opening())
    path = log.audio(b"\x1a\x45\xdf\xa3fake", "kn")
    assert path.endswith("001_kn.webm")
    log.student("ನಿಮ್ ಹೆಸ್ರು ಏನು", "kn", False, path, 0.4)
    t = run(c.handle("ನಿಮ್ ಹೆಸ್ರು ಏನು", "kn"))
    log.tutor(t, c.last_llm)
    log.end("goodbye")
    log.end("closed")   # once only
    assert os.path.exists(os.path.join(str(tmp_path), path))
    events = [json.loads(l) for l in open(log.path, encoding="utf-8")]
    assert [e["event"] for e in events] == ["start", "turn", "turn", "turn", "end"]
    assert events[3]["llm"]["status"] == "clear" and events[3]["llm"]["source"] == "bank"
    data = [json.loads(l) for l in open(tmp_path / "dataset.jsonl", encoding="utf-8")]
    assert len(data) == 1 and data[0]["scenario"] == "classroom" and data[0]["end_reason"] == "goodbye"
    assert [m["role"] for m in data[0]["messages"]] == ["assistant", "user", "assistant"]
    assert data[0]["messages"][1]["audio"] == path and data[0]["messages"][2]["better_kn"]


def test_log_is_off_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv("LOG_CONVERSATION", raising=False)
    monkeypatch.delenv("LELA_LOG_CONVERSATION", raising=False)
    s = cv.SCENARIOS_BY_ID["family"]
    log = cv.ConversationLog(str(tmp_path), "ram", "Ram", s, "", enabled=cv.log_enabled())
    log.start(); log.end("closed")
    assert not any(tmp_path.iterdir())


def test_romanised_names_in_the_english_are_fine():
    raw = ('{"status": "clear", "meant_en": "Tīrthānkara is a person who is a place of pilgrimage", '
           '"reply_en": "What does Tīrthānkara mean to you?", "pick": 0}')
    assert cv.parse_reply(raw)["reply_en"] == "What does Tīrthānkara mean to you?"
    assert cv.parse_reply('{ "status": "clear", "meant_en": "What is your name?", "reply_en": "Nimma hesaru ēnu?" ,"pick": 0}')



# ---- names, the scenario's questions, unclear speech

def test_my_name_is_x_gets_a_greeting_by_name_and_the_next_scenario_question():
    c = new("classroom")
    c.opening()
    t = run(c.handle("ನನ್ನ ಹೆಸರು ತೀರ್ಥಂಕರ", "kn"))
    assert t.status == "name" and t.kn.startswith("ನಮಸ್ಕಾರ ತೀರ್ಥಂಕರ! ನಿಮ್ಮನ್ನು ನೋಡಿ ತುಂಬಾ ಸಂತೋಷ ಆಯ್ತು.")
    assert t.kn.endswith(cv.SCENARIO_QUESTIONS["classroom"][0][0]) and "Tīrthankara" in t.en
    assert "Tīrthankara" in c.system and c.llm.calls == []
    assert cv.name_from("nanna hesaru ram") == ("", "Ram") and cv.name_from("ನನ್ನ ಹೆಸರು") is None


def test_a_statement_reply_is_followed_by_the_next_question_not_asked_yet():
    c = new("classroom", reply(pick=-1, reply_en="I'm very happy to meet you."), reply(pick=-1, reply_en="I'm very happy to meet you."))
    c.opening()
    t1 = run(c.handle("ನಾನು ಜಯನಗರದಿಂದ ಬಂದೆ", "kn"))
    t2 = run(c.handle("ನಾನು ಕನ್ನಡ ಕಲೀತಿದ್ದೀನಿ", "kn"))
    q = cv.SCENARIO_QUESTIONS["classroom"]
    assert t1.kn.endswith(q[0][0]) and t2.kn.endswith(q[1][0])
    assert "Where have you come from" in c.llm.calls[0][0]["content"]   # the topics are in the prompt


def test_nonsense_speech_is_checked_not_answered():
    c = new("classroom", reply(meant_en="Mallika's house is nice.", reply_en="What is special about the mountain?"))
    c.opening()
    t = run(c.handle("ಮಲ್ಲಿಕಾ ಮಾನೆ ಸ್ನಾಯತು", "kn"))
    assert t.status == "unclear"                                  # no translator, nothing sounds alike
    assert "not clear Kannada" in c.llm.calls[0][-1]["content"]   # the model was warned


def test_nonsense_speech_is_checked_with_a_translation_of_the_guess():
    async def tr(en):
        return "ಮಲ್ಲಿಕಾ ಮನೆ ಚೆನ್ನಾಗಿದೆ."
    c = new("classroom", reply(meant_en="Mallika's house is nice."), translate=tr)
    c.opening()
    t = run(c.handle("ಮಲ್ಲಿಕಾ ಮಾನೆ ಸ್ನಾಯತು", "kn"))
    assert t.status == "check" and t.kn == "ಮಲ್ಲಿಕಾ ಮನೆ ಚೆನ್ನಾಗಿದೆ ಅಂತ ಹೇಳಿದ್ರಾ?" and "Mallika's house is nice" in t.en


def test_real_sentences_with_loanwords_and_places_are_not_doubtful():
    c = new("classroom")
    for said in ("ನಾನು ಸಾಫ್ಟ್‌ವೇರ್ ಇಂಜಿನಿಯರ್", "ನಾನು ಬೆಂಗಳೂರಿನಲ್ಲಿ ಕೆಲಸ ಮಾಡ್ತೀನಿ", "ನನಗೆ ಕನ್ನಡ ಸ್ವಲ್ಪ ಸ್ವಲ್ಪ ಬರುತ್ತೆ",
                 "ನಾನು ಕೋಲ್ಕತ್ತಾದಿಂದ ಬಂದಿದ್ದೀನಿ"):
        assert not c.doubtful(said), said
    assert c.doubtful("ಮಲ್ಲಿಕಾ ಮಾನೆ ಸ್ನಾಯತು")


def test_a_question_already_asked_in_other_words_is_not_asked_again():
    # Seen live: after "Why are you learning Kannada?" (a Sarvam translation, not the scripted
    # Kannada) the model went back to "Where have you come from?", which AuTutA had already asked.
    async def tr(en):
        return {"That's great! Why are you learning Kannada?": "ಅದ್ಭುತ! ನೀವು ಕನ್ನಡ ಕಲಿಯುತ್ತಿರುವುದೇಕೆ?"}.get(en, "ಅದ್ಭುತ!")
    c = new("classroom", reply(pick=-1, reply_en="That's great! Why are you learning Kannada?"),
            reply(pick=-1, reply_en="That's great! Where have you come from?"), translate=tr)
    c.opening()
    q = cv.SCENARIO_QUESTIONS["classroom"]
    t0 = run(c.handle("ನನ್ನ ಹೆಸರು ತೀರ್ಥಂಕರ", "kn"))
    t1 = run(c.handle("ನಾನು ಜಯನಗರದಿಂದ ಬಂದೆ", "kn"))
    t2 = run(c.handle("ನಾನು ಕನ್ನಡ ಕಲೀತಿದ್ದೀನಿ", "kn"))
    assert t0.kn.endswith(q[0][0]) and t1.en == "That's great! Why are you learning Kannada?"
    assert "Where have you come from" not in t2.en and t2.kn.endswith(q[2][0])
    prompt = c.llm.calls[1][0]["content"]
    assert "Already asked (never ask these again): Where have you come from; Why are you learning Kannada." in prompt
    assert "Next topic: What work do you do." in prompt
    assert cv.same_question("Where have you come from?", "Where did you come from?")
    assert not cv.same_question("Where have you come from?", "Where is your house?")


# ---- LELA_CONV_KANNADA=llm: the model writes the Kannada (Qwen 3.5)

def kn_reply(reply_kn="ನಿಮ್ಮನ್ನು ನೋಡಿ ಖುಷಿ ಆಯ್ತು! ನಿಮ್ಮ ಮನೆ ಎಲ್ಲಿದೆ?", **kw):
    return {**reply(**kw), "meant_kn": "ನನ್ನ ಹೆಸರು ರಾಮ್.", "reply_kn": reply_kn}


def test_llm_kannada_mode_says_the_models_own_kannada_and_asks_for_it():
    async def tr(en):
        raise AssertionError("Sarvam must not be called when the model's Kannada is fine")
    c = cv.Conversation(cv.SCENARIOS_BY_ID["classroom"], fake_llm(kn_reply()), checked=CHECKED, translate=tr,
                        llm_kannada=True)
    c.opening()
    t = run(c.handle("ನಾನು ಜಯನಗರದಿಂದ ಬಂದೆ", "kn"))
    assert t.kn == "ನಿಮ್ಮನ್ನು ನೋಡಿ ಖುಷಿ ಆಯ್ತು! ನಿಮ್ಮ ಮನೆ ಎಲ್ಲಿದೆ?" and c.last_llm["source"] == "llm"
    msgs = c.llm.calls[0]
    assert "reply_kn" in msgs[0]["content"] and "ನಾನು ಜಯನಗರದಿಂದ ಬಂದೆ" in msgs[-1]["content"]


def test_llm_kannada_mode_falls_back_to_sarvam_when_the_kannada_is_broken():
    async def tr(en):
        return "ಸರಿ. ನಿಮ್ಮ ಮನೆ ಎಲ್ಲಿದೆ?"
    for bad in ("Nimma mane ellide?", "ಇಇಇಇಇಇಇಇಇ", ""):
        c = cv.Conversation(cv.SCENARIOS_BY_ID["classroom"], fake_llm(kn_reply(reply_kn=bad)), checked=CHECKED,
                            translate=tr, llm_kannada=True)
        c.opening()
        t = run(c.handle("ನಾನು ಜಯನಗರದಿಂದ ಬಂದೆ", "kn"))
        assert t.kn == "ಸರಿ. ನಿಮ್ಮ ಮನೆ ಎಲ್ಲಿದೆ?" and c.last_llm["source"] == "translated", bad


def test_default_mode_ignores_any_kannada_from_the_model():
    c = new("classroom", kn_reply(), translate=sarvam)
    c.opening()
    run(c.handle("ನಾನು ಜಯನಗರದಿಂದ ಬಂದೆ", "kn"))
    assert c.last_llm["source"] == "translated" and "reply_kn" not in c.llm.calls[0][0]["content"]


def test_numbers_are_said_as_kannada_words_not_dropped():
    # Seen live: "ತರಗತಿ ಬೆಳಿಗ್ಗೆ 9 ಗಂಟೆಗೆ ..." was spoken without its 9 (digits were stripped).
    assert cv.clean_kn("ತರಗತಿ ಬೆಳಿಗ್ಗೆ 9 ಗಂಟೆಗೆ ಪ್ರಾರಂಭವಾಗುತ್ತದೆ.") == "ತರಗತಿ ಬೆಳಿಗ್ಗೆ ಒಂಬತ್ತು ಗಂಟೆಗೆ ಪ್ರಾರಂಭವಾಗುತ್ತದೆ."
    assert cv.clean_kn("ಕ್ಲಾಸ್ 9:30ಕ್ಕೆ") == "ಕ್ಲಾಸ್ ಒಂಬತ್ತೂವರೆಕ್ಕೆ" and cv.clean_kn("೧೦:00 ಗಂಟೆ") == "ಹತ್ತು ಗಂಟೆ"
    assert cv.clean_kn("ಬೆಲೆ 250 ರೂಪಾಯಿ") == "ಬೆಲೆ ಇನ್ನೂರ ಐವತ್ತು ರೂಪಾಯಿ"
    assert [cv.number_kn(n) for n in (23, 25, 47, 99, 1500)] == ["ಇಪ್ಪತ್ತಮೂರು", "ಇಪ್ಪತ್ತೈದು", "ನಲವತ್ತೇಳು",
                                                                "ತೊಂಬತ್ತೊಂಬತ್ತು", "ಸಾವಿರದ ಐನೂರು"]


def test_a_greeting_before_my_name_is_still_the_name_turn():
    assert cv.name_from("ನಮಸ್ಕಾರ ನನ್ನ ಹೆಸರು ತೀರ್ಥಂಕರ್")[0] == "ತೀರ್ಥಂಕರ್"
    assert cv.name_from("namaskara nanna hesaru ravi") == ("", "Ravi")


def test_llm_kannada_mode_keeps_the_models_kannada_without_a_repeated_question():
    # Seen live: "ಧನ್ಯವಾದ್! ನಿಮಗೆ ಹತ್ರ ಪುಸ್ತಕ ಇದೆಯಾ?" repeated the book question, and the whole
    # Kannada went to Sarvam. Now only that sentence goes, and the next scenario question follows.
    async def tr(en):
        raise AssertionError("Sarvam must not be called")
    q = cv.SCENARIO_QUESTIONS["classroom"]
    c = cv.Conversation(cv.SCENARIOS_BY_ID["classroom"],
                        fake_llm(kn_reply(reply_kn="ಸರಿ! ನಿಮ್ಮ ಹತ್ರ ಪುಸ್ತಕ ಇದೆಯಾ?", reply_en="Okay! Do you have the book?")),
                        checked=CHECKED, translate=tr, llm_kannada=True)
    c.opening()
    for kn, en in q[:4]:
        c._say(cv.Turn(kn, en))
    t = run(c.handle("ನಾನು ಜಯನಗರದಿಂದ ಬಂದೆ", "kn"))
    assert t.kn == f"ಸರಿ! {q[4][0]}" and t.en == f"Okay! {q[4][1]}" and c.last_llm["source"] == "llm"


def test_a_question_the_english_already_has_is_not_added_twice():
    # Seen live: "... Why are you learning Kannada? Why are you learning Kannada?"
    c = cv.Conversation(cv.SCENARIOS_BY_ID["classroom"],
                        fake_llm(kn_reply(reply_kn="ಚೆನ್ನಾಗಿದೆ! ನಾನು ಬೆಂಗಳೂರಿನವನು.",
                                          reply_en="That's great! I am from Bengaluru. Why are you learning Kannada?")),
                        checked=CHECKED, llm_kannada=True)
    c.opening()
    c._say(cv.Turn(*cv.SCENARIO_QUESTIONS["classroom"][0]))
    t = run(c.handle("ನಾನು ಜಯನಗರದಿಂದ ಬಂದೆ", "kn"))
    assert t.en.count("Why are you learning Kannada?") == 1 and t.kn.endswith(cv.SCENARIO_QUESTIONS["classroom"][1][0])
