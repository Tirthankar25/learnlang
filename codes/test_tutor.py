import asyncio, json, re
from tutor import LessonSession, match_score, kannada_only, parse_llm_json
from tutor import TutorTurn
L = json.load(open("lessons/basics_01_greetings.json", encoding="utf-8"))
def fake(replies):
    it = iter(replies)
    async def llm(msgs):
        r = next(it)
        if isinstance(r, Exception): raise r
        return r
    return llm
J = lambda a, kn="ಸರಿ", en="ok": json.dumps({"action": a, "say_kn": kn, "say_roman": "x", "say_en": en})

async def main():
    # 1. Student ignores greeting -> coached; then greets -> advance even if LLM says retry (fuzzy guardrail)
    s = LessonSession(L, fake([J("retry", "ನಮಸ್ಕಾರ ಎಂದು ಹೇಳಿ", "Say namaskara"), J("retry")]))
    t = s.opening(); print("open:", t.kn)
    t = await s.handle_student("hello", "en"); print("1:", t.action, t.passed, s.step["id"], s.attempts)
    assert t.action == "retry" and s.step["id"] == "greet"
    t = await s.handle_student("ನಮಸ್ಕಾರ", "kn"); print("2:", t.action, t.kn)
    assert t.action == "advance" and s.step["id"] == "how_are_you" and "ಹೇಗಿದ್ದೀರಿ" in t.kn
    # 2. Clarify in English -> explain + re-ask, no attempt used
    s2 = LessonSession(L, fake([J("explain", "ಹೇಗಿದ್ದೀರಿ ಅಂದರೆ how are you", "It means how are you")])); s2.step_idx = 1
    t = await s2.handle_student("what does hegiddiri mean?", "en"); print("3:", t.action, s2.attempts, t.kn)
    # "what does X mean?" about a word of the lesson: AuTut says what it means, then asks again.
    assert t.action == "answer" and s2.attempts == 0 and t.kn.endswith("ನೀವು ಹೇಗಿದ್ದೀರಿ?"), t.kn
    assert "ಹೇಗಿದ್ದೀರಿ (Hēgiddīri) means 'how are you'" in t.en, t.en
    # 3. LLM down + junk -> deterministic fallback; attempts capped -> model answer & advance
    s3 = LessonSession(L, fake([RuntimeError("down"), "not json", J("retry")]))
    for i in range(3):
        t = await s3.handle_student("ಏನೋ", "kn"); print(f"4.{i}:", t.action, s3.step["id"], t.en[:50])
    assert s3.step["id"] == "how_are_you"
    # 4. Finish the lesson
    s4 = LessonSession(L, fake([J("advance")] * 10)); s4.step_idx = 4
    t = await s4.handle_student("ಧನ್ಯವಾದಗಳು", "kn"); print("5:", t.state, t.lesson_done)
    assert t.lesson_done and s4.done
    # helpers
    print("prefix:", round(match_score("ನನ್ನ ಹೆಸರು ತೀರ್ಥಂಕರ್", ["ನನ್ನ ಹೆಸರು"], "prefix"), 2))
    print("asr-noisy:", round(match_score("ನಮಸ್ಕರ", ["ನಮಸ್ಕಾರ"], "contains"), 2))
    print("sanitize:", kannada_only("ನಮಸ್ಕಾರ (Namaskara) 123!"))
    print("fenced:", parse_llm_json("```json\n" + J("advance") + "\n```")["action"])
    print("history sent:", len(s.history), s.history[-2:])
asyncio.run(main()); print("ALL OK")

# Student transcript display: Kannada -> English letters, English unchanged.
from tutor import student_display
assert student_display("ನನ್ನ ಹೆಸರು ತೀರ್ಥಂಕರ್", "kn") == "Nanna hesaru tīrthankar"
assert student_display("what does hegiddiri mean?", "en") == "what does hegiddiri mean?"
assert student_display("ನಮಸ್ಕಾರ", "en") == "Namaskāra"  # typed Kannada is detected too
print("display OK")

# Vetted speech (default): the LLM's own Kannada is never spoken.
async def vetted():
    junk = json.dumps({"action": "retry", "say_kn": "ಕಗಡತ ಪಮಲ", "say_en": "x"})
    s = LessonSession(L, fake([junk, json.dumps({"action": "advance", "say_kn": "ಕಗಡತ", "say_en": "x"})]))
    t = await s.handle_student("ಏನೋ", "kn")
    assert "ಕಗಡತ" not in t.kn and t.kn == L["steps"][0]["hint_kn"], t.kn
    t = await s.handle_student("ನಮಸ್ಕಾರ", "kn")
    assert "ಕಗಡತ" not in t.kn and t.kn.endswith(L["steps"][1]["tutor_kn"]), t.kn
    s2 = LessonSession(L, fake([junk]), llm_kannada=True)
    t = await s2.handle_student("ಏನೋ", "kn")
    assert t.kn == "ಕಗಡತ ಪಮಲ"
asyncio.run(vetted()); print("vetted OK")

# "Where are you from?" accepts a correct answer even if the LLM says retry.
async def where_from():
    s = LessonSession(L, fake([json.dumps({"action": "retry", "say_kn": "x", "say_en": "x"})]))
    s.step_idx = [st["id"] for st in L["steps"]].index("where_from")
    t = await s.handle_student("ನಾನು ಕೋಲ್ಕತ ಇಂದ ಬಂದಿದ್ದೇನೆ", "kn")
    assert t.passed and s.step["id"] == "goodbye", (t.action, s.step["id"])
asyncio.run(where_from()); print("where_from OK")

# English questions get a real answer in Kannada, and the lesson step is kept.
async def english_questions():
    ans = json.dumps({"action": "answer", "say_kn": "ಎಲ್ಎಲ್ಎಂ", "say_en": "You can start the next class any time."})
    async def tr(text):
        assert text == "You can start the next class any time."
        return "ನೀವು ಮುಂದಿನ ತರಗತಿಯನ್ನು ಯಾವಾಗ ಬೇಕಾದರೂ ಪ್ರಾರಂಭಿಸಬಹುದು."
    goodbye = [st["id"] for st in L["steps"]].index("goodbye")
    # a. At the goodbye step: answered in Kannada (translated), no repeat of the closing speech, step kept.
    s = LessonSession(L, fake([ans]), translate=tr); s.step_idx = goodbye
    t = await s.handle_student("When is the next class?", "en")
    assert t.action == "answer" and t.kn.startswith("ನೀವು ಮುಂದಿನ") and "ಮತ್ತೆ ಸಿಗೋಣ" not in t.kn, t.kn
    assert t.to_json()["student_display"] == "When is the next class?"
    assert s.step["id"] == "goodbye" and not s.done and s.attempts == 0
    # b. Mid-lesson: answer, then the current question is asked again.
    s = LessonSession(L, fake([ans]), translate=tr); s.step_idx = 1
    t = await s.handle_student("When is the next class?", "en")
    assert t.kn.endswith(L["steps"][1]["tutor_kn"]) and s.step_idx == 1, t.kn
    # c. LLM misfiles the question as "retry": a second call answers it instead of drilling.
    s = LessonSession(L, fake([J("retry"), ans]), translate=tr); s.step_idx = goodbye
    t = await s.handle_student("When is the next class?", "en")
    assert t.action == "answer" and s.attempts == 0, (t.action, s.attempts)
    # d. Lesson already over: still answers instead of repeating "ಮತ್ತೆ ಸಿಗೋಣ".
    s = LessonSession(L, fake([ans]), translate=tr); s.done = True
    t = await s.handle_student("When is the next class?", "en")
    assert t.action == "answer" and t.lesson_done and "ಮತ್ತೆ ಸಿಗೋಣ" not in t.kn, t.kn
    # e. Translator down: falls back to the LLM's own Kannada.
    async def broken(text): raise RuntimeError("offline")
    s = LessonSession(L, fake([ans]), translate=broken); s.step_idx = goodbye
    t = await s.handle_student("When is the next class?", "en")
    assert t.kn == "ಎಲ್ಎಲ್ಎಂ", t.kn
    # f. An English *answer* without a translator is coached with the step's hint.
    s = LessonSession(L, fake([J("retry")]))
    t = await s.handle_student("hello", "en")
    assert t.action == "retry" and s.attempts == 1 and t.kn == L["steps"][0]["hint_kn"]
asyncio.run(english_questions()); print("english questions OK")

# English answers to the step are said back in Kannada (replays of a real session log).
async def english_answers():
    KN = {"I am fine": "ನಾನು ಚೆನ್ನಾಗಿದ್ದೇನೆ.", "My name is Tirthankar": "ನನ್ನ ಹೆಸರು ತೀರ್ಥಂಕರ್.",
          "I am fine?": "x", "When is the next class?": "x", "I am fine in Kannada": "x",
          "You can start the next lesson whenever you like.": "ನೀವು ಯಾವಾಗ ಬೇಕಾದರೂ ಮುಂದಿನ ಪಾಠವನ್ನು ಪ್ರಾರಂಭಿಸಬಹುದು."}
    async def tr(text): return KN.get(text, "ಅನುವಾದ")
    adv = json.dumps({"action": "advance", "say_kn": "ನಿಮ್ಮ ಹೆಸರು", "say_en": "Good"})
    # a. "I am fine." (LLM says advance): LeLa says it in Kannada, asks to repeat, step kept.
    s = LessonSession(L, fake([adv, J("advance")]), translate=tr); s.step_idx = 1
    t = await s.handle_student("I am fine.", "en")
    assert t.action == "retry" and s.step["id"] == "how_are_you", (t.action, s.step["id"])
    assert t.kn == "ಕನ್ನಡದಲ್ಲಿ ಹೀಗೆ ಹೇಳಿ: ನಾನು ಚೆನ್ನಾಗಿದ್ದೇನೆ." and "I am fine" in t.en, (t.kn, t.en)
    # ...then saying it in Kannada moves on.
    t = await s.handle_student("ನಾನು ಚೆನ್ನಾಗಿದ್ದೇನೆ", "kn")
    assert t.passed and s.step["id"] == "name"
    # b. accept mode: said back in Kannada and the lesson moves on.
    s = LessonSession(L, fake([adv]), translate=tr, english_answers="accept"); s.step_idx = 2
    t = await s.handle_student("My name is Tirthankar.", "en")
    assert t.passed and s.step["id"] == "where_from" and "ನನ್ನ ಹೆಸರು ತೀರ್ಥಂಕರ್" in t.kn, t.kn
    # c. Answering in English every time still ends after max_attempts (no endless loop).
    s = LessonSession(L, fake([adv] * 3), translate=tr); s.step_idx = 1
    for _ in range(3):
        t = await s.handle_student("I am fine.", "en")
    assert s.step["id"] == "name" and t.kn.startswith("ಚೆನ್ನಾಗಿದೆ! ಕನ್ನಡದಲ್ಲಿ: ನಾನು ಚೆನ್ನಾಗಿದ್ದೇನೆ"), t.kn
    # d. "How do you say I am fine?" (explain): LeLa speaks the phrase in Kannada, then re-asks.
    ex = json.dumps({"action": "explain", "say_kn": "", "say_en": "Say nanu chennagiddene."})
    s = LessonSession(L, fake([ex]), translate=tr); s.step_idx = 1
    t = await s.handle_student("How do you say I am fine?", "en")
    assert t.kn == "ನಾನು ಚೆನ್ನಾಗಿದ್ದೇನೆ.\nಈಗ ನೀವು ಹೇಳಿ. ನಾನು ಚೆನ್ನಾಗಿದ್ದೇನೆ" and t.action == "practice", t.kn
    t = await s.handle_student("ನಾನು ಚೆನ್ನಾಗಿದ್ದೇನೆ", "kn")  # the practice try; then back to the question
    assert t.kn.startswith("ಚೆನ್ನಾಗಿದೆ!") and t.kn.endswith("ನೀವು ಹೇಗಿದ್ದೀರಿ?") and s.attempts == 0, t.kn
    # e. "When is the next class?" misfiled as explain: still a real answer in Kannada.
    ans = json.dumps({"action": "answer", "say_kn": "", "say_en": "You can start the next lesson whenever you like."})
    s = LessonSession(L, fake([ex, ans]), translate=tr); s.step_idx = 4
    t = await s.handle_student("When is the next class?", "en")
    assert t.action == "answer" and t.kn.startswith("ನೀವು ಯಾವಾಗ"), (t.action, t.kn)
asyncio.run(english_answers()); print("english answers OK")

# Side questions use the plain-text chat call (not JSON) and get a real answer.
async def plain_answers():
    seen = []
    async def chat(msgs):
        seen.append(msgs[-1]["content"])
        return "LeLa: The capital of West Bengal is Kolkata."
    async def tr(text):
        assert text == "The capital of West Bengal is Kolkata.", text
        return "ಪಶ್ಚಿಮ ಬಂಗಾಳದ ರಾಜಧಾನಿ ಕೋಲ್ಕತ್ತಾ."
    ans = json.dumps({"action": "answer", "say_kn": "", "say_en": ""})
    s = LessonSession(L, fake([ans]), translate=tr, chat=chat); s.step_idx = 3
    t = await s.handle_student("What is the state capital of West Bengal?", "en")
    assert seen == ["What is the state capital of West Bengal?"]
    assert t.kn.startswith("ಪಶ್ಚಿಮ ಬಂಗಾಳದ") and t.kn.endswith(L["steps"][3]["tutor_kn"]) and s.step_idx == 3, t.kn
    # Empty / failing chat: a "please ask again", not a false "I don't know".
    async def empty(msgs): return "  "
    s = LessonSession(L, fake([ans]), translate=tr, chat=empty); s.done = True
    t = await s.handle_student("Do we have any class tomorrow?", "en")
    assert "ಮತ್ತೊಮ್ಮೆ ಕೇಳಿ" in t.kn, t.kn
asyncio.run(plain_answers()); print("plain answers OK")

# Lessons are lessons/basics_01_greetings.json, lesson2.json, ... and every learner has a progress card per lesson.
import os, tempfile
from progress import ProgressStore, load_lessons, user_key
from translit import has_kannada
LS_ALL = load_lessons("lessons")
assert LS_ALL[0]["id"] == "placement_check" and LS_ALL[0]["track"] == "placement"
LS = [l for l in LS_ALL if l["track"] != "placement"]   # the placement check is tested on its own
# Course order (planner.course_key): track (basics, then the scenarios), then level, then file number.
from flow import TRACKS, track_of
assert [l["num"] for l in LS if l["track"] == "basics"][:3] == ["B1", "B2", "B3"], [l["num"] for l in LS]
assert LS[0]["label"] == "Basics 1" and LS[0]["file"] == "basics_01_greetings.json"
assert all(re.match(r"^[a-z]+_\d\d_[a-z0-9_]+\.json$", l["file"]) and l["file"].startswith(l["track"] + "_") for l in LS)
assert LS[0]["id"] == L["id"]
ranks = [(TRACKS.index(track_of(l)), l.get("level", 1)) for l in LS]
assert ranks == sorted(ranks), ranks
assert len({l["num"] for l in LS}) == len(LS) >= 27
for l in LS:  # every lesson file has what LessonSession needs
    for st in l["steps"]:
        for k in ("id", "tutor_kn", "tutor_en", "goal_en", "hint_kn", "hint_en"):
            assert st.get(k), (l["id"], st.get("id"), k)
        assert has_kannada(st["tutor_kn"]) and kannada_only(st["tutor_kn"]) == st["tutor_kn"], st["tutor_kn"]
assert user_key("  Tirthankar B. ") == "tirthankar_b" and user_key("../..") == ""

async def progress_cards():
    with tempfile.TemporaryDirectory() as d:
        store = ProgressStore(d, LS)
        lid = LS[0]["id"]
        assert store.next_lesson("Ana") == lid and store.cards("Ana")[lid]["status"] == "not_started"
        card = store.start("Ana", lid)
        assert LS[0]["steps"][0]["id"] == "intro" and LS[0]["steps"][1]["id"] == "rep_greet"
        # A clear match of the expected phrase passes without an LLM call, so only "ಏನೋ" uses one.
        s = LessonSession(LS[0], fake([J("retry")]), step_idx=card["step"])
        await s.handle_student("ಸರಿ", "kn")                           # intro: ready (no LLM call)
        await s.handle_student("ನಮಸ್ಕಾರ", "kn")                      # repeat greet: first try (no LLM call)
        await s.handle_student("ಏನೋ", "kn")                           # repeat how_are_you: retry ...
        await s.handle_student("ನಾನು ಚೆನ್ನಾಗಿದ್ದೇನೆ", "kn")           # ... then passed
        card = store.update("Ana", lid, s)
        assert card["status"] == "in_progress" and card["step"] == 3 and card["first_try"] == 2, card
        assert card["results"] == {"intro": "first_try", "rep_greet": "first_try", "rep_how_are_you": "passed"}, card["results"]
        # Another learner is untouched.
        assert store.cards("Bo")[lid]["status"] == "not_started"
        # Reconnect: resumes at the saved step with a welcome back.
        card = store.start("Ana", lid)
        s = LessonSession(LS[0], fake([J("advance")] * 30), step_idx=card["step"], results=dict(card["results"]))
        t = s.opening()
        assert card["step"] == 3 and t.kn.startswith("ಮತ್ತೆ ಸ್ವಾಗತ!") and t.kn.endswith(LS[0]["steps"][3]["tutor_kn"]), t.kn
        while not s.done:
            await s.handle_student(s.step["expected_kn"][0], "kn")
            card = store.update("Ana", lid, s)
        card = store.update("Ana", lid, s)  # extra turns after the end don't count twice
        assert card["status"] == "completed" and card["completions"] == 1 and len(card["results"]) == card["total"], card
        assert card["mastery"] == {"right": 3, "total": 3} and card["best_mastery"] == 3, card
        assert store.next_lesson("Ana") == LS[1]["id"]
        # Replaying a finished lesson starts at step 0 and keeps the completion count.
        card = store.start("Ana", lid)
        assert card["step"] == 0 and card["results"] == {} and card["completions"] == 1
        # Survives a restart of the server (new store, same folder).
        assert ProgressStore(d, LS).cards("ana")[lid]["completions"] == 1
        # Reset: this lesson back to zero (no completions, no bests); other lessons untouched.
        other = LS[1]["id"]
        store.start("ana", other)
        store.reset("ana", lid)
        c = ProgressStore(d, LS).cards("ana")
        assert c[lid]["status"] == "not_started" and c[lid]["completions"] == 0 and c[lid]["best_first_try"] == 0
        assert c[lid]["results"] == {} and c[other]["status"] == "in_progress"
        # Reset all (home screen): every lesson back to not started; the file keeps the learner's name.
        c = store.reset_all("Ana")
        assert all(x["status"] == "not_started" and x["completions"] == 0 for x in c.values()), c
        assert ProgressStore(d, LS).cards("ana")[other]["status"] == "not_started"
        assert json.load(open(os.path.join(d, "ana.json"), encoding="utf-8"))["name"] == "Ana"
        # A run saved before the four-part flow (no "flow" on the card) restarts at step 0.
        store.update("Ana", lid, LessonSession(LS[0], fake([]), step_idx=5))
        data = json.load(open(os.path.join(d, "ana.json"), encoding="utf-8"))
        data["lessons"][lid].pop("flow")
        json.dump(data, open(os.path.join(d, "ana.json"), "w", encoding="utf-8"))
        assert store.start("Ana", lid)["step"] == 0
asyncio.run(progress_cards()); print("progress OK")

# Each lesson can be finished by saying its expected phrases, even with a strict LLM.
async def all_lessons():
    for l in LS:
        s = LessonSession(l, fake([J("retry")] * 50))
        s.opening()
        while not s.done:
            await s.handle_student(s.step["expected_kn"][0], "kn")
        assert all(r == "first_try" for r in s.results.values()), (l["id"], s.results)
asyncio.run(all_lessons()); print("all lessons OK")


# ---------------------------------------------------------------- AuTut's four-part lesson flow
from tutor import end_choice

# Every lesson: concept intro -> guided repetition -> micro-roleplay -> mastery check -> wrap-up.
for l in LS:
    phases = [st["phase"] for st in l["steps"]]
    order = [p for i, p in enumerate(phases) if i == 0 or phases[i - 1] != p]
    assert order == ["concept", "repeat", "roleplay", "mastery", "close"], (l["id"], order)
    assert len({st["id"] for st in l["steps"]}) == len(phases), l["id"]
    for st in l["steps"]:
        if st["phase"] == "repeat":  # AuTut says exactly the phrase the student must repeat
            assert st["expected_kn"][0] in st["tutor_kn"], (l["id"], st["id"])
    assert 1 <= phases.count("mastery") <= 3, l["id"]
print("flow structure OK")

FL = LS[0]  # lesson 1 as a four-part flow
ids = [st["id"] for st in FL["steps"]]
checks = [st["id"] for st in FL["steps"] if st["phase"] == "mastery"]

async def four_part_flow():
    # Opening: concept intro names the key phrases; a question is answered, then "ready?" again.
    ans = json.dumps({"action": "answer", "say_kn": "ಹೌದು", "say_en": "Yes."})
    s = LessonSession(FL, fake([ans]))
    t = s.opening()
    assert t.phase == "concept" and "ನಮಸ್ಕಾರ" in t.kn and "Key phrases" in t.en, t.en
    t = await s.handle_student("Is this lesson about greetings?", "en")
    assert t.action == "answer" and s.step["id"] == "intro" and t.kn.endswith("ಸಿದ್ಧವೇ?"), t.kn
    # Any other reply means ready: on to guided repetition, announced.
    t = await s.handle_student("ok", "en")
    assert s.step["id"] == "rep_greet" and t.phase == "repeat" and "guided repetition" in t.en, t.en
    assert "ಮೊದಲು ಅಭ್ಯಾಸ ಮಾಡೋಣ." in t.kn and t.kn.endswith("ನನ್ನ ನಂತರ ಹೇಳಿ. ನಮಸ್ಕಾರ"), t.kn

    # Interrupt mid-repetition in English: answered, "back to the lesson", same step and attempts.
    s = LessonSession(FL, fake([J("retry"), ans]), step_idx=ids.index("rep_how_are_you"))
    await s.handle_student("ಏನೋ", "kn")
    assert s.attempts == 1
    t = await s.handle_student("Why do we repeat phrases?", "en")
    assert t.action == "answer" and s.step["id"] == "rep_how_are_you" and s.attempts == 1, (t.action, s.step["id"])
    assert "ನಾವು ನಿಲ್ಲಿಸಿದ ಕಡೆಯಿಂದ ಮುಂದುವರಿಸೋಣ." in t.kn and t.kn.endswith("ನಾನು ಚೆನ್ನಾಗಿದ್ದೇನೆ"), t.kn
    assert "where we left off" in t.en

    # Interrupt in Kannada ("I didn't understand, say it again"): hint slowly, same question,
    # no attempt used and no LLM call (the fake LLM has no replies).
    s = LessonSession(FL, fake([]), step_idx=ids.index("name"))
    t = await s.handle_student("ಅರ್ಥ ಆಗಲಿಲ್ಲ, ಮತ್ತೊಮ್ಮೆ ಹೇಳಿ", "kn")
    assert t.action == "explain" and s.step["id"] == "name" and s.attempts == 0, (t.action, s.step["id"])
    assert t.kn.startswith("ಸರಿ, ನಿಧಾನವಾಗಿ ಹೇಳುತ್ತೇನೆ.") and t.kn.endswith(FL["steps"][ids.index("name")]["tutor_kn"]), t.kn

    # Entering the roleplay and the mastery check is announced.
    s = LessonSession(FL, fake([J("advance")] * 5), step_idx=ids.index([i for i in ids if i.startswith("rep_")][-1]))
    t = await s.handle_student(s.step["expected_kn"][0], "kn")
    assert s.step["id"] == "greet" and t.phase == "roleplay" and "micro-roleplay" in t.en, t.en
    s = LessonSession(FL, fake([J("advance")] * 5), step_idx=ids.index("where_from"))
    t = await s.handle_student("ನಾನು ಕೋಲ್ಕತ ಇಂದ ಬಂದಿದ್ದೇನೆ", "kn")
    assert s.step["id"] == "check_greet" and t.phase == "mastery" and "ಪರೀಕ್ಷೆ" in t.kn, t.kn

    # Mastery check gives fewer attempts: two misses, then AuTut models it and moves on.
    s = LessonSession(FL, fake([J("retry")] * 5), step_idx=ids.index("check_greet"))
    await s.handle_student("ಏನೋ", "kn")
    await s.handle_student("ಏನೋ", "kn")
    assert s.step["id"] == checks[1] and s.results["check_greet"] == "shown", s.step["id"]

    # End of lesson: mastery score, then "next lesson, repeat, or stop?".
    s = LessonSession(FL, fake([J("advance")] * 5), step_idx=ids.index("goodbye"),
                      results=dict(zip(checks, ["first_try", "passed", "first_try"])))
    t = await s.handle_student("ಧನ್ಯವಾದಗಳು", "kn")
    assert t.lesson_done and t.choices == ["next", "repeat", "stop"] and t.mastery == {"right": 2, "total": 3}
    assert t.kn.endswith("ಅಥವಾ ಈಗ ಸಾಕೇ?") and "Mastery check: 2 of 3" in t.en, (t.kn, t.en)
    j = t.to_json()
    assert j["choices"] == ["next", "repeat", "stop"] and j["phase"] == "end"
    # A question is still answered, then the choice is asked again.
    s.llm = fake([ans])
    t = await s.handle_student("When is the next class?", "en")
    assert t.action == "answer" and t.choices and s.choice is None and t.kn.endswith("ಸಾಕೇ?"), t.kn
    # Something unclear: asked again, nothing picked.
    t = await s.handle_student("ಹ್ಮ್", "kn")
    assert t.action == "ask_choice" and s.choice is None
    for said, lang, want in [("ಮುಂದಿನ ಪಾಠ", "kn", "next"), ("Let's do it again", "en", "repeat"),
                             ("ಈಗ ಸಾಕು", "kn", "stop"), ("Can we do the next lesson?", "en", "next"),
                             ("stop for now", "en", "stop"), ("ಮತ್ತೊಮ್ಮೆ ಮಾಡೋಣ", "kn", "repeat")]:
        s.choice = None
        t = await s.handle_student(said, lang)
        assert t.action == "choice" and t.choice == want and s.choice == want, (said, t.action, t.choice)
    # Last lesson: no "next" choice.
    s = LessonSession(FL, fake([J("advance")]), step_idx=ids.index("goodbye"), has_next=False)
    t = await s.handle_student("ಧನ್ಯವಾದಗಳು", "kn")
    assert t.choices == ["repeat", "stop"] and "last lesson" in t.en
    t = await s.handle_student("next", "en")
    assert t.action == "ask_choice" and s.choice is None
asyncio.run(four_part_flow()); print("four-part flow OK")

assert end_choice("When is the next class?", "en") is None
assert end_choice("ಮತ್ತೆ ಸಿಗೋಣ", "kn") == "stop"  # "see you again" is stop, not repeat
print("end choice OK")


# A question about a Kannada word mid-lesson: answer, pause, "now you say it", check, then
# "let's go back to where we left off", pause, and the step's question again.
from tutor import lesson_phrase_in, PAUSE
assert lesson_phrase_in("How do you pronounce Chenna Gidinai?", L) == "ಚೆನ್ನಾಗಿದ್ದೀನಿ" or \
       lesson_phrase_in("How do you pronounce Chenna Gidinai?", L).startswith("ಚೆನ್ನಾಗಿದ್ದ")
assert lesson_phrase_in("How do you say thank you in Kannada?", L) is None
assert lesson_phrase_in("When is the next class?", L) is None

async def side_practice():
    name = [st["id"] for st in L["steps"]].index("name")
    async def chat(msgs): return "Chennagiddini is pronounced as Chen-nah Gid-dee-nee."
    ans = json.dumps({"action": "answer", "say_kn": "", "say_en": ""})
    s = LessonSession(L, fake([ans]), chat=chat, step_idx=name)
    t = await s.handle_student("How do you pronounce Chenna Gidinai?", "en")
    phrase = s.practice["kn"]
    assert t.action == "practice" and s.step["id"] == "name", (t.action, t.kn)
    assert t.kn == f"{phrase}.{PAUSE}ಈಗ ನೀವು ಹೇಳಿ. {phrase}" and "pronounced" in t.en and "say it after me" in t.en, (t.kn, t.en)
    # A miss: one more try, still on the practice.
    t = await s.handle_student("ನಮಸ್ಕಾರ", "kn")
    assert t.action == "practice" and s.practice and t.kn.startswith("ಇನ್ನೊಮ್ಮೆ ಪ್ರಯತ್ನಿಸಿ."), t.kn
    # Said right: praise, pause, "back to where we left off", pause, the step's question. No LLM call.
    t = await s.handle_student(phrase, "kn")
    q = L["steps"][name]["tutor_kn"]
    assert t.kn == f"ಚೆನ್ನಾಗಿದೆ!{PAUSE}ಸರಿ, ನಾವು ನಿಲ್ಲಿಸಿದ ಕಡೆಯಿಂದ ಮುಂದುವರಿಸೋಣ.{PAUSE}{q}", t.kn
    assert "where we left off" in t.en and s.practice is None and s.step["id"] == "name" and s.attempts == 0
    # Typed in English letters counts too; two misses end the practice kindly.
    s = LessonSession(L, fake([ans]), chat=chat, step_idx=name)
    await s.handle_student("How do you pronounce chennagiddini?", "en")
    t = await s.handle_student("chennagiddini", "en")
    assert t.kn.startswith("ಚೆನ್ನಾಗಿದೆ!"), t.kn
    s = LessonSession(L, fake([ans]), chat=chat, step_idx=name)
    await s.handle_student("How do you pronounce chennagiddini?", "en")
    await s.handle_student("ಏನೋ", "kn")
    t = await s.handle_student("ಏನೋ", "kn")
    assert t.kn.startswith("ಪರವಾಗಿಲ್ಲ") and t.kn.endswith(q) and s.practice is None, t.kn
    # "skip" goes straight back to the lesson.
    s = LessonSession(L, fake([ans]), chat=chat, step_idx=name)
    await s.handle_student("How do you pronounce chennagiddini?", "en")
    t = await s.handle_student("skip", "en")
    assert t.kn == f"ಸರಿ, ನಾವು ನಿಲ್ಲಿಸಿದ ಕಡೆಯಿಂದ ಮುಂದುವರಿಸೋಣ.{PAUSE}{q}", t.kn
    # A question that isn't about a Kannada word: answer, pause, back to where we left off, pause, question.
    async def chat2(msgs): return "There is no fixed timetable."
    async def tr(text): return "ಯಾವುದೇ ನಿಗದಿತ ವೇಳಾಪಟ್ಟಿ ಇಲ್ಲ."
    s = LessonSession(L, fake([ans]), chat=chat2, step_idx=name, translate=tr)
    t = await s.handle_student("When is the next class?", "en")
    assert t.kn.count(PAUSE) == 2 and t.kn.endswith(f"ಮುಂದುವರಿಸೋಣ.{PAUSE}{q}") and s.practice is None, t.kn
asyncio.run(side_practice()); print("side practice OK")

# "Okay" is not an answer, the goodbye step says what to do after a question, practice also works
# after the lesson, and the end-of-lesson reply confirms the pick (the page then acts on it).
async def acks_and_end():
    q_name = FL["steps"][ids.index("name")]["tutor_kn"]
    s = LessonSession(FL, fake([]), step_idx=ids.index("name"))
    t = await s.handle_student("Okay", "en")      # no LLM call, no attempt
    assert t.action == "ack" and s.attempts == 0 and s.step["id"] == "name" and t.kn.endswith(q_name), t.kn
    async def tr(text): return {"see you next time": "ಮತ್ತೆ ಸಿಗೋಣ"}.get(text.strip("'\" ?"), "ಅನುವಾದ")
    async def chat(msgs): return "You say matte sigona."
    ans = json.dumps({"action": "answer", "say_kn": "", "say_en": ""})
    # At the goodbye step: practise, "Okay" doesn't count as a try, then the goodbye reprompt (not silence).
    s = LessonSession(FL, fake([ans]), step_idx=ids.index("goodbye"), translate=tr, chat=chat)
    t = await s.handle_student("How to say 'see you next time'", "en")
    assert t.action == "practice" and s.practice["kn"] == "ಮತ್ತೆ ಸಿಗೋಣ", t.kn
    t = await s.handle_student("Okay", "en")
    assert t.action == "practice" and s.practice["tries"] == 0, t.kn
    t = await s.handle_student("ಮತ್ತೆ ಸಿಗೋಣ", "kn")
    assert t.kn.endswith("ಪಾಠ ಮುಗಿಸಲು ಧನ್ಯವಾದಗಳು ಎಂದು ಹೇಳಿ.") and not s.done, t.kn
    # After the lesson: practise, then "next lesson, repeat, or stop?" again.
    s = LessonSession(FL, fake([ans]), step_idx=ids.index("goodbye"), translate=tr, chat=chat); s.done = True
    t = await s.handle_student("How to say 'see you next time'", "en")
    assert t.action == "practice" and t.lesson_done
    t = await s.handle_student("ಮತ್ತೆ ಸಿಗೋಣ", "kn")
    assert t.kn.endswith("ಅಥವಾ ಈಗ ಸಾಕೇ?") and t.choices and s.choice is None, t.kn
    # "Let's go to the next lesson": AuTut points to the button.
    t = await s.handle_student("lets go to the next lesson", "en")
    assert t.choice == "next" and "start the next lesson" in t.en and "ಬಟನ್" not in t.kn, t.en
asyncio.run(acks_and_end()); print("acks and end OK")


# The new screen: each turn says what the phrase card shows, where the learner is, and the score.
async def screen_fields():
    from progress import load_lessons
    L1 = load_lessons("lessons")[1]
    s = LessonSession(L1, fake([J("advance")] * 20))
    j = s.opening().to_json()
    assert j["focus"]["kind"] == "phrases" and j["focus"]["items"][0]["roman"], j["focus"]
    assert j["position"] == {"phase": "concept", "i": 1, "n": 1}
    j = (await s.handle_student("ಸರಿ", "kn")).to_json()
    first = j["focus"]
    assert first["kind"] == "repeat" and first["kn"] and first["roman"], first
    assert j["position"]["phase"] == "repeat" and j["position"]["i"] == 1
    j = (await s.handle_student(first["kn"], "kn")).to_json()
    assert j["score"] == 1.0 and j["passed"] and j["position"]["i"] == 2, j
    while s.phase != "roleplay":
        await s.handle_student(s.step["expected_kn"][0], "kn")
    f = s.focus()
    assert f["kind"] == "question" and "answer" in f, f
    while s.phase != "mastery":
        await s.handle_student(s.step["expected_kn"][0], "kn")
    assert s.focus()["kind"] == "question" and "answer" not in s.focus()  # no model answer in the check
asyncio.run(screen_fields()); print("screen fields OK")


# Lesson start: AuTut's opening is also spoken in English (english_tts.speakable cleans it up).
def spoken_english():
    from english_tts import speakable
    from flow import READY_LINE_EN, READY_LINE_SPOKEN
    from progress import load_lessons
    L1 = load_lessons("lessons")[1]
    t = LessonSession(L1, fake([])).opening()
    assert t.en.startswith("Step 1 of 4, concept intro.")                 # shown on screen ...
    assert not t.speak_en.startswith("Part") and t.speak_en.startswith("Today:"), t.speak_en  # ... not spoken
    # Spoken: English with no Kannada voice inside it, then the intro in Kannada (key phrases lit one by one).
    assert t.speech == [("en", t.speak_en), ("kn", t.kn)] and "ಇವತ್ತಿನ ಪಾಠದ ಮುಖ್ಯ ಮಾತುಗಳು." in t.kn, t.speech
    assert not has_kannada(t.speak_en) and "Namask" not in t.speak_en and "key phrases are on your card" in t.speak_en, t.speak_en
    assert "Listen to each one in Kannada now" in t.speak_en, t.speak_en
    assert t.to_json()["focus"]
    assert "Say ಸರಿ (sari) when you are ready" in t.en  # the screen still shows the word
    line = speakable(t.speak_en)
    assert "Say okay in Kannada when you are ready" in line and "\n" not in line, line
    from english_tts import segments
    # No Kannada word in the English voice at all, not even romanized ("sari", "namaskara").
    for L in load_lessons("lessons"):
        sess = LessonSession(L, fake([]))
        spoken = sess.opening().speak_en
        assert not has_kannada(spoken), (L["id"], spoken)
        for w in sess.spoken_vocab():
            w = w.strip(" .,!?")
            assert len(w) < 3 or not re.search(r"(?<![\w-])" + re.escape(w) + r"(?![\w-])", spoken, re.I), (L["id"], w, spoken)
        assert not re.search(r"\bsar?i\b| - |/|\(\s*\)", spoken), (L["id"], spoken)
    assert all(lang == "en" for lang, _ in segments(t.speak_en, t.speak_en_kn))
    back = LessonSession(L1, fake([]), step_idx=4).opening()
    # welcome back mid-lesson: the English, then the step in Kannada (not "ಮತ್ತೆ ಸ್ವಾಗತ!" again)
    assert back.speak_en.startswith("Welcome back!") and [lang for lang, _ in back.speech] == ["en", "kn"], back.speech
    assert back.speech[1][1] and not back.speech[1][1].startswith("ಮತ್ತೆ ಸ್ವಾಗತ")
    w = LessonSession(L1, fake([])).opening(welcome_lessons=6)
    assert [lang for lang, _ in w.speech] == ["en", "en", "kn"], w.speech
    assert not has_kannada(w.speech[0][1]) and w.speech[2][1].startswith("ನಮಸ್ಕಾರ! ಇವತ್ತಿನ")   # not the welcome's Kannada
    s = LessonSession(L1, fake([J("advance")]))
    s.opening()
    assert asyncio.run(s.handle_student("ಸರಿ", "kn")).speak_en is None  # only the opening
spoken_english(); print("spoken english OK")


# ---- Answer checking is by whole words, and garbled model output never reaches the learner.
from tutor import word_check, wrong_word, is_garbled, clean_answer
SON = ["ಆ ಹುಡುಗ ನನ್ನ ಮಗ", "ನನ್ನ ಮಗ", "ಅವನು ನನ್ನ ಮಗ"]
FINE = ["ನಾನು ಚೆನ್ನಾಗಿದ್ದೀನಿ", "ಚೆನ್ನಾಗಿದ್ದೀನಿ", "ಚೆನ್ನಾಗಿದ್ದೇನೆ"]


def whole_word_matching():
    # "magalu" (daughter) is not "maga" (son), although the letters of ಮಗ are inside ಮಗಳು.
    assert match_score("ಆ ಹುಡುಗ ನನ್ನ ಮಗಳು", SON, "contains") < 0.8
    assert match_score("ನನ್ನ ಮಗಳು", SON, "contains") < 0.8
    assert wrong_word("ಆ ಹುಡುಗ ನನ್ನ ಮಗಳು", SON, "contains") == ("ಮಗ", "ಮಗಳು")
    assert match_score("ಆ ಹುಡುಗ ನನ್ನ ತಮ್ಮ", SON, "contains") < 0.8          # "my younger brother"
    assert match_score("ನನ್ನ", SON, "contains") < 0.8                        # half the answer
    # Right answers still pass: exact, with small speech-recognition slips, words split or run together.
    for ok in ("ಆ ಹುಡುಗ ನನ್ನ ಮಗ", "ಆ ಹುಡುಗ ನನ್ನ ಮಗ.", "ನನ್ನಮಗ", "ಅವನು ನನ್ನ ಮಗ"):
        assert match_score(ok, SON, "contains") >= 0.8, ok
    assert wrong_word("ಆ ಹುಡುಗ ನನ್ನ ಮಗ", SON, "contains") is None
    # Extra words around the answer are fine: a greeting first, as people do.
    for ok in ("ನಮಸ್ಕಾರ ನಾನು ಚೆನ್ನಾಗಿದ್ದೀನಿ", "ನಮಸ್ಕಾರ, ನಾನು ಚೆನ್ನಾಗಿದ್ದೀನಿ.", "ನಾನು ಚೆನ್ನಾಗಿ ದ್ದೀನಿ",
               "ನಾನು ಚೆನ್ನಾಗಿದೀನಿ", "ಚೆನ್ನಾಗಿದ್ದೇನೆ ಧನ್ಯವಾದಗಳು"):
        assert match_score(ok, FINE, "contains") >= 0.8, ok
    assert match_score("ನಾನು ಚೆನ್ನಾಗಿಲ್ಲ", FINE, "contains") < 0.8           # "I am not well"
    assert word_check("ನನ್ನ ಹೆಸರು ತೀರ್ಥಂಕರ್", "ನನ್ನ ಹೆಸರು", "prefix")[0] == 1.0
    # Garbled decoder output (seen live) is detected; normal English answers are not.
    assert is_garbled("� closures �:// �ın readcrigue. ant.")
    assert is_garbled("closures readcrigue ant") and is_garbled("{\"x\": 1}")
    for ok in ("There is no fixed timetable.", "The capital of Karnataka is Bengaluru.", "Well done!",
               "Say ಆ ಹುಡುಗ ನನ್ನ ಮಗ (aa huduga nanna maga), 'that boy is my son'."):
        assert not is_garbled(ok.replace("ಆ ಹುಡುಗ ನನ್ನ ಮಗ", "")), ok
    assert clean_answer("� closures �:// �ın readcrigue. ant.") == ""
    assert parse_llm_json(J("explain", en="� closures �:// �ın"))["say_en"] == ""
whole_word_matching(); print("whole-word matching OK")


def _lesson(lid):
    return next(x for x in LS if x["id"] == lid)


def _at(lesson, step_id, llm, **kw):
    s = LessonSession(lesson, llm, **kw)
    s.step_idx = [st["id"] for st in lesson["steps"]].index(step_id)
    return s


async def strict_checking():
    L1b = _lesson("lesson_01b_family")
    # The LLM wrongly accepts "that boy is my daughter": the code vetoes it and coaches the word.
    lenient = fake([J("advance", en="Very good! The check is done.")] * 3)
    s = _at(L1b, "check_son_far", lenient)
    t = await s.handle_student("ಆ ಹುಡುಗ ನನ್ನ ಮಗಳು", "kn")
    assert t.action == "retry" and not t.passed and s.step["id"] == "check_son_far", (t.action, s.step["id"])
    assert "ಮಗಳು (Magaḷu)" in t.en and "ಮಗ (Maga)" in t.en and "check is done" not in t.en, t.en
    assert s.results.get("check_son_far") is None and s.attempts == 1
    # The right answer then passes.
    t = await s.handle_student("ಆ ಹುಡುಗ ನನ್ನ ಮಗ", "kn")
    assert t.passed and s.results["check_son_far"] == "passed"
    # Same in the roleplay step.
    s = _at(L1b, "son_far", fake([J("advance")] * 3))
    t = await s.handle_student("ನನ್ನ ಮಗಳು", "kn")
    assert t.action == "retry" and s.step["id"] == "son_far"

    # A fuller right answer ("Hello, I am fine") passes at once. The LLM is not even asked, so it
    # can't turn the reply into a side question with a garbled answer (seen live).
    async def no_llm(msgs):
        raise AssertionError("the LLM must not be called for a clear match")
    garble = fake(["� closures �:// �ın readcrigue. ant."] * 3)
    s = _at(L1b, "check_how_are_you", no_llm, chat=garble)
    t = await s.handle_student("ನಮಸ್ಕಾರ ನಾನು ಚೆನ್ನಾಗಿದ್ದೀನಿ", "kn")
    assert t.passed and s.step["id"] == "check_father_near" and s.results["check_how_are_you"] == "first_try"
    assert "closures" not in t.en and "go back to where we left off" not in t.en, t.en
    # Also when the LLM is used for Kannada (llm_kannada=True) and calls it a side question.
    s = _at(L1b, "check_how_are_you", fake([J("answer", en="� closures �://")]), chat=garble, llm_kannada=True)
    t = await s.handle_student("ನಮಸ್ಕಾರ ನಾನು ಚೆನ್ನಾಗಿದ್ದೀನಿ", "kn")
    assert t.passed and s.step["id"] == "check_father_near" and "closures" not in t.en, t.en
    # A Kannada reply that isn't a question is an attempt, never a detour, even if the LLM says "answer".
    s = _at(L1b, "check_how_are_you", fake([J("answer", en="x")]), chat=garble)
    t = await s.handle_student("ನಾನು ಚೆನ್ನಾಗಿಲ್ಲ", "kn")
    assert t.action == "retry" and s.step["id"] == "check_how_are_you" and "closures" not in t.en, t.en
    # A garbled answer to a real English question becomes a polite "please ask again".
    s = _at(L1b, "check_how_are_you", fake([J("answer", en="x")]), chat=garble)
    t = await s.handle_student("When is the next class?", "en")
    assert "closures" not in t.en and "ask me again" in t.en and s.step["id"] == "check_how_are_you", t.en
    # Garbled English in a retry/explain reply falls back to the step's own hint.
    s = _at(L1b, "check_how_are_you", fake([J("retry", en="� closures �://")]), llm_kannada=True)
    t = await s.handle_student("ಏನೋ", "kn")
    assert t.en == s.step["hint_en"], t.en
asyncio.run(strict_checking()); print("strict checking OK")


async def open_answers():
    """"Where did you go yesterday?": any place is right. The example's ಅಂಗಡಿಗೆ (to the shop) is
    an open word, never the "wrong word"; the tense is what is graded."""
    from tutor import graded_phrases, dative_slip, dative_of, wrong_word
    L5b = _lesson("lesson_05b_tenses")
    past = next(x for x in L5b["steps"] if x["id"] == "past")
    assert graded_phrases(past)[0] == "ನಿನ್ನೆ ನಾನು ಹೋಗಿದ್ದೆ"
    # The verb misheard: the note is about the verb, not about the place.
    assert wrong_word("ನಿನ್ನೆ ನಾನು ಊರಿಗೆ ಹೋಗಿತ್ತು", graded_phrases(past), "contains") == ("ಹೋಗಿದ್ದೆ", "ಹೋಗಿತ್ತು")
    for w, d in (("ಊರು", "ಊರಿಗೆ"), ("ಮನೆ", "ಮನೆಗೆ"), ("ದೇವಸ್ಥಾನ", "ದೇವಸ್ಥಾನಕ್ಕೆ"), ("ಆಫೀಸ್", "ಆಫೀಸಿಗೆ")):
        assert dative_of(w) == d, (w, dative_of(w))
    async def no_llm(msgs):
        raise AssertionError("the LLM must not be called for a clear match")
    # Home town without -ಗೆ: passes, with a gentle note on ಊರಿಗೆ.
    s = _at(L5b, "past", no_llm)
    t = await s.handle_student("ನಿನ್ನೆ ನಾನು ಊರು ಹೋಗಿದ್ದೆ", "kn")
    assert t.passed and "ಅಂಗಡಿಗೆ" not in t.en and "ಊರಿಗೆ" in t.en and "small point" in t.en, t.en
    # With -ಗೆ: passes, no note.
    s = _at(L5b, "past", no_llm)
    t = await s.handle_student("ನಿನ್ನೆ ನಾನು ಮೈಸೂರಿಗೆ ಹೋಗಿದ್ದೆ", "kn")
    assert t.passed and "small point" not in t.en, t.en
    # A wrong verb with another place: coached on the verb, never told it "needs" ಅಂಗಡಿಗೆ.
    s = _at(L5b, "past", fake([J("advance")] * 3))
    t = await s.handle_student("ನಿನ್ನೆ ನಾನು ಊರಿಗೆ ಹೋಗಿತ್ತು", "kn")
    assert t.action == "retry" and "ಅಂಗಡಿಗೆ (" not in t.en.split(".")[0] and "ಹೋಗಿದ್ದೆ" in t.en, t.en
    # Same in the neighbour role-play, where the example also has "to bring milk".
    L1e = _lesson("lesson_01e_neighbour")
    went = next(x for x in L1e["steps"] if x["id"] == "where_went")
    assert dative_slip("ಹಾಲು ತರಲು ಹೋಗಿದ್ದೆ", went) is None
    s = _at(L1e, "where_went", no_llm)
    t = await s.handle_student("ನಾನು ಪಾರ್ಕಿಗೆ ಹೋಗಿದ್ದೆ", "kn")
    assert t.passed and "small point" not in t.en, t.en
    # Every open word is a word of the step's first expected phrase (no typos in the lessons).
    for l in LS_ALL:
        for st in l["steps"]:
            for w in st.get("open_words") or []:
                assert w in st["expected_kn"][0].split(), (l["id"], st["id"], w)
asyncio.run(open_answers()); print("open answers OK")


def push_to_talk_page():
    """The mic never cuts the learner off on a pause: tap to start / tap to send, or hold the spacebar."""
    import re as _re
    page = open("index.html", encoding="utf-8").read()
    assert "silenceMs" not in page and "noSpeechMs" not in page
    assert _re.search(r'addEventListener\("keydown"[^\n]*\n[^\n]*e\.code !== "Space"', page)
    assert _re.search(r'addEventListener\("keyup"[^\n]*\n[^\n]*e\.code !== "Space"', page)
    assert "spaceHeld && recording()) finishRecording()" in page
push_to_talk_page(); print("push-to-talk page OK")


def folded_marks():
    """Missing fine marks (n/n, l/l, long vowels, aspirates) still pass; a different word does not."""
    BRO = ["ಅವರು ನನ್ನ ಅಣ್ಣ", "ನನ್ನ ಅಣ್ಣ"]
    assert match_score("ಅವರು ನನ್ನ ಅನ್ನ", BRO, "contains") == 1.0             # "anna" for "anna" (seen live)
    assert match_score("ಅವರು ನನ್ನ ಅಣ್ಣ", BRO, "contains") == 1.0
    assert match_score("ಅವರು ನನ್ನ ತಮ್ಮ", BRO, "contains") < 0.8              # younger brother: wrong
    assert match_score("ನಾನು ಚೆನ್ನಾಗಿದ್ದಿನಿ", FINE, "contains") >= 0.8      # short i for long ii
    assert match_score("ದನ್ಯವಾದಗಳು", ["ಧನ್ಯವಾದಗಳು"], "contains") == 1.0      # no aspirate
    assert match_score("ನನ್ನ ಮಗಲು", ["ನನ್ನ ಮಗಳು"], "contains") == 1.0        # l for l
    assert match_score("ನನ್ನ ಮಗಳು", SON, "contains") < 0.8                    # daughter is still not son
    assert match_score("ಆ ಹುಡುಗ ನನ್ನ ಮಗಲು", SON, "contains") < 0.8
folded_marks(); print("folded marks OK")


async def folded_marks_session():
    L1c = _lesson("lesson_01c_family_more")
    rep = next(st["id"] for st in L1c["steps"] if st.get("phase") == "repeat" and "ಅಣ್ಣ" in st["expected_kn"][0])
    async def no_llm(msgs):
        raise AssertionError("the LLM must not be called for a clear match")
    s = _at(L1c, rep, no_llm)
    t = await s.handle_student("ಅವರು ನನ್ನ ಅನ್ನ", "kn")
    assert t.passed and "Not quite" not in t.en and s.results[rep] == "first_try", t.en
asyncio.run(folded_marks_session()); print("folded marks session OK")


async def spoken_end_choice():
    """At "next lesson, repeat, or stop?" what the learner says decides; unclear replies are asked again."""
    for said, want in [("ಈಗ ಸಾಕೆ", "stop"), ("ಈಗ ಸಾಕೇ", "stop"), ("ಈಗ ಸಾಕು", "stop"), ("ಸಾಕ", "stop"),
                       ("ಮತ್ತೆ ಸಿಗೋಣ", "stop"), ("ಮತ್ತ", "repeat"), ("ಮತ್ತೆ ಮಾಡೋಣ", "repeat"),
                       ("ಮುಂದಿನದು", "next"), ("ಮುಂದಿನ ಪಾಟ", "next"), ("Iga sake", "stop"), ("Iga saaku", "stop"),
                       ("mundina paata", "next"), ("matte", "repeat"), ("next", "next"), ("stop", "stop"),
                       ("ಸ್ಟಾಪ್", "stop"), ("ನೆಕ್ಸ್ಟ್", "next"), ("ರಿಪೀಟ್", "repeat")]:  # last three: English said in Kannada mode
        lang = "kn" if has_kannada(said) else "en"
        assert end_choice(said, lang) == want, (said, end_choice(said, lang))
    for said in ("ಹ್ಮ್", "ಈಗ", "ನಮಸ್ಕಾರ", "banana"):
        assert end_choice(said, "kn" if has_kannada(said) else "en") is None, said
    s = LessonSession(FL, fake([J("advance")]), step_idx=ids.index("goodbye"))
    await s.handle_student("ಧನ್ಯವಾದಗಳು", "kn")
    t = await s.handle_student("ಈಗ ಸಾಕೆ", "kn")       # seen live: was not understood
    assert t.action == "choice" and t.choice == "stop" and "button" not in t.en.lower(), (t.action, t.en)
    s.choice = None
    t = await s.handle_student("ನಮಸ್ಕಾರ", "kn")       # not a choice: say so, ask again, say how
    assert t.action == "ask_choice" and s.choice is None and t.choices
    assert t.en.startswith("Sorry, I didn't catch that.") and "ಸಾಕು (sāku)" in t.en and "tap" not in t.en, t.en
    assert t.kn.startswith("ಕ್ಷಮಿಸಿ") and t.kn.endswith("ಸಾಕೇ?"), t.kn
    s2 = LessonSession(FL, fake([J("advance")]), step_idx=ids.index("goodbye"), has_next=False)
    await s2.handle_student("ಧನ್ಯವಾದಗಳು", "kn")
    t = await s2.handle_student("ಹ್ಮ್", "kn")
    assert "mundina" not in t.en and "matte" in t.en, t.en
    page = open("index.html", encoding="utf-8").read()
    assert "pendingChoice" in page  # the page carries out a spoken pick once AuTut has finished
asyncio.run(spoken_end_choice()); print("spoken end choice OK")


def pause_page():
    """Pause freezes the lesson (voice, mic, input; server messages wait); Resume says the last sentence again."""
    page = open("index.html", encoding="utf-8").read()
    for needed in ('id="pauseBtn"', 'id="pauseLabel"', "function pauseLesson()",
                   "async function resumeLesson()", "heldMsgs.push(event)",
                   "paused ? resumeLesson() : pauseLesson()",                       # one button, both ways
                   "body.paused * { pointer-events: none !important; }",            # nothing else reacts
                   "body.paused #pauseBtn, body.paused #pauseBtn * { pointer-events: auto !important"):
        assert needed in page, needed
    assert "pauseVeil" not in page and "resumeBtn" not in page                # no separate pause screen
    # The button sits in the left panel, right after "Reset this lesson".
    assert page.index('id="resetBox"') < page.index('id="pauseBtn"') < page.index("</aside>")
    pause = page[page.index("function pauseLesson()"):page.index("async function resumeLesson()")]
    assert "stopRecorder(true)" in pause and "currentSrc.stop()" in pause     # mic dropped, voice stopped
    assert "resumeFrom = waiting ? -1 : lastTurnAudio.length - 1" in pause
    resume = page[page.index("async function resumeLesson()"):page.index("function showPaused(")]
    assert "lastTurnAudio[i]" in resume and "Math.max(0, resumeFrom)" in resume  # the last sentence again
    assert '$("micBtn").disabled = paused ||' in page and '$("textInput").disabled = paused ||' in page
    assert "if (paused || playing || playQueue.length === 0) return;" in page
pause_page(); print("pause page OK")


def home_page():
    """Start screen: two columns like the lesson (watch, pick up, reset all, red Stop | divider | all lessons)."""
    page = open("index.html", encoding="utf-8").read()
    home = page[page.index('<section id="homeView"'):page.index('<section id="lessonView"')]
    left, right = home.split('<div class="home-right">')
    for needed in ('id="hero"', 'id="resetAllBtn"', 'id="resetAllYes"', 'id="resetAllNo"', 'id="homeStopBtn"'):
        assert needed in left, needed
    assert 'id="lessonList"' in right and "All lessons" in right
    assert "<aside" not in home                                            # the lesson panel stays the only aside
    assert '$("homeLeft").prepend($("watchCard"))' in page                 # the same round watch, moved
    assert "border-left: 2px solid var(--border-strong); padding-left: 24px; }" in page   # the divider
    reset = page[page.index('$("resetAllYes").onclick'):page.index('$("homeStopBtn").onclick')]
    assert "/api/reset_all" in reset and "startLesson(firstLesson().id, true)" in reset
    assert 'lessons.find((l) => l.id === "lesson_01a_introduction")' in page
    stop = page[page.index('$("homeStopBtn").onclick'):]
    stop = stop[:stop.index("};")]
    assert "leaveLesson()" in stop and "speechSynthesis.cancel()" in stop
    # Lesson rows: light green when finished, light yellow when partly done, white otherwise.
    assert '" row-done" : (c.status === "in_progress" || done) ? " row-partial" : ""' in page
    assert ".lesson-row.row-done { background:" in page and ".lesson-row.row-partial { background:" in page
    assert 'if (nDone === ls.length || (skipped && !going)) det.classList.add("group-done")' in page    # collapsed groups coloured too
    assert ".lesson-group.group-done { background:" in page and ".lesson-group.group-partial { background:" in page
home_page(); print("home page OK")


# ---- What AuTut says aloud, and in which order (English first at lesson start; English answers).
from tutor import welcome_lines


def _send_turn_fn():
    """app.send_turn without loading the speech models: its source, run against stand-ins."""
    import ast
    src = open("app.py", encoding="utf-8").read()
    fns = [n for n in ast.parse(src).body
           if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in ("send_turn", "split_sentences", "_phrase_key")]
    ns = {"json": json, "asyncio": asyncio, "re": re, "PAUSE": "\n", "kannada_only": kannada_only, "EN_GAP_SECS": 1.0,
          "PAUSE_SECS": 0.9, "PHRASE_GAP_SECS": 1.0,
          "INTRO_LEAD_KN": "ಇವತ್ತಿನ ಪಾಠದ ಮುಖ್ಯ ಮಾತುಗಳು.", "INTRO_LEAD_EN": "Key phrases:", "WebSocket": object, "TTS_LAST_ERROR": {"error": None}, "M": {"en_tts": True},
          "synthesize": lambda t: ("KN", t), "synthesize_en": lambda t: ("EN", t),
          "silence_wav": lambda secs: ("GAP", secs)}
    exec(compile(ast.Module(body=fns, type_ignores=[]), "app.py", "exec"), ns)
    return ns


class _WS:
    def __init__(self): self.out = []
    async def send_text(self, t): self.out.append(("TEXT", json.loads(t).get("type")))
    async def send_bytes(self, b): self.out.append(b)


async def _spoken(turn):
    ns = _send_turn_fn(); ws = _WS()
    await ns["send_turn"](ws, turn)
    return [x for x in ws.out if x[0] in ("KN", "EN", "GAP")]


async def speech_order():
    L1 = LS[0]
    # Lesson start: English first (no Kannada voice inside it), then the intro in Kannada.
    t = LessonSession(L1, fake([])).opening()
    assert t.speech == [("en", t.speak_en), ("kn", t.kn)], t.speech
    out = await _spoken(t)
    first_kn = next(i for i, x in enumerate(out) if x[0] == "KN")
    assert out[0][0] == "EN" and all(x[0] != "EN" for x in out[first_kn:]), out
    # A new learner: AuTut introduces itself in English, then the lesson start in English, then the
    # intro in Kannada (not the welcome's Kannada).
    t = LessonSession(L1, fake([])).opening(welcome_lessons=5)
    w_kn, w_en = welcome_lines(5)
    assert "five lessons" in w_en and "AuTut" in w_en and "ಐದು ಪಾಠಗಳಿವೆ" in w_kn and "keep trying in Kannada" in w_en
    assert t.speech[:2] == [("en", w_en), ("en", t.speak_en)] and t.speech[2][0] == "kn" and t.action == "welcome"
    assert w_kn not in t.speech[2][1]
    assert t.en.startswith(w_en) and t.kn.startswith(w_kn)     # the screen still shows both
    out = await _spoken(t)
    spoken = [x for x in out if x[0] != "GAP"]
    assert spoken[0][0] == "EN" and spoken[0][1].startswith("Hello! My name is AuTut"), spoken[0]
    assert [x[0] for x in spoken[:2]] == ["EN", "EN"] and spoken[-1][0] == "KN", spoken
    # A returning learner gets no introduction.
    assert LessonSession(L1, fake([])).opening().action != "welcome"
    # During the lesson: Kannada only.
    s = LessonSession(L1, fake([J("advance")])); s.opening()
    t = await s.handle_student("ಸರಿ", "kn")
    assert t.speech is None and t.speak_en is None and all(x[0] in ("KN", "GAP") for x in await _spoken(t))
    # The student asks in English: the answer is spoken in English, then back to the lesson in Kannada.
    async def chat(msgs): return "There is no fixed timetable."
    s = LessonSession(L1, fake([J("answer")]), chat=chat); s.step_idx = 2
    t = await s.handle_student("When is the next class?", "en")
    assert t.speech[0] == ("en", "There is no fixed timetable.") and t.speech[1][0] == "kn", t.speech
    assert s.step["tutor_kn"] in t.speech[1][1] and "ಕ್ಷಮಿಸಿ" not in t.speech[1][1]
    out = await _spoken(t)
    assert out[0] == ("EN", "There is no fixed timetable.") and out[1][0] == "GAP" and out[-1][0] == "KN"
    # A Kannada question is still answered in Kannada.
    s = LessonSession(L1, fake([J("answer", en="I am an AI tutor.")]), chat=chat); s.step_idx = 2
    t = await s.handle_student("ನೀವು ಯಾರು?", "kn")
    assert not t.speech or t.speech[0][0] != "en"
asyncio.run(speech_order()); print("speech order OK")


def lesson_layout_page():
    """Left group (round watch on top) | divider | right group: boxed phrase panel, then a boxed chat panel."""
    page = open("index.html", encoding="utf-8").read()
    aside = page[page.index('<aside class="panel">'):page.index("</aside>")]
    assert aside.index('class="card watch-card"') < aside.index('class="spine card"')    # watch on top
    for hand in ('id="handH"', 'id="handM"', 'id="handS"'):
        assert hand in aside
    assert "function tickWatch()" in page and "setInterval(() => { tickClock(); tickWatch(); }, 1000)" in page
    stage = page[page.index('<main class="stage">'):page.index("</main>")]
    assert stage.index('class="card stage-top"') < stage.index('id="focus"') < stage.index('class="card chat-panel"') < stage.index('id="feed"')
    assert ".stage { border-left: 2px solid var(--border-strong)" in page                 # the vertical line
    assert '"AuTut is getting ready…"' in page                                            # the phrase box is never blank
assert True
lesson_layout_page(); print("lesson layout page OK")


def tts_full_stop():
    """Practice phrases reach the TTS with their full stop stripped. Indic-TTS then ends the audio
    mid-vowel ('ಪುಸ್ತಕ' heard as 'pustak'), so synthesize() puts one back."""
    import ast
    src = open("app.py", encoding="utf-8").read()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "end_sentence")
    ns = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "app.py", "exec"), ns)
    end = ns["end_sentence"]
    assert end("ಹೌದು, ಇದು ನನ್ನ ಪುಸ್ತಕ") == "ಹೌದು, ಇದು ನನ್ನ ಪುಸ್ತಕ."
    assert end("ನೀವು ಹೇಗಿದ್ದೀರಿ?") == "ನೀವು ಹೇಗಿದ್ದೀರಿ?" and end("ನಮಸ್ಕಾರ!") == "ನಮಸ್ಕಾರ!"
    assert end("ಸರಿ.") == "ಸರಿ." and end("ಸರಿ,") == "ಸರಿ." and end("") == ""
    body = src[src.index("def synthesize(text: str)"):src.index("\nLLM_JSON_SCHEMA =")]
    assert body.index("kannada_only(text)") < body.index("end_sentence(text)") < body.index("TTS_CACHE")
tts_full_stop(); print("tts full stop OK")


def tts_spaced_stop():
    """Indic-TTS drops a final inherent 'a' when the full stop touches the word ('ಇದು ಯಾರ ಜಾಗ.'
    heard as 'idu yaara jaag'); synthesize() spaces the stop off for that backend."""
    import ast
    src = open("app.py", encoding="utf-8").read()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "space_stops")
    ns = {"re": re}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "app.py", "exec"), ns)
    sp = ns["space_stops"]
    assert sp("ಇದು ಯಾರ ಜಾಗ.") == "ಇದು ಯಾರ ಜಾಗ ."
    assert sp("ನಮಸ್ಕಾರ! ಸಿದ್ಧವೇ?") == "ನಮಸ್ಕಾರ ! ಸಿದ್ಧವೇ ?"
    assert sp("ಜಾಗ .") == "ಜಾಗ ." and sp("ಸ್ವಾಮಿ, ಇದು ಯಾವ ಊರು.") == "ಸ್ವಾಮಿ, ಇದು ಯಾವ ಊರು ."
    body = src[src.index("def synthesize(text: str)"):src.index("\nLLM_JSON_SCHEMA =")]
    assert body.index("end_sentence(text)") < body.index("space_stops(text)") < body.index("TTS_CACHE")
tts_spaced_stop(); print("tts spaced stop OK")


def key_phrase_marks():
    """Lesson start: each key phrase is its own clip with a gap around it, and a "mark" message
    before it lights that phrase on the card while it plays."""
    src = open("app.py", encoding="utf-8").read()
    body = src[src.index("async def send_turn"):src.index("async def send_progress")]
    assert '"type": "mark"' in body and "PHRASE_GAP_SECS" in body and "kn_pieces" in body
    page = open("index.html", encoding="utf-8").read()
    assert 'p.type === "mark"' in page and "decoded.lelaMark = clip.mark" in page
    assert ".phrase-item.speaking" in page and "it.dataset.i" in page
key_phrase_marks(); print("key phrase marks OK")


async def key_phrase_pacing():
    """Lesson 2b start: English first, then the intro in Kannada, each key phrase said on its own
    and lit on the card while it is heard, in order."""
    L = next(l for l in LS if l["id"] == "lesson_02b_train")
    t = LessonSession(L, fake([])).opening(welcome_lessons=3)
    ns = _send_turn_fn()
    marks, out = [], []
    class WS:
        async def send_text(self, x):
            d = json.loads(x)
            if d.get("type") == "mark": marks.append(d["phrase"]); out.append(("MARK", d["phrase"]))
        async def send_bytes(self, b): out.append(b)
    await ns["send_turn"](WS(), t)
    lit = [m for m in marks if m is not None]
    assert t.focus["items"] and lit == list(range(len(t.focus["items"]))), marks
asyncio.run(key_phrase_pacing()); print("key phrase pacing OK")


# "Kannada" misheard as "Canada" by English ASR; "sari" respelled for the English voice.
def kannada_not_canada():
    from tutor import fix_kannada, ANSWER_TEXT_PROMPT
    assert fix_kannada("What is a student in Canada?") == "What is a student in Kannada?"
    assert fix_kannada("how do I say water in canadian") == "how do I say water in Kannada"
    assert fix_kannada("What is the Canadian word for book?") == "What is the Kannada word for book?"
    assert fix_kannada("Kannada is nice") == "Kannada is nice"
    assert "Canada" in ANSWER_TEXT_PROMPT
    from english_tts import respell, speakable
    from flow import READY_LINE_SPOKEN
    assert "sari" not in READY_LINE_SPOKEN.lower()    # the start line says "okay", no Kannada word
    assert respell("Say sari, okay. Sorry!") == "Say suh-ree, okay. Sorry!"
    seen = []

    async def go():
        from progress import load_lessons
        s = LessonSession(load_lessons("lessons")[1], fake([]))
        s.opening()
        orig = s._answer_turn

        async def spy(text, lang, decision):
            seen.append(text)
            return await orig(text, lang, decision)
        s._answer_turn = spy
        await s.handle_student("What is a student in Canada?", "en")
    try:
        asyncio.run(go())
    except Exception:
        pass
    assert not seen or "Canada" not in seen[0], seen
kannada_not_canada(); print("kannada not canada OK")


# "How do you say student in Kannada?": the English matches the word AuTut teaches.
def word_question_english():
    from progress import load_lessons

    async def go(q, translated):
        async def tr(en):
            return translated
        s = LessonSession(load_lessons("lessons")[1], fake(['{"action":"answer","say_kn":"","say_en":"You were supposed to say namaskara.","note":""}']),
                          translate=tr)
        s.opening()
        return await s.handle_student(q, "en")
    t = asyncio.run(go("How do you say student in Kannada?", "ವಿದ್ಯಾರ್ಥಿನಿ"))
    assert t.action == "practice" and "namaskara" not in t.en.lower(), t.en
    assert t.en.startswith("In Kannada, student is ವಿದ್ಯಾರ್ಥಿ (") and "female student is ವಿದ್ಯಾರ್ಥಿನಿ" in t.en, t.en
    assert t.kn.startswith("ವಿದ್ಯಾರ್ಥಿ."), t.kn
    t = asyncio.run(go("What is water in Canada?", "ನೀರು"))
    assert t.en.startswith("In Kannada, water is ನೀರು (") and t.kn.startswith("ನೀರು."), (t.en, t.kn)
word_question_english(); print("word question english OK")


# "ನಿಮ್ಮ ಮನೆಯಲ್ಲಿದೆ" (nimma maneyallide) for "ನಿಮ್ಮ ಮನೆ ಎಲ್ಲಿದೆ?": right, with two words run together.
# AuTut says so in English and Kannada (both spoken) and goes on, instead of "the word here is Mane".
def run_together_near_miss():
    from tutor import run_together
    L1A = json.load(open("lessons/classroom_01_introducing_yourself.json", encoding="utf-8"))
    i = next(k for k, st in enumerate(L1A["steps"]) if st["id"] == "ask_house")
    st = L1A["steps"][i]
    for said in ("ನಿಮ್ಮ ಮನೆಯಲ್ಲಿದೆ", "ನಿಮ್ಮ ಮನೆಯಲ್ಲಿದೆ?", "ನಿಮ್ಮ ಮನೆಎಲ್ಲಿದೆ", "Nimma maneyallide"):
        n = run_together(said, st)
        assert n and (n["a"], n["b"]) == ("ಮನೆ", "ಎಲ್ಲಿದೆ"), (said, n)
    # Not near-misses: a wrong word stays wrong.
    for said in ("ನನ್ನ ಮನೆಯಲ್ಲಿದೆ", "ಮನೆಯಲ್ಲಿದೆ", "ನಿಮ್ಮ ಮನೆಯಲ್ಲಿ"):
        assert run_together(said, st) is None, said
    son = {"expected_kn": ["ನನ್ನ ಮಗ"], "hint_en": "Say ಆ ಹುಡುಗ ನನ್ನ ಮಗ (aa huduga nanna maga)."}
    for said in ("ಆ ಹುಡುಗ ನನ್ನಮಗಳು", "ಆ ಹುಡುಗ ನನ್ನ ಮಗಳು", "ನನ್ನಮಗಳು"):
        assert run_together(said, son) is None, said

    async def go():
        s = LessonSession(L1A, fake([]))   # no LLM call needed
        s.step_idx = i
        return s, await s.handle_student("ನಿಮ್ಮ ಮನೆಯಲ್ಲಿದೆ", "kn")
    s, t = asyncio.run(go())
    assert t.passed is True and s.step_idx == i + 1, (t.action, s.step_idx)
    assert t.en.startswith('Almost right! I heard "Nimma maneyallide"') and '"yallide"' in t.en, t.en
    assert "the word here is" not in t.en
    assert t.kn.startswith("ಬಹುತೇಕ ಸರಿ!") and "ನಿಮ್ಮ ಮನೆ ಎಲ್ಲಿದೆ?" in t.kn, t.kn
    assert t.speech[0][0] == "en" and t.speech[0][1].startswith("Almost right!") and t.speech[1] == ("kn", t.kn)
    spoken = asyncio.run(_spoken(t))
    assert spoken[0][0] == "EN" and ("KN", "ಮನೆ") in spoken and ("KN", "ಎಲ್ಲಿದೆ") in spoken, spoken
run_together_near_miss(); print("run-together near-miss OK")


# A retry's coaching is spoken as it is shown: the English first, then the Kannada hint.
def retry_spoken():
    s = LessonSession(L, fake([J("retry")]))
    s.opening()
    t = asyncio.run(s.handle_student("ಏನೋ", "kn"))
    assert t.action == "retry" and t.speech and t.speech[0] == ("en", t.en) and t.speech[-1] == ("kn", t.kn), t.speech
    spoken = asyncio.run(_spoken(t))
    assert spoken[0][0] == "EN" and spoken[-1][0] == "KN", spoken
retry_spoken(); print("retry spoken OK")


# "What is 'Siddave'?" in the concept intro (the intro ends with ಸಿದ್ಧವೇ?): AuTut explains the word
# in English and Kannada, then asks "ready?" again. It is not "Sure, slowly" + the whole intro, and
# no LLM call is needed (ಸಿದ್ಧವೇ is one of AuTut's own words).
def word_meaning_in_intro():
    from tutor import word_meaning_asked
    assert word_meaning_asked("what is 'Siddave'", "en") == ("Siddave", False)
    assert word_meaning_asked("What does siddave mean?", "en") == ("siddave", True)
    assert word_meaning_asked("ಸಿದ್ಧವೇ ಅಂದರೆ ಏನು?", "kn") == ("ಸಿದ್ಧವೇ", True)
    for t in ("What does it mean?", "what is this?", "What is a student in Kannada?", "repeat please"):
        assert word_meaning_asked(t, "en")[0] is None, t
    L2B = next(l for l in LS if l["id"].startswith("lesson_02b") or l.get("num") == "2B")
    for heard, lang in (("what is 'Siddave'", "en"), ("What does Siddhave mean?", "en"),
                        ("ಸಿದ್ಧವೇ ಅಂದ್ರೆ ಏನು?", "kn")):
        s = LessonSession(L2B, fake([]))
        s.opening()
        t = asyncio.run(s.handle_student(heard, lang))
        assert t.action == "answer" and s.step["id"] == "intro" and s.attempts == 0, (heard, t.action)
        assert "ಸಿದ್ಧವೇ (Siddhavē) means 'are you ready?'" in t.en, t.en
        assert "Key phrases" not in t.en and "Step 1 of 4" not in t.en and "slowly" not in t.en, t.en
        assert t.kn.startswith("ಸಿದ್ಧವೇ ಅಂದರೆ ತಯಾರಾಗಿದ್ದೀರಾ?") and t.kn.endswith("ಸಿದ್ಧವೇ?"), t.kn
        if lang == "en":
            assert t.speech[0] == ("en", t.en.split("\n")[0]) and t.speech[1][0] == "kn", t.speech
    # "What does X mean?" about a phrase on the cards: its English from the lesson, no LLM call.
    s = LessonSession(L2B, fake([]))
    s.opening()
    t = asyncio.run(s.handle_student("what does idu yara chila mean?", "en"))
    assert t.action == "answer" and "means 'whose bag is this?'" in t.en, t.en
    # A real "say it again slowly" in the intro: the intro is said again, but the card stays short.
    s = LessonSession(L2B, fake([]))
    s.opening()
    t = asyncio.run(s.handle_student("ಮತ್ತೊಮ್ಮೆ ನಿಧಾನವಾಗಿ ಹೇಳಿ", "kn"))
    assert t.action == "explain" and s.step["id"] == "intro", t.action
    assert "Key phrases" not in t.en and "Step 1 of 4" not in t.en and len(t.en) < 140, t.en
    assert s.step["tutor_kn"] in t.kn, t.kn
word_meaning_in_intro(); print("word meaning in intro OK")


# Romanized Kannada in AuTut's English is said by the Kannada voice ("Idu" was read "Ai-du").
def roman_kannada_spoken():
    from progress import load_lessons
    from english_tts import segments
    lessons = load_lessons("lessons")
    s = LessonSession(lessons[0], fake([]))
    vocab = s.spoken_vocab("ಇದು ಏನು ಎದು")
    low = {k.lower(): v for k, v in vocab.items()}
    assert low.get("idu") == "ಇದು" and low.get("enu") == "ಏನು" and low.get("eenu") == "ಏನು", vocab
    assert "mane" not in low and "kannada" not in low
    seg = segments('Not quite: you said "Edu", but the word here is "Idu". Ask ಇದು ಏನು? (idu eenu?), \'what is this?\'. ಏನು (eenu) is \'what\'.', vocab)
    kn = [x for lang, x in seg if lang == "kn"]
    assert "ಇದು" in kn and "ಎದು" in kn and not any("Idu" in x or "Edu" in x for lang, x in seg if lang == "en"), seg
    t = s.annotate(TutorTurn("ಇದು", "idu", "The word here is ಇದು (idu).", "x"))
    assert t.speak_en_kn and {k.lower(): v for k, v in t.speak_en_kn.items()}.get("idu") == "ಇದು"
    o = LessonSession(lessons[0], fake([])).opening()
    assert o.speak_en_kn == {}   # opening: English voice only, no Kannada words swapped in
roman_kannada_spoken(); print("roman kannada spoken OK")


# "Ask ಸ್ವಾಮಿ, ಇದು ಯಾವ ಊರು? (swaami, idu yaava uuru?)": the comma is inside the romanization (not a
# gloss to read in English), and the lone "Ask" gets a few more words so it isn't husky.
def short_english_pieces():
    from english_tts import segments
    seg = segments("Ask ಸ್ವಾಮಿ, ಇದು ಯಾವ ಊರು? (swaami, idu yaava uuru?), 'sir, which place is this?'.", {})
    assert seg[0] == ("en", "Please ask") and seg[1][0] == "kn", seg
    assert not any("idu" in x.lower() or "swami" in x.lower() for lang, x in seg if lang == "en"), seg
    assert ("en", "meaning my.") in segments("ನನ್ನ (nanna, my) ಪುಸ್ತಕ", {}), segments("ನನ್ನ (nanna, my) ಪುಸ್ತಕ", {})
    # A short word must not trail off ("our" -> "ou"): every line ends as a finished sentence,
    # and each clip gets a short silence after it so the last sound is never cut.
    from english_tts import finish_line, end_cleanly, TAIL_SECS
    assert finish_line("our") == "our." and finish_line("meaning their,") == "meaning their."
    assert finish_line("Is it?") == "Is it?" and finish_line("  ") == ""
    assert finish_line("Today: Grammar: going, will go, went") == "Today. Grammar. Going, will go, went."
    assert finish_line("Class at 10:30") == "Class at 10:30."
    import numpy as np
    w = end_cleanly(np.ones(1000, dtype=np.float32), 1000)
    assert len(w) == 1000 + int(TAIL_SECS * 1000) and w[500] == 1.0 and w[999] == 0.0 and not w[1000:].any()
short_english_pieces(); print("short english pieces OK")


def test_every_key_phrase_has_its_english_meaning():
    """Each key phrase (intro list + say-after-me) has an English meaning, so AuTut says it in
    English too; and a phrase longer than one word isn't glossed by just its first word."""
    from flow import _phrases
    bad = []
    for path in sorted(os.listdir("lessons")):
        L = json.load(open(os.path.join("lessons", path), encoding="utf-8"))
        roleplay = [st for st in L["steps"] if st["id"] != "goodbye"]
        for kn, en, _ in _phrases(L, roleplay):
            if not en or (len(kn.split()) > 1 and len(en.split()) == 1 and not en.endswith("?")):
                bad.append((path, kn, en))
    assert not bad, bad
    rep = {st["id"]: st for st in next(l for l in LS if l["id"] == "lesson_02d_week")["steps"]}
    assert rep["rep_today_day"]["phrase_en"] == "today is Monday"
    assert "(Friday)" in rep["rep_after_thursday"]["tutor_en"] and "(nine)" in rep["rep_after_eight"]["tutor_en"]
test_every_key_phrase_has_its_english_meaning(); print("key phrase english OK")


# "... the word here is ತಾರೀಖು (Taariikhu). Ask ಎಷ್ಟನೇ ತಾರೀಖು?": "Ask" after a sentence also gets filled out.
def short_english_after_sentence():
    from english_tts import segments
    seg = segments("Not quite: you said ತೀರ್ (Tiir), but the word here is ತಾರೀಖು (Taariikhu). Ask ಎಷ್ಟನೇ ತಾರೀಖು? (eshtanee taariikhu?), 'which date?'.", {})
    assert ("en", "Please ask") in seg, seg
    assert segments("Almost there. Say ನಮಸ್ಕಾರ (namaskaara).", {})[0] == ("en", "Almost there. Please say")
short_english_after_sentence(); print("short english after sentence OK")


# "Redo my answer": the spacebar let go too soon ("Naanu" only) took AuTut to the next phrase.
# Taking the answer back puts the lesson where it was and AuTut asks the same thing again.
async def redo_answer():
    from tutor import REDO
    L = _lesson("lesson_02e_learn_teach")
    s = _at(L, "rep_you_learn", fake([J("retry")] * 4))
    t1 = await s.handle_student("ನನ್ನ ಕನ್ನಡ ಕಲಿಯುತ್ತೇನೆ", "kn")      # a real try: "Nanna" for "Naanu"
    assert t1.action == "retry" and s.attempts == 1 and s.step["id"] == "rep_you_learn"
    before, hist = s.snapshot(), list(s.history)
    t2 = await s.handle_student("ನಾನು", "kn")                          # cut off: out of tries, moves on
    assert s.step["id"] != "rep_you_learn" and s.results.get("rep_you_learn") == "shown", (s.step["id"], s.results)
    s.restore(before)
    assert s.step["id"] == "rep_you_learn" and s.attempts == 1 and "rep_you_learn" not in s.results
    assert s.history == hist                                            # the LLM never sees the cut-off answer
    r = s.redo_turn(t1)
    assert r.kn.startswith(REDO[0] + PAUSE) and s.step["tutor_kn"] in r.kn and r.en.startswith(REDO[1]), r.kn
    assert r.student is None and r.passed is None and r.focus is not None
    t3 = await s.handle_student("ನಾನು ಕನ್ನಡ ಕಲಿಯುತ್ತೇನೆ", "kn")         # the whole answer now
    assert t3.passed and s.results["rep_you_learn"] == "passed" and s.step["id"] == "rep_who_teaches"
    # After a long turn (the lesson opening), just the step's question again, not the whole intro.
    s = LessonSession(L, fake([J("retry")] * 2))
    o = s.opening(); snap = s.snapshot()
    await s.handle_student("ಏನೋ", "kn"); s.restore(snap)
    r = s.redo_turn(o)
    assert r.kn.startswith(REDO[0] + PAUSE) and r.speech is None and len(r.kn) < len(o.kn), r.kn
    # The page: a Redo button (and the R key) that drops the old reply until the server says "redo".
    page = open("index.html", encoding="utf-8").read()
    for needed in ('id="redoBtn"', "function redoAnswer()", 'ws.send(JSON.stringify({ type: "redo" }))',
                   "canRedo = !!p.can_redo", "if (discarding) {"):
        assert needed in page, needed
    app = open("app.py", encoding="utf-8").read()
    assert 'data.get("type") == "redo"' in app and "session.restore(undo)" in app
asyncio.run(redo_answer()); print("redo answer OK")


# ---- Prototype: scenario curriculum (tracks, placement, Planner, review, phrase bank, errors, logs)
from tutor import ERROR_TAGS
from translit import transliterate
def romanisation_style():
    from translit import plain_roman, roman_view
    assert transliterate("ನಾನು ಚೆನ್ನಾಗಿದ್ದೀನಿ") == "Nānu chennāgiddīni"          # Kannada diacritics
    assert transliterate("ನಾನು", ascii_only=True) == "Nanu"                            # folded form for matching
    assert plain_roman("nānu dhanyavādagaḷu, ಚೆನ್ನಾಗಿದ್ದೀನಿ") == "naanu dhanyavaadagalu, ಚೆನ್ನಾಗಿದ್ದೀನಿ"  # script untouched
    assert roman_view("Say ನಾನು ಚೆನ್ನಾಗಿದ್ದೀನಿ (naanu chennaagiddiini), 'I am fine'.") == "Say nānu chennāgiddīni, 'I am fine'."
    assert roman_view("family near you (ಇವರು, ivaru)") == "family near you (ivaru)"
    assert roman_view("the word here is ಇವರು (ivaru, this person).") == "the word here is ivaru (this person)."
    from translit import _KN_RUN, _same_sound
    from tutor import _fold
    for l in LS_ALL:   # every "(roman)" after Kannada in the lessons is the diacritic spelling, and no Kannada in the roman views
        raw = json.dumps(l, ensure_ascii=False)
        for m in _KN_RUN.finditer(raw):
            p = re.match(r"\s*\(([^()]*)\)", raw[m.end():])
            head = p.group(1).split(",")[0].strip(" ?!.-") if p else ""
            want = transliterate(m.group(0).strip(" .,!?")).strip(" ?!.")
            if head and _same_sound(head, want):
                assert not re.search(r"aa|ii|uu|ee|oo", head) and _fold(head) == head or head.lower() in want.lower(), (l["id"], head, want)
        for st in l["steps"]:
            assert not has_kannada(roman_view(st["tutor_en"])) and not has_kannada(roman_view(st["hint_en"])), (l["id"], st["id"])
    t = LessonSession(LS[0], fake([])).opening().to_json()
    assert t["english_help_roman"] and not has_kannada(t["english_help_roman"]), t["english_help_roman"]
    page = open("index.html", encoding="utf-8").read()
    assert 'let pickedScript = "roman";' in page and 'recall(prefKey("script")) || "roman"' in page
    assert "function helpText(p)" in page and "helpText(p) || p.romanized" in page
romanisation_style(); print("romanisation style OK")


def schema_v2():
    from progress import lesson_summary
    from flow import TRACKS
    by = {l["id"]: l for l in LS_ALL}
    assert {track_of(l) for l in LS_ALL} >= {"placement", "basics", "classroom", "family", "shopping", "travel", "religious"}
    drafts = [l for l in LS_ALL if l.get("reviewed") is False]
    assert {l["id"] for l in drafts} >= {"classroom_l1_help", "classroom_l1_permission", "classroom_l2_instructions",
                                          "classroom_l2_classmate", "family_l1_morning", "family_l1_guests",
                                          "family_l2_kitchen", "family_l2_phone", "placement_check"}
    for l in LS_ALL:
        assert l.get("level") in (1, 2, 3) and track_of(l) in TRACKS, l["id"]
        for r in l.get("requires", []):
            assert r in by or r in TRACKS, (l["id"], r)
        for st in l["steps"]:
            for k in ("id", "tutor_kn", "tutor_en", "goal_en", "hint_kn", "hint_en"):
                assert st.get(k), (l["id"], st.get("id"), k)
            for v in st.get("variants", []):
                assert v["tutor_kn"] and v["expected_kn"] and v["hint_kn"] and v["hint_en"], (l["id"], st["id"])
                assert kannada_only(v["tutor_kn"]) == v["tutor_kn"], v["tutor_kn"]
    s = lesson_summary(by["classroom_l2_instructions"])
    assert s["track"] == "classroom" and s["level"] == 2 and s["reviewed"] is False and s["track_label"] == "Classroom"
    assert not has_kannada(s["summary_roman"]) and s["title_roman"]
schema_v2(); print("schema v2 OK")


async def phrase_bank_variants():
    from flow import pick_variants
    L = next(l for l in LS_ALL if l["id"] == "classroom_l2_instructions")
    seen = set()
    for seed in range(12):
        run = pick_variants(L, f"2026-11-30T0{seed % 10}:00:{seed:02d}")
        st = next(x for x in run["steps"] if x["id"] == "which_page")
        seen.add(st["tutor_kn"])
        assert run == pick_variants(L, f"2026-11-30T0{seed % 10}:00:{seed:02d}")   # same run, same pick
    assert len(seen) >= 2, seen
    # A whole run plays through with the picked variants (including the mastery copies).
    run = pick_variants(L, "seed-1")
    s = LessonSession(run, fake([J("advance")] * 40))
    s.opening()
    while not s.done:
        st = s.step
        await s.handle_student(st["expected_kn"][0], "kn")
    assert all(r == "first_try" for r in s.results.values()), s.results
asyncio.run(phrase_bank_variants()); print("phrase bank variants OK")


async def assessor_tags():
    L = next(l for l in LS_ALL if l["id"] == "lesson_01b_family")
    s = _at(L, "father_near", fake([J("retry")] * 5))
    await s.handle_student("ಇವರು ನನ್ನ ಅಣ್ಣ", "kn")          # brother for father: a wrong key word
    await s.handle_student("ಏನೋ ಗೊತ್ತಿಲ್ಲಪ್ಪ ನನಗೆ", "kn")    # something else entirely
    tags = [e["tag"] for e in s.errors]
    assert tags and tags[0] in ("wrong_word", "close", "off_target") and all(t in ERROR_TAGS for t in tags), s.errors
    assert all(e["step"] == "father_near" and e["expected"] for e in s.errors)
    snap = s.snapshot(); n = len(s.errors)
    await s.handle_student("ಬೇರೆ", "kn"); s.restore(snap)
    assert len(s.errors) == n                                 # "Redo my answer" takes the tag back too
    # A classroom answer that contains a "help" word is graded as an answer, not taken as a question.
    C = next(l for l in LS_ALL if l["id"] == "classroom_l1_help")
    s = _at(C, "not_understood", fake([]))
    t = await s.handle_student("ನನಗೆ ಅರ್ಥ ಆಗ್ಲಿಲ್ಲ", "kn")
    assert t.passed and s.results.get("not_understood") == "first_try", (t.action, t.en)
asyncio.run(assessor_tags()); print("assessor tags OK")


async def planner_review_placement():
    from datetime import datetime, timedelta, timezone
    from flow import with_review
    from planner import next_unit, review_items, update_review
    P = LS_ALL[0]
    basics = [l for l in LS_ALL if track_of(l) == "basics"]
    first_scn = next(l for l in LS_ALL if track_of(l) not in ("placement", "basics"))
    with tempfile.TemporaryDirectory() as d:
        store = ProgressStore(d, LS_ALL)
        assert store.next_lesson("Mia") == basics[0]["id"]                 # never the placement check itself
        # Placement check: all right first time -> basics skipped.
        store.start("Mia", P["id"])
        s = LessonSession(P, fake([]))
        s.opening()
        while not s.done:
            await s.handle_student(s.step["expected_kn"][0], "kn")
            store.update("Mia", P["id"], s)
        pl = store.learner("Mia")["placement"]
        assert pl["skip_basics"] and pl["right"] == pl["total"] == 8, pl
        assert store.next_lesson("Mia") == first_scn["id"], store.next_lesson("Mia")
        # A learner who misses most of it starts with the basics.
        store.start("Ola", P["id"])
        s = LessonSession(P, fake([J("retry")] * 20))
        s.opening()
        while not s.done:
            await s.handle_student("ಗೊತ್ತಿಲ್ಲ", "kn")
            store.update("Ola", P["id"], s)
        assert not store.learner("Ola")["placement"]["skip_basics"] and store.next_lesson("Ola") == basics[0]["id"]
        # Finish lesson 1 needing help on one step: that step comes back as a review in the next lesson.
        L1 = basics[0]
        store.start("Mia", L1["id"])
        s = LessonSession(L1, fake([J("retry")] * 10 + [J("advance")] * 40))
        s.opening()
        missed = None
        while not s.done:
            st = s.step
            if st.get("phase") == "roleplay" and missed is None and st.get("match") != "llm" and st["id"] != "goodbye":
                missed = st["id"]
                for _ in range(st.get("max_attempts", 3)):
                    await s.handle_student("ಏನೋ ಬೇರೆ ಮಾತು", "kn")
            else:
                await s.handle_student(st["expected_kn"][0] if st.get("expected_kn") else "ಸರಿ", "kn")
            store.update("Mia", L1["id"], s)
        card = store.cards("Mia")[L1["id"]]
        assert card["status"] == "completed" and card["errors"], card
        assert store.learner("Mia")["error_counts"], store.learner("Mia")
        items = review_items(LS_ALL, store.cards("Mia"), store.learner("Mia"), exclude=first_scn["id"])
        assert items and items[0][0] == L1["id"] and items[0][1]["id"] == missed, items
        nxt = first_scn
        store.start("Mia", nxt["id"])
        store.set_review_items("Mia", nxt["id"], [f"{lid}:{st['id']}" for lid, st in items])
        run = with_review(nxt, items)
        assert [x["phase"] for x in run["steps"]][-1] == "close" and run["steps"][-2]["phase"] == "review"
        assert store.cards("Mia")[nxt["id"]]["total"] == len(run["steps"])
        s = LessonSession(run, fake([J("advance")] * 60))
        s.opening()
        while not s.done:
            st = s.step
            await s.handle_student(st["expected_kn"][0] if st.get("expected_kn") else "ಸರಿ", "kn")
            store.update("Mia", nxt["id"], s)
        rv = store.learner("Mia")["reviews"][f"{L1['id']}:{missed}"]
        assert rv["box"] == 1 and rv["last_result"] == "first_try", rv
        # Reviewed right first time -> not due again for a day.
        assert not review_items(LS_ALL, store.cards("Mia"), store.learner("Mia"), exclude="x")
        later = datetime.now(timezone.utc) + timedelta(days=2)
        assert review_items(LS_ALL, store.cards("Mia"), store.learner("Mia"), exclude="x", now=later)
        boxes = {}
        update_review(boxes, "a:b", "first_try"); update_review(boxes, "a:b", "first_try")
        assert boxes["a:b"]["box"] == 2
        update_review(boxes, "a:b", "shown"); assert boxes["a:b"]["box"] == 1
        # Reset all also forgets the placement result and the reviews.
        store.reset_all("Mia")
        assert store.learner("Mia") == {"placement": None, "reviews": {}, "error_counts": {}}
asyncio.run(planner_review_placement()); print("planner, review and placement OK")


def session_logs():
    from session_log import SessionLog
    with tempfile.TemporaryDirectory() as d:
        log = SessionLog(d, "mia", "family_l1_morning")
        log.start(user="Mia", step=0)
        name = log.audio(b"RIFF....WAVE", "kn")
        log.turn(student="ಹೂಂ ಬೇಕು", lang="kn", typed=False, audio=name, step={"id": "coffee", "phase": "roleplay"},
                 turn_json={"teacher_kannada": "ಚೆನ್ನಾಗಿದೆ!", "english_help": "Well done!", "action": "advance",
                            "passed": True, "score": 1.0}, errors=[])
        log.end(step=1, done=False)
        lines = [json.loads(x) for x in open(log.path, encoding="utf-8")]
        assert [x["event"] for x in lines] == ["start", "turn", "end"] and lines[1]["audio"] == name
        assert os.path.exists(os.path.join(log.dir, name))
        off = SessionLog(d, "bo", "x", enabled=False); off.start(); assert not os.path.exists(off.path)
    app = open("app.py", encoding="utf-8").read()
    for needed in ("log.audio, msg[\"bytes\"]", "log.turn(", "lesson_for_run(user, lesson, card)", "LELA_LOG_SESSIONS"):
        assert needed in app, needed
session_logs(); print("session logs OK")


# A word-initial "ya" glide heard as "e" (ಯಾವ -> ಏವ) still counts; a different word does not.
def initial_glide():
    from tutor import match_score, FUZZY_PASS
    assert match_score("ಏವ ದಿನ ಪರೀಕ್ಷೆ", ["ಯಾವ ದಿನ ಪರೀಕ್ಷೆ"], "contains") >= FUZZY_PASS
    assert match_score("ಏಕೆ ಲೇಟು", ["ಯಾಕೆ ಲೇಟು"], "contains") >= FUZZY_PASS
    assert match_score("ಅವ ದಿನ ಪರೀಕ್ಷೆ", ["ಯಾವ ದಿನ ಪರೀಕ್ಷೆ"], "contains") < FUZZY_PASS
initial_glide(); print("initial glide OK")
