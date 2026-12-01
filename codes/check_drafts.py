"""Back-translation check for draft lessons (those with "reviewed": false), before a native speaker sees them.

Every Kannada line a draft lesson speaks or accepts (tutor_kn, each expected_kn, each phrase-bank
variant) is translated Kannada -> English with Sarvam translate and written next to the English
the lesson says it means. A reviewer then reads draft_check.md and checks the rows that look off.
This does not replace the reviewer; it only points them at the likely problems first.

  SARVAM_API_KEY=... python3 check_drafts.py            # all drafts -> draft_check.md
  python3 check_drafts.py --lesson family_l2_phone       # one lesson
  python3 check_drafts.py --dry-run                      # list what would be checked, no API calls

Needs only httpx (already a LeLa dependency). Translations are cached in draft_check_cache.json,
so each line is paid for once.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from progress import load_lessons

URL = "https://api.sarvam.ai/translate"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def lines_of(lesson: dict) -> list[tuple[str, str, str]]:
    """[(where, Kannada, what it should mean)] for one lesson file's own steps (not the built flow)."""
    out = []
    path = os.path.join(BASE_DIR, "lessons")
    raw = None
    for name in os.listdir(path):
        if name.endswith(".json"):
            with open(os.path.join(path, name), encoding="utf-8") as f:
                d = json.load(f)
            if d.get("id") == lesson["id"]:
                raw = d
    for st in (raw or lesson)["steps"]:
        for i, v in enumerate([st] + st.get("variants", [])):
            tag = st["id"] + (f" (variant {i})" if i else "")
            out.append((f"{tag} · AuTut says", v["tutor_kn"], v["tutor_en"]))
            for kn in v.get("expected_kn", []):
                out.append((f"{tag} · accepted answer", kn, v.get("goal_en", "")))
    return out


def translate(text: str, key: str, cache: dict) -> str:
    if text in cache:
        return cache[text]
    import httpx
    r = httpx.post(URL, headers={"api-subscription-key": key}, timeout=30, json={
        "input": text, "source_language_code": "kn-IN", "target_language_code": "en-IN",
        "model": os.getenv("LELA_SARVAM_TRANSLATE_MODEL", "sarvam-translate:v1")})
    r.raise_for_status()
    cache[text] = r.json()["translated_text"]
    return cache[text]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lesson", help="only this lesson id")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default=os.path.join(BASE_DIR, "draft_check.md"))
    args = ap.parse_args()
    drafts = [l for l in load_lessons(os.path.join(BASE_DIR, "lessons"))
              if l.get("reviewed") is False and (not args.lesson or l["id"] == args.lesson)]
    if not drafts:
        print("No draft lessons found.")
        return 1
    key = os.getenv("SARVAM_API_KEY", "")
    if not key and not args.dry_run:
        print("Set SARVAM_API_KEY (or use --dry-run).")
        return 2
    cache_path = os.path.join(BASE_DIR, "draft_check_cache.json")
    cache = json.load(open(cache_path, encoding="utf-8")) if os.path.exists(cache_path) else {}
    md = ["# Draft lessons: back-translation check", "",
          "Kannada -> English by Sarvam translate, next to what the lesson says it means. "
          "Check the rows where the two disagree first.", ""]
    for l in drafts:
        md += [f"## {l['num']} · {l['title']} ({l['id']})", "", "| Where | Kannada | Back-translation | Lesson says |",
               "| --- | --- | --- | --- |"]
        for where, kn, en in lines_of(l):
            back = "(dry run)" if args.dry_run else translate(kn, key, cache)
            md.append(f"| {where} | {kn} | {back} | {en} |".replace("\n", " "))
        md.append("")
        print(f"{l['id']}: {len(lines_of(l))} lines")
    if not args.dry_run:
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False, indent=1)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
