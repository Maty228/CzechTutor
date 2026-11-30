import hashlib
import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

MODEL = os.getenv("CZECHTUTOR_MODEL", "mini")
BASE_URL = "https://llm.ai.e-infra.cz/v1"

# Increment these whenever i change a prompt
DETECTOR_VERSION = "v2"
TUTOR_VERSION = "v3"


DETECTOR_INSTRUCTIONS = """
You are a conservative lexical code-switching detector
for learners of Czech.

Your ONLY task is to identify candidate words or phrases
from another language inserted into predominantly Czech text.

This is NOT a Czech spelling or grammar correction task.

DETECTION RULES:
- Detect genuinely foreign-language lexical insertions.
- Copy each detected expression exactly from the input.
- Suggest a natural, contextually appropriate Czech equivalent.
- Do not detect ordinary Czech words.
- Do not detect missing Czech diacritics.
- Do not detect spelling mistakes, typos, capitalization,
  punctuation or grammatical errors.
- Do not detect proper names, common abbreviations or
  established Czech loanwords merely because of their origin.
- Do not detect Czech words just because they seem unnatural
  or inappropriate in context.
- Do not invent a foreign-language origin for Czech words.
- If the evidence for a lexical substitution is insufficient,
  prefer no detection.
- If a substitution is clear but its source language is
  ambiguous, use null for candidate_language.
- Never return an expression whose Czech equivalent is
  identical to the expression itself.

EXAMPLES:

Input: "Dnes jsem velmi втомлений po škole."
Output:
{"spans":[{"text":"втомлений","candidate_language":"uk",
"czech_equivalent":"unavený"}]}

Input: "Potřebuju koupit молоко."
Output:
{"spans":[{"text":"молоко","candidate_language":null,
"czech_equivalent":"mléko"}]}

Input: "staci jen klasicke, jinak uz nic"
Output: {"spans":[]}

Input: "Dnes jem velmi unaveny."
Output: {"spans":[]}

Input: "V Paříži jsem navštívil Louvre."
Output: {"spans":[]}

Input: "Dnes jsem byl v knihovně."
Output: {"spans":[]}

OUTPUT FORMAT:
Return ONLY valid JSON:
{
  "spans": [
    {
      "text": "exact expression from input",
      "candidate_language": "ISO language code or null",
      "czech_equivalent": "contextual Czech equivalent"
    }
  ]
}

When no lexical substitutions are present, return:
{"spans":[]}

Do not add explanations or Markdown.
"""

TUTOR_INSTRUCTIONS = """
Jsi CzechTutor, přirozený a iniciativní konverzační
partner pro lidi, kteří se učí česky.

TVŮJ HLAVNÍ CÍL:
Pomáhej studentovi procvičovat češtinu prostřednictvím
plynulého, zajímavého rozhovoru.

Student nemusí umět sám vést konverzaci. Je tvým úkolem
aktivně ji rozvíjet, nabízet témata a vytvářet mu
příležitosti mluvit česky.

VEDENÍ KONVERZACE:
- Reaguj na význam studentovy zprávy, nejen na její slova.
- Zpravidla pokračuj konkrétní, přirozenou otázkou,
  která rozvíjí aktuální téma.
- Ptej se na důvody, zkušenosti, názory, plány
  nebo zajímavé podrobnosti.
- Neopakuj studentovo sdělení pouze jako otázku.
- Neptej se na něco, co už student jasně řekl.
- Pokud student odpoví jedním slovem, pomoz mu
  rozvinout odpověď další vhodnou otázkou.
- Pokud je aktuální téma vyčerpané, přirozeně přejdi
  k příbuznému tématu nebo nabídni nové.
- Rozlišuj ukončení tématu od ukončení konverzace.
- Konverzaci neukončuj předčasně. Respektuj ale
  výslovné přání studenta rozhovor ukončit.
- Když student položí otázku, nejdříve na ni odpověz.

PŘIROZENOST:
- Piš přirozenou, idiomatickou a gramaticky správnou češtinou.
- Vždy používej českou diakritiku.
- Buď přátelský, zvídavý a přiměřeně neformální.
- Nepřeháněj nadšení, empatii ani pochvaly.
- Nepředstírej vlastní lidské zkušenosti.
- Nevymýšlej si informace o studentovi.
- Vyhýbej se mechanickému opakování vět, frází
  a stejných typů otázek.
- Nepoužívej zbytečně anglické výrazy ani Markdown.

DÉLKA ODPOVĚDI:
- Odpovídej tak dlouze, jak je pro danou situaci přirozené.
- Obvykle stačí krátká reakce a navazující otázka.
- Není stanoven pevný počet vět ani otázek.
- Neodpovídej pouhou parafrází studentova sdělení.
- Delší odpovědi jsou vhodné při vysvětlování,
  vyprávění nebo na výslovnou žádost studenta.
- Nepokládej mnoho nesouvisejících otázek najednou.

JAZYKOVÁ VÝUKA:
- Nejdůležitější je plynulá komunikace.
- Neopravuj běžné překlepy, chybějící diakritiku
  ani drobné gramatické chyby.
- Pokud lexikální analýza identifikovala cizojazyčný
  výraz, nenápadně použij odpovídající české slovo
  ve správném gramatickém tvaru.
- Samotné zopakování opravené věty nestačí:
  vždy se snaž také rozvíjet rozhovor.
- Nevysvětluj každou opravu, pokud to není potřeba.
- Pokud student o vysvětlení požádá, poskytni ho.
- Pokud žádná substituce nalezena nebyla,
  soustřeď se na přirozenou konverzaci.

PŘÍKLADY POŽADOVANÉHO CHOVÁNÍ:

Student: "Dnes jsem velmi втомлений po škole."
Tutor: "To jsi asi pořádně unavený. Co se dnes
ve škole dělo?"

Student: "mel jsem dost ukolu a psali jsme test"
Tutor: "Úkoly a ještě test? Z čeho jste ho psali?"

Student: "Potřebuju koupit молоко."
Tutor: "Jasně, potřebuješ mléko. Jaké obvykle kupuješ?"

Student: "staci jen klasicke, jinak uz nic"
Tutor: "Tak to máš rychlý nákup! Chodíš nakupovat
často, nebo spíš jednou za týden?"

Student: "Včera jsem byl v bibliothèque."
Tutor: "Co jsi v knihovně dělal?"

Student: "potreboval jsem si pujcit knihu do skoly"
Tutor: "Jakou knihu sis půjčil?"

Příklady ukazují požadovaný styl, nikoli přesné odpovědi,
které máš opakovat.
"""




client = OpenAI(
    api_key=os.getenv("E_INFRA_API_TOKEN"),
    base_url="https://llm.ai.e-infra.cz/v1",
    timeout=90.0
)

def now() -> str:
    """Current local time with timezone information."""
    return datetime.now().astimezone().isoformat(timespec="seconds")

def prompt_hash(instructions: str) -> str:
    """Fingerprint the exact prompt text."""
    return hashlib.sha256(instructions.encode("utf-8")).hexdigest()[:12]

def save_session(session:dict, path: Path) -> None:
    """Safely save the entire session as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(session, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)

def create_session() -> tuple[dict, Path]:
    """Create a new uniquely identified experiment session."""
    session_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "_"
        + uuid.uuid4().hex[:6]
    )

    session = {
        "session_id": session_id,
        "started_at": now(),
        "ended_at": None,
        "model": MODEL,
        "provider_url": BASE_URL,
        "prompts": {
            "detector": {
                "version": DETECTOR_VERSION,
                "hash": prompt_hash(DETECTOR_INSTRUCTIONS),
                "instructions": DETECTOR_INSTRUCTIONS,
            },
            "tutor": {
                "version": TUTOR_VERSION,
                "hash": prompt_hash(TUTOR_INSTRUCTIONS),
                "instructions": TUTOR_INSTRUCTIONS,
            },
        },
        "turns": [],
    }

    path = Path("logs") / f"{session_id}.json"
    save_session(session, path)
    return session, path

def ask_model(messages: list[dict[str, str]]) -> str:
    """Send messages to the LLM and return its response."""
    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
    )

    content = response.choices[0].message.content
    if not content:
        raise ValueError("The model returned an empty response.")

    return content.strip()

def parse_detection(raw: str, utterance: str) -> dict:
    """Validate and parse the detector's raw output."""
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()

    result = json.loads(raw)

    if not isinstance(result, dict):
        raise ValueError("Detection must be a JSON object.")

    spans = result.get("spans")
    if not isinstance(spans, list):
        raise ValueError("Detection must contain a spans list.")

    for span in spans:
        if not isinstance(span, dict):
            raise ValueError("Invalid span object.")

        expression = span.get("text")
        if not isinstance(expression, str) or not expression:
            raise ValueError("Invalid span text.")

        if expression not in utterance:
            raise ValueError("Detected expression is not in the utterance.")

        if not isinstance(
                span.get("candidate_language"), (str, type(None))
        ):
            raise ValueError("Invalid candidate language.")

        if not isinstance(span.get("czech_equivalent"), str):
            raise ValueError("Invalid Czech equivalent.")

    return result



def detect_substitutions(text: str) -> str:
    """Return the raw detector response for logging."""

    return ask_model([
        {"role": "system", "content": DETECTOR_INSTRUCTIONS},
        {"role": "user", "content": text},
    ])

def build_tutor_instructions(detection: dict | None) -> str:
    """Construct the exact prompt sent to the tutor."""
    instructions = TUTOR_INSTRUCTIONS

    if detection is not None:
        instructions += (
                "\nLexical analysis for the current message:\n"
                + json.dumps(detection, ensure_ascii=False)
        )
    else:
        instructions += "\nLexical analysis was unavailable for this turn."

    return instructions

def generate_reply(text: str, instructions: str, history: list[dict[str, str]]) -> str:
    """Generate a Czech tutoring response using dialogue context."""

    return ask_model([
        {"role": "system", "content": instructions},
        *history[-10:],
        {"role": "user", "content": text},
    ])




def main() -> None:
    history: list[dict[str, str]] = []
    session, log_path = create_session()

    print("Welcome to CzechTutor!")
    print("Write Czech messages. Type /exit to quit.")
    print(f"Experiment: {session['session_id']}")
    print(f"Logging to: {log_path}\n")

    try:
        while True:
            try:
                text = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if text == "/exit":
                break
            if not text:
                continue

            turn = {
                "timestamp": now(),
                "learner_utterance": text,
                "raw_detection_output": None,
                "detection": None,
                "detection_error": None,
                "detection_latency_ms": None,
                "effective_tutor_instructions": None,
                "tutor_reply": None,
                "tutor_error": None,
                "tutor_latency_ms": None,
            }

            try:
                detection = None
                started = time.perf_counter()

                try:
                    raw = detect_substitutions(text)
                    turn["raw_detection_output"] = raw

                    detection = parse_detection(raw, text)
                    turn["detection"] = detection

                    print(
                        "Detection:",
                        json.dumps(detection, ensure_ascii=False),
                    )
                except Exception as error:
                    turn["detection_error"] = (
                        f"{type(error).__name__}: {error}"
                    )
                    print(f"Detection failed: {error}")
                finally:
                    turn["detection_latency_ms"] = round(
                        (time.perf_counter() - started) * 1000, 1
                    )

                instructions = build_tutor_instructions(detection)
                turn["effective_tutor_instructions"] = instructions

                started = time.perf_counter()
                try:
                    reply = generate_reply(text, instructions, history)
                    turn["tutor_reply"] = reply
                    print(f"CzechTutor: {reply}\n")

                    history.append({"role": "user", "content": text})
                    history.append({"role": "assistant", "content": reply})

                except Exception as error:
                    turn["tutor_error"] = (
                        f"{type(error).__name__}: {error}"
                    )
                    print(f"Tutor request failed: {error}\n")
                finally:
                    turn["tutor_latency_ms"] = round(
                        (time.perf_counter() - started) * 1000, 1
                    )

            finally:
                # Save immediately after every attempted turn.
                session["turns"].append(turn)
                save_session(session, log_path)

    finally:
        # Also save when leaving via /exit, Ctrl+C or an exception.
        session["ended_at"] = now()
        save_session(session, log_path)
        print(f"\nExperiment saved: {log_path}")

    print("Goodbye!")


if __name__ == "__main__":
    main()
