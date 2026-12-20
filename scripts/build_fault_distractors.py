"""Build extra fault codes for the fault-code scale test: data/fault_distractors.jsonl.

Why this exists: the product scale test (build_distractors.py) grew the product
families, where vector search was already right, and left the fault codes alone. The
one exact code vector search missed was fault F-021, which it confused with other
"Code F-0xx on VF series drives" passages. This script grows the four fault-code
families so that hypothesis is tested where it applies.

It was written after the earlier results were known, so it is a targeted stress test,
and the README reports it as one.

Rules, enforced below and in tests/test_data.py:

* only fault codes are added, in the same wording as data/corpus.jsonl;
* every new code number is unused: no new entry shares a code with an existing one;
* no new entry may be a right answer to a test question. A fault that described
  overvoltage while slowing down would answer t43, one about gas in the pump head would
  answer t32, and so on, so every entry containing a banned term (BANNED, below) is
  dropped. The list was written from the 50 test questions, before generating.

The output order is a fixed random shuffle.

Run:  python scripts/build_fault_distractors.py
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "fault_distractors.jsonl"

# Terms that would make a fault passage a plausible answer to one of the 50 test
# questions (question id in the comment), or that name a product or release.
BANNED = [
    "decelerat", "overvoltage", "regenerat", "braking", "brake", "slow", "ramp", "dc bus",  # t43, t05
    "gas", "bubble", "vapour", "degass", "prim", "suction",                                 # t32, t26
    "pulsation", "hammer", "knock", "bang",                                                 # t39
    "ground", "earth", "stray", "noise", "unstable", "fluctuat", "jump", "plastic",          # t29
    "elbow", "straight", "profile", "upstream", "swirl",                                    # t48
    "filter", "cartridge", "clog", "strainer", "differential",                              # t36
    "zero", "offset", "drift", "atmospher",                                                 # t38
    "battery", "coin cell", "cr2032",                                                       # t23
    "dv/dt", "cable length", "reflection",                                                  # t24
    "password", "login", "access code",                                                     # t34
    "mqtt", "memory leak",                                                                  # t49
    "firmware", "release", "version",                                                       # t10, t42, t46
    "shield", "io-link", "iodd",                                                            # t44, t17
    "vibrat", "alignment", "shak",                                                          # t41
    "dry", "empty", "without liquid",                                                       # t28
    "cavitation", "npsh", "rattl",                                                          # t25
    "freez", "frost", "ice",                                                                # t33
    "touch", "thermowell",                                                                  # t46, t19
    "expansion module",                                                                     # t14
    "clamp-on",                                                                             # t13
]
# A product code such as HX-65S or PT-040-A anywhere in the text.
PRODUCT_CODE = re.compile(r"\b(?:HX|DM|BV|PT|TS|VF|FM|HC|HP|FE|FH|SK|CB)-[A-Z0-9]")

CONDITIONS = [
    ("{C} not detected",
     "The {device} could not find the {c} during its power-up self-test.",
     "Check that the {c} is seated and its connector is locked, then switch the {device} off and on again."),
    ("{C} communication lost",
     "The main board stopped receiving data from the {c} for longer than 500 ms.",
     "Reseat the ribbon cable between the main board and the {c}; replace the {c} if the fault returns."),
    ("{C} overtemperature",
     "The temperature measured at the {c} exceeded its limit.",
     "Check the room temperature and the airflow around the {c}, and reduce the load until it cools."),
    ("{C} short circuit",
     "A short circuit was detected in the {c} circuit.",
     "Disconnect the wiring to the {c} and measure it for a short before restarting."),
    ("{C} signal out of range",
     "The value reported by the {c} is outside its valid range.",
     "Check the wiring and the configured range of the {c}."),
    ("{C} self-test failed",
     "The {c} failed its internal self-test.",
     "Switch the {device} off and on again; if the fault persists, replace the {c}."),
    ("{C} configuration mismatch",
     "The settings stored for the {c} do not match the hardware fitted.",
     "Reapply the settings of the {c} or restore factory settings for that group."),
    ("{C} supply fault",
     "The supply voltage of the {c} is outside its tolerance.",
     "Measure the auxiliary supply at the {c} terminals and check the internal fuse."),
]

FAMILIES = [
    {
        "family": "VF series drives",
        "device": "drive",
        "codes": [f"F-{n:03d}" for n in range(10, 200)],
        "parts": [
            "current sensor on phase U", "current sensor on phase V", "current sensor on phase W",
            "IGBT gate driver", "precharge relay", "control board", "keypad link",
            "option card in slot A", "option card in slot B", "motor PTC input",
            "digital input DI1", "digital input DI2", "digital input DI3", "digital input DI4",
            "relay output RO1", "relay output RO2", "analogue output AO1", "analogue input AI2",
            "parameter memory chip", "clock oscillator", "pump cascade link", "speed reference input",
        ],
    },
    {
        "family": "HC series controllers",
        "device": "controller",
        "codes": [f"E-{n}" for start in (1000, 2000, 3000, 4000, 5000) for n in range(start, start + 40)],
        "parts": [
            "backplane bus", "Ethernet port 1", "Ethernet port 2", "RS-485 port", "USB port",
            "SD card slot", "CPU temperature sensor", "flash memory", "RAM test circuit",
            "digital input group 1", "digital input group 2", "analogue input channel 1",
            "analogue input channel 2", "analogue output channel 1", "24 V field supply monitor",
            "web server", "OPC UA server", "licence store", "run/stop switch", "status LED driver",
        ],
    },
    {
        "family": "DM series metering pumps",
        "device": "pump",
        "codes": [f"A-{n:02d}" for n in range(9, 100)],
        "parts": [
            "stroke length sensor", "solenoid driver", "motor speed sensor", "level input",
            "pulse input", "4–20 mA input", "relay output", "display board", "keypad",
            "flow monitor input", "leak sensor", "batch timer",
        ],
    },
    {
        "family": "FM series flow meters",
        "device": "meter",
        "codes": [f"W-{n}" for n in range(207, 300)],
        "parts": [
            "coil driver", "electrode A", "electrode B", "reference electrode", "pulse output",
            "current output", "status output", "service port", "totaliser memory", "display",
            "temperature sensor in the sensor head", "transmitter board",
        ],
    },
]


def is_banned(text: str) -> bool:
    lowered = text.lower()
    return any(term in lowered for term in BANNED) or bool(PRODUCT_CODE.search(text))


def build() -> list[dict]:
    base = [json.loads(line) for line in (ROOT / "data" / "corpus.jsonl").open(encoding="utf-8") if line.strip()]
    used_codes = {record["id"].split(":", 1)[1] for record in base if record["kind"] == "fault"}
    used_titles = {record["title"].split(": ", 1)[1].lower() for record in base if record["kind"] == "fault"}

    entries: list[dict] = []
    rng = random.Random(11)
    for spec in FAMILIES:
        combos = [(part, condition) for part in spec["parts"] for condition in CONDITIONS]
        rng.shuffle(combos)
        free_codes = [code for code in spec["codes"] if code not in used_codes]
        family_entries = []
        for part, (title_t, cause_t, remedy_t) in combos:
            title = title_t.format(C=part[0].upper() + part[1:])
            cause = cause_t.format(c=part, device=spec["device"])
            remedy = remedy_t.format(c=part, device=spec["device"])
            if is_banned(f"{title} {cause} {remedy}") or title.lower() in used_titles:
                continue
            family_entries.append((title, cause, remedy))
        for code, (title, cause, remedy) in zip(free_codes, family_entries):
            entries.append({
                "id": f"err:{code}",
                "kind": "fault",
                "title": f"{code}: {title}",
                "text": f"Code {code} on {spec['family']}. {cause} Remedy: {remedy}",
            })

    ids = [entry["id"] for entry in entries]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate fault ids")
    rng.shuffle(entries)
    return entries


def main() -> None:
    entries = build()
    with OUT.open("w", encoding="utf-8", newline="\n") as handle:
        for entry in entries:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    counts: dict[str, int] = {}
    for entry in entries:
        family = entry["text"].split(" on ", 1)[1].split(".", 1)[0]
        counts[family] = counts.get(family, 0) + 1
    print(f"wrote {len(entries)} extra fault codes to {OUT.name}: {counts}")


if __name__ == "__main__":
    main()
