"""Build extra catalogue entries for the scale test: data/distractors.jsonl.

The scale test asks one thing: what happens to each retriever when the same 50 frozen
questions are asked against a much larger catalogue. This script grows the catalogue
the way a real one grows: more sizes, more materials and sister series in the product
families that already exist. Wording follows scripts/build_corpus.py, so the new
entries are true look-alikes of the original ones.

Rules, enforced below and in tests/test_data.py:

* only catalogue entries are added; no articles, fault codes, release notes or contacts;
* no new entry reuses an existing passage ID;
* no new entry may be a second right answer to a test question. Two questions ask for a
  product by its properties, so those combinations are left out: a stainless ball valve
  with a pneumatic actuator in DN50 (t50), and a seal kit other than SK-HX100-K that
  claims resistance to amines or solvents (t45).

The output order is a fixed random shuffle, so "the first N entries" is a random sample.

Run:  python scripts/build_distractors.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "distractors.jsonl"


def passage(code: str, title: str, text: str) -> dict:
    return {"id": f"prod:{code}", "kind": "product", "title": f"{code} {title}", "text": " ".join(text.split())}


def pumps() -> list[dict]:
    flow = {20: 4, 25: 6, 32: 10, 40: 15, 50: 24, 65: 38, 80: 60, 100: 95, 125: 150, 150: 220, 200: 380, 250: 600}
    head = {20: 18, 25: 22, 32: 27, 40: 32, 50: 38, 65: 45, 80: 52, 100: 60, 125: 66, 150: 72, 200: 80, 250: 88}
    power = {20: 0.55, 25: 0.75, 32: 1.5, 40: 2.2, 50: 4, 65: 5.5, 80: 11, 100: 18.5, 125: 30, 150: 45, 200: 75, 250: 110}
    series = [  # prefix, title, head factor, flow factor
        ("HX", "end-suction centrifugal pump", 1.0, 1.0),
        ("HXM", "multistage centrifugal pump", 3.2, 0.6),
        ("HXV", "vertical inline centrifugal pump", 0.9, 1.0),
        ("HXL", "low-NPSH centrifugal pump", 0.8, 0.9),
        ("HXS", "self-priming centrifugal pump", 0.7, 0.8),
    ]
    materials = [
        ("C", "a cast iron casing with a bronze impeller",
         "clean water, heating and chilled-water circuits and water-glycol mixtures", 120),
        ("S", "a 316L stainless steel casing and impeller",
         "food and beverage transfer, demineralised water and mild chemicals", 110),
        ("P", "a PVDF-lined casing with a PVDF impeller",
         "acids, caustics and other aggressive liquids", 90),
        ("B", "a bronze casing and impeller", "seawater, brine and bilge duties", 90),
        ("D", "a duplex stainless steel casing and impeller",
         "seawater, chloride-bearing process water and brackish cooling water", 130),
        ("T", "a titanium casing and impeller", "wet chlorine, hypochlorite and hot brine", 100),
    ]
    out = []
    for prefix, title, head_factor, flow_factor in series:
        for size in flow:
            for letter, build, duty, tmax in materials:
                code = f"{prefix}-{size}{letter}"
                out.append(passage(
                    code, title,
                    f"The {code} delivers up to {round(flow[size] * flow_factor)} m³/h at a maximum head "
                    f"of {round(head[size] * head_factor)} m and is driven by a {power[size]} kW motor. It has "
                    f"{build} and DN{size} flanged connections. Intended for {duty} at liquid "
                    f"temperatures up to {tmax} °C. A mechanical shaft seal is fitted as standard; "
                    f"spare seal kits are listed under SK-{prefix}{size}.",
                ))
    return out


def metering_pumps() -> list[dict]:
    series = [
        ("DM", "diaphragm metering pump", "manual stroke adjustment, an external pulse input or a 4–20 mA signal", "100:1"),
        ("DMM", "motor-driven diaphragm metering pump", "a variable-speed motor, an external pulse input or a 4–20 mA signal", "800:1"),
        ("DMH", "hydraulic diaphragm metering pump", "manual stroke adjustment or a 4–20 mA stroke positioner", "10:1"),
    ]
    heads = [
        ("P", "polypropylene with EPDM seals", "sodium hypochlorite, coagulants and general water-treatment chemicals"),
        ("T", "PTFE with ceramic check balls", "concentrated acids and solvents"),
        ("S", "316L stainless steel with PTFE seals", "polymers, alcohols and hot liquids"),
        ("V", "PVDF with FKM seals", "sulphuric acid, ferric chloride and peracetic acid"),
    ]
    out = []
    for prefix, title, control, turndown in series:
        for capacity in (1, 2, 4, 8, 12, 20, 30, 50, 80, 120):
            for pressure in (4, 7, 10, 16, 25):
                for letter, head, duty in heads:
                    code = f"{prefix}-{capacity:03d}-{pressure}{letter}"
                    out.append(passage(
                        code, title,
                        f"The {code} doses up to {capacity} L/h against a back pressure of up to "
                        f"{pressure} bar. The liquid end is {head}, suitable for {duty}. Output is set by "
                        f"{control}, with a turndown of {turndown}. Supply 100–240 V AC.",
                    ))
    return out


def ball_valves() -> list[dict]:
    kv = {8: 5, 10: 8, 15: 16, 20: 28, 25: 43, 32: 70, 40: 110, 50: 190, 65: 320, 80: 480, 100: 780, 125: 1250, 150: 1850}
    bodies = [
        ("BV", "316 stainless steel", "PTFE", "-20 to 180"),
        ("BB", "nickel-plated brass", "PTFE", "-10 to 120"),
        ("BC", "carbon steel", "reinforced PTFE", "-20 to 200"),
        ("BP", "PVC-U", "EPDM-backed PTFE", "0 to 60"),
    ]
    actuation = [
        ("M", "operated by a manual lever with a lockable handle"),
        ("P", "fitted with a double-acting pneumatic actuator that needs a 5.5–8 bar air supply"),
        ("E", "fitted with a 24 V DC electric actuator with open and closed position feedback"),
        ("S", "fitted with a spring-return pneumatic actuator that closes on loss of air"),
        ("G", "operated by a manual gearbox with a handwheel"),
    ]
    out = []
    for prefix, body, seats, temperature in bodies:
        for dn, coefficient in kv.items():
            rating = "PN16" if dn > 50 or prefix == "BP" else "PN40"
            for letter, how in actuation:
                # A second stainless, air-actuated DN50 valve would be a valid answer to t50.
                if prefix == "BV" and dn == 50 and letter in ("P", "S"):
                    continue
                code = f"{prefix}-{dn}{letter}"
                out.append(passage(
                    code, "full-bore ball valve",
                    f"The {code} is a two-piece full-bore ball valve in {body} with {seats} seats, "
                    f"size DN{dn}, rated {rating}. It is {how}. Flow coefficient Kv {coefficient} m³/h. "
                    f"Media temperature {temperature} °C.",
                ))
    return out


def pressure_transmitters() -> list[dict]:
    series = [
        ("PT", "pressure transmitter", "gauge pressure"),
        ("PA", "absolute pressure transmitter", "absolute pressure"),
        ("PF", "flush-diaphragm pressure transmitter", "gauge pressure in viscous or crystallising media"),
    ]
    outputs = [
        ("A", "a 4–20 mA two-wire output", 0.5),
        ("V", "a 0–10 V three-wire output", 0.5),
        ("L", "IO-Link plus one switching output", 0.25),
        ("R", "a 0.5–4.5 V ratiometric output", 1.0),
        ("M", "a Modbus RTU interface", 0.25),
    ]
    out = []
    for prefix, title, what in series:
        for bar in (1, 2, 4, 6, 10, 16, 25, 40, 60, 100, 160, 250, 400, 600):
            cell = "a ceramic measuring cell" if bar <= 16 else "a stainless steel thin-film cell"
            thread = "G1/2" if bar <= 16 else "G1/4"
            for letter, signal, accuracy in outputs:
                code = f"{prefix}-{bar:03d}-{letter}"
                out.append(passage(
                    code, title,
                    f"The {code} measures {what} from 0 to {bar} bar and provides {signal}. Accuracy is "
                    f"±{accuracy}% of full scale. It uses {cell} and a {thread} process connection, with "
                    f"an M12 electrical connector and IP67 protection.",
                ))
    return out


def temperature_sensors() -> list[dict]:
    series = [
        ("TS", "temperature sensor", "an insertion temperature sensor", "a G1/2 compression fitting"),
        ("TW", "temperature sensor with thermowell", "a temperature sensor with a welded thermowell", "a G3/4 thermowell thread"),
        ("TM", "mineral-insulated temperature probe", "a bendable mineral-insulated temperature probe", "a sliding compression gland"),
    ]
    elements = [
        ("P1", "a Pt100 class A element with a 3-wire connection", "-50 to 400", "316L stainless steel"),
        ("P10", "a Pt1000 class A element with a 2-wire connection", "-50 to 300", "316L stainless steel"),
        ("K", "an ungrounded type K thermocouple", "0 to 1100", "Inconel 600"),
        ("J", "an ungrounded type J thermocouple", "0 to 700", "316L stainless steel"),
        ("N", "an ungrounded type N thermocouple", "0 to 1200", "Nicrobell"),
        ("T", "a grounded type T thermocouple", "-200 to 350", "316L stainless steel"),
    ]
    out = []
    for prefix, title, what, fitting in series:
        for code_part, element, span, sheath in elements:
            for length in (30, 50, 75, 100, 160, 250, 400, 600):
                code = f"{prefix}-{code_part}-{length}"
                out.append(passage(
                    code, title,
                    f"The {code} is {what} with {element} and an insertion length of {length} mm. "
                    f"Measuring range {span} °C. The 6 mm sheath is made of {sheath}. Supplied with "
                    f"{fitting} and an M12 connector.",
                ))
    return out


def drives() -> list[dict]:
    series = [
        ("VF", "variable frequency drive", "a variable frequency drive"),
        ("VP", "pump and fan drive", "a variable frequency drive for pump and fan loads"),
        ("VH", "heavy-duty drive", "a heavy-duty variable frequency drive with 150% overload for 60 s"),
    ]
    powers = [("0K37", 0.37), ("0K75", 0.75), ("1K5", 1.5), ("2K2", 2.2), ("4K0", 4), ("5K5", 5.5), ("7K5", 7.5),
              ("11K", 11), ("15K", 15), ("22K", 22), ("30K", 30), ("45K", 45), ("75K", 75)]
    supplies = [  # code, text, volts, min kW, max kW
        ("2", "230 V single-phase", 230, 0.37, 2.2),
        ("4", "400 V three-phase", 400, 0.37, 75),
        ("U", "480 V three-phase, UL listed", 480, 1.5, 75),
        ("6", "690 V three-phase", 690, 11, 75),
    ]
    out = []
    for prefix, title, what in series:
        for power_code, kw in powers:
            for supply_code, supply, volts, low, high in supplies:
                if not low <= kw <= high:
                    continue
                phases = 1 if supply_code == "2" else 3
                amps = round(kw * 1000 / (volts * (1.0 if phases == 1 else 1.732) * 0.78), 1)
                frame = "A" if kw <= 1.5 else "B" if kw <= 7.5 else "C" if kw <= 22 else "D"
                chopper = "A brake chopper is built in." if kw <= 15 else "The brake chopper is an external option."
                code = f"{prefix}-{power_code}-{supply_code}"
                out.append(passage(
                    code, title,
                    f"The {code} is {what} for motors up to {kw} kW on a {supply} supply. Rated output "
                    f"current {amps} A, frame size {frame}. Safe torque off and Modbus RTU are standard; "
                    f"EtherNet/IP is added with the {prefix}-OPT-EIP option card. {chopper} Enclosure IP20.",
                ))
    return out


def flow_meters() -> list[dict]:
    sizes = (10, 15, 25, 40, 50, 80, 100, 150, 200, 300)
    out = []
    liners = [
        ("T", "PTFE", "aggressive chemicals and food products"),
        ("R", "hard rubber", "drinking water and wastewater"),
        ("P", "PFA", "hot acids and high-purity chemicals"),
        ("C", "ceramic", "abrasive slurries"),
    ]
    for dn in sizes:
        qmax = round(3.1416 * (dn / 2000) ** 2 * 10 * 3600, 1)
        for letter, liner, duty in liners:
            code = f"FM-E{dn:03d}-{letter}"
            out.append(passage(
                code, "electromagnetic flow meter",
                f"The {code} is a DN{dn} electromagnetic flow meter with a {liner} liner for {duty}. "
                f"Full-scale flow is {qmax} m³/h at 10 m/s, accuracy ±0.3% of reading. The liquid needs "
                f"a conductivity of at least 5 µS/cm. Outputs: 4–20 mA, pulse and status.",
            ))
    others = [
        ("V", "vortex flow meter", "steam, gases and low-viscosity liquids", 0.75),
        ("C", "Coriolis mass flow meter", "mass flow and density of liquids regardless of conductivity", 0.1),
        ("T", "turbine flow meter", "clean, low-viscosity liquids such as fuels and solvents", 0.5),
    ]
    for kind, title, duty, accuracy in others:
        for dn in sizes:
            for letter, material in (("S", "316L stainless steel"), ("H", "nickel alloy")):
                code = f"FM-{kind}{dn:03d}-{letter}"
                out.append(passage(
                    code, title,
                    f"The {code} is a DN{dn} {title} with wetted parts in {material}, for {duty}. "
                    f"Accuracy ±{accuracy}% of reading. It does not depend on the conductivity of the "
                    f"liquid. Outputs: 4–20 mA, pulse and status.",
                ))
    return out


def filter_elements() -> list[dict]:
    media = [
        ("P", "pleated polypropylene, disposable", 80),
        ("M", "316L stainless steel mesh, cleanable and reusable", 200),
        ("G", "resin-bonded glass fibre, disposable", 120),
        ("C", "pleated cellulose, disposable", 60),
        ("N", "nylon monofilament, washable", 90),
    ]
    out = []
    for micron in (1, 3, 5, 10, 25, 50, 75, 100, 150, 200):
        flow = round(0.8 + 0.42 * (micron ** 0.5 - 1) / 2, 1)
        for letter, medium, tmax in media:
            for inches in (5, 10, 20, 30, 40):
                code = f"FE-{micron:03d}-{letter}{inches}"
                out.append(passage(
                    code, "filter element",
                    f"The {code} is a {inches} inch filter element rated at {micron} micron. Filter "
                    f"medium: {medium}. Recommended flow up to {flow * inches / 10:.1f} m³/h of water, "
                    f"maximum temperature {tmax} °C. Fits the FH-{inches} filter housing.",
                ))
    return out


def seal_kits() -> list[dict]:
    compounds = [
        ("V", "FKM fluoroelastomer", "mineral oils, fuels and most acids at up to 150 °C"),
        ("E", "EPDM", "hot water, steam condensate and caustic cleaning solutions at up to 140 °C; it must not be used with oils"),
        ("N", "NBR nitrile rubber", "water, mineral oils and greases at up to 100 °C"),
        ("S", "silicone", "food products and dry heat at up to 180 °C; it must not be used with oils"),
    ]
    out = []
    for prefix in ("HX", "HXM", "HXV", "HXL", "HXS"):
        for size in (20, 25, 32, 40, 50, 65, 80, 100, 125, 150, 200, 250):
            for letter, compound, duty in compounds:
                code = f"SK-{prefix}{size}-{letter}"
                out.append(passage(
                    code, "mechanical seal kit",
                    f"The {code} is a replacement seal kit for size {size} centrifugal pumps of the "
                    f"{prefix} series. It contains a silicon carbide mechanical seal, the casing O-ring "
                    f"and a shaft sleeve. The elastomer parts are {compound}, suitable for {duty}.",
                ))
    return out


def cables() -> list[dict]:
    out = []
    kinds = [
        ("4P", "4-pin M12 sensor cable", "PUR jacket, straight female connector to open end"),
        ("4PA", "4-pin M12 sensor cable", "PUR jacket, angled female connector to open end"),
        ("5P", "5-pin A-coded M12 cable", "male to female, for connecting sensors to an IO-Link master port"),
        ("5PA", "5-pin A-coded M12 cable", "angled male to female, for connecting sensors to an IO-Link master port"),
        ("8P", "8-pin M12 signal cable", "shielded, straight female connector to open end, for encoders"),
    ]
    for code_part, what, detail in kinds:
        for metres in (1, 2, 3, 5, 7, 10, 15, 20, 25, 30):
            code = f"CB-M12-{code_part}-{metres}M"
            out.append(passage(code, "cable", f"The {code} is a {what}, {metres} m, {detail}. Rated -25 to 80 °C."))
    for metres in (5, 10, 15, 25, 35, 50, 75, 100):
        code = f"CB-VF-SH-{metres}M"
        out.append(passage(
            code, "cable",
            f"The {code} is a shielded motor cable, 4 × 2.5 mm², {metres} m, with a braided copper screen "
            f"for use between a drive and its motor. Rated -25 to 80 °C.",
        ))
    return out


def build() -> list[dict]:
    base_ids = {
        json.loads(line)["id"]
        for line in (ROOT / "data" / "corpus.jsonl").open(encoding="utf-8") if line.strip()
    }
    entries: list[dict] = []
    for part in (pumps, metering_pumps, ball_valves, pressure_transmitters, temperature_sensors,
                 drives, flow_meters, filter_elements, seal_kits, cables):
        entries.extend(entry for entry in part() if entry["id"] not in base_ids)
    ids = [entry["id"] for entry in entries]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate distractor ids")
    for entry in entries:
        text = entry["text"].lower()
        if "amines" in text or ("seal kit" in entry["title"] and "solvents" in text):
            raise SystemExit(f"{entry['id']} could answer t45")
        if "316 stainless" in text and "pneumatic" in text and "size dn50," in text:
            raise SystemExit(f"{entry['id']} could answer t50")
    random.Random(7).shuffle(entries)
    return entries


def main() -> None:
    entries = build()
    with OUT.open("w", encoding="utf-8", newline="\n") as handle:
        for entry in entries:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"wrote {len(entries)} extra catalogue entries to {OUT.name}")


if __name__ == "__main__":
    main()
