"""Build the synthetic demo corpus: data/corpus.jsonl.

Everything here is invented. "Norvane Industrial" is a fictional supplier of pumps,
valves, sensors, drives and controllers; no product, fault code, firmware version or
person in this file is real.

The corpus is built to look like a real product knowledge base, which means it has
the two properties that make retrieval hard in practice:

* catalogue families of near-identical passages that differ only by an order code and
  one or two numbers (HX-40C / HX-40S / HX-40P), and
* prose articles whose wording has little in common with how a customer asks.

One passage is one record. Its ``id`` is the key used by both the keyword index and
the vector index, and by the evaluation sets.

Run:  python scripts/build_corpus.py
"""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "corpus.jsonl"


def passage(pid: str, kind: str, title: str, text: str) -> dict:
    return {"id": pid, "kind": kind, "title": title, "text": " ".join(text.split())}


def slug(name: str) -> str:
    folded = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return "-".join(folded.lower().replace("'", "").split())


# --------------------------------------------------------------------------- products


def hx_pumps() -> list[dict]:
    sizes = [  # code, flow m3/h, head m, motor kW
        ("25", 6, 22, 0.75),
        ("40", 15, 32, 2.2),
        ("65", 38, 45, 5.5),
        ("80", 60, 52, 11),
        ("100", 95, 60, 18.5),
    ]
    materials = [
        ("C", "a cast iron casing with a bronze impeller",
         "clean water, heating and chilled-water circuits and water-glycol mixtures", 120),
        ("S", "a 316L stainless steel casing and impeller",
         "food and beverage transfer, demineralised water and mild chemicals", 110),
        ("P", "a PVDF-lined casing with a PVDF impeller",
         "acids, caustics and other aggressive liquids", 90),
    ]
    out = []
    for size, flow, head, kw in sizes:
        for letter, build, duty, tmax in materials:
            code = f"HX-{size}{letter}"
            out.append(passage(
                f"prod:{code}", "product", f"{code} end-suction centrifugal pump",
                f"The {code} delivers up to {flow} m³/h at a maximum head of {head} m and is "
                f"driven by a {kw} kW motor. It has {build} and DN{size} flanged connections. "
                f"Intended for {duty} at liquid temperatures up to {tmax} °C. A mechanical "
                f"shaft seal is fitted as standard; spare seal kits are listed under SK-HX{size}.",
            ))
    return out


def dm_pumps() -> list[dict]:
    capacities = [("002", 2), ("008", 8), ("020", 20), ("050", 50)]
    heads = [
        ("P", "polypropylene with EPDM seals",
         "sodium hypochlorite, coagulants and general water-treatment chemicals"),
        ("T", "PTFE with ceramic check balls", "concentrated acids and solvents"),
    ]
    out = []
    for cap_code, cap in capacities:
        for pressure in (10, 16):
            for letter, head, duty in heads:
                code = f"DM-{cap_code}-{pressure}{letter}"
                out.append(passage(
                    f"prod:{code}", "product", f"{code} diaphragm metering pump",
                    f"The {code} doses up to {cap} L/h against a back pressure of up to "
                    f"{pressure} bar. The liquid end is {head}, suitable for {duty}. Output is "
                    f"set by manual stroke adjustment, an external pulse input or a 4–20 mA "
                    f"signal, with a turndown of 100:1. Supply 100–240 V AC.",
                ))
    return out


def bv_valves() -> list[dict]:
    sizes = [(15, 16), (25, 43), (40, 110), (50, 190), (80, 480)]  # DN, Kv
    actuation = [
        ("M", "operated by a manual lever with a lockable handle"),
        ("P", "fitted with a double-acting pneumatic actuator that needs a 5.5–8 bar air supply"),
        ("E", "fitted with a 24 V DC electric actuator with open and closed position feedback"),
    ]
    out = []
    for dn, kv in sizes:
        rating = "PN40" if dn <= 50 else "PN16"
        for letter, how in actuation:
            code = f"BV-{dn}{letter}"
            out.append(passage(
                f"prod:{code}", "product", f"{code} full-bore ball valve",
                f"The {code} is a two-piece full-bore ball valve in 316 stainless steel with "
                f"PTFE seats, size DN{dn}, rated {rating}. It is {how}. Flow coefficient Kv "
                f"{kv} m³/h. Media temperature -20 to 180 °C.",
            ))
    return out


def pt_transmitters() -> list[dict]:
    ranges = [("001", 1), ("006", 6), ("016", 16), ("040", 40), ("100", 100), ("250", 250)]
    outputs = [
        ("A", "a 4–20 mA two-wire output", 0.5),
        ("V", "a 0–10 V three-wire output", 0.5),
        ("L", "IO-Link plus one switching output", 0.25),
    ]
    out = []
    for range_code, bar in ranges:
        cell = "a ceramic measuring cell" if bar <= 16 else "a stainless steel thin-film cell"
        thread = "G1/2" if bar <= 16 else "G1/4"
        for letter, signal, accuracy in outputs:
            code = f"PT-{range_code}-{letter}"
            out.append(passage(
                f"prod:{code}", "product", f"{code} pressure transmitter",
                f"The {code} measures gauge pressure from 0 to {bar} bar and provides {signal}. "
                f"Accuracy is ±{accuracy}% of full scale. It uses {cell} and a {thread} process "
                f"connection, with an M12 electrical connector and IP67 protection.",
            ))
    return out


def ts_sensors() -> list[dict]:
    elements = [
        ("P1", "a Pt100 class A element with a 3-wire connection", "-50 to 400", "316L stainless steel"),
        ("P10", "a Pt1000 class A element with a 2-wire connection", "-50 to 300", "316L stainless steel"),
        ("K", "an ungrounded type K thermocouple", "0 to 1100", "Inconel 600"),
    ]
    out = []
    for code_part, element, span, sheath in elements:
        for length in (50, 100, 160, 250):
            code = f"TS-{code_part}-{length}"
            out.append(passage(
                f"prod:{code}", "product", f"{code} temperature sensor",
                f"The {code} is an insertion temperature sensor with {element} and an "
                f"insertion length of {length} mm. Measuring range {span} °C. The 6 mm sheath "
                f"is made of {sheath}. Supplied with a G1/2 compression fitting and an M12 "
                f"connector.",
            ))
    return out


def vf_drives() -> list[dict]:
    variants = [  # power code, kW, supply code, supply text, amps, frame
        ("0K75", 0.75, "2", "230 V single-phase", 4.2, "A"),
        ("1K5", 1.5, "2", "230 V single-phase", 7.5, "A"),
        ("0K75", 0.75, "4", "400 V three-phase", 2.2, "A"),
        ("1K5", 1.5, "4", "400 V three-phase", 4.0, "A"),
        ("4K0", 4, "4", "400 V three-phase", 9.0, "B"),
        ("7K5", 7.5, "4", "400 V three-phase", 16, "B"),
        ("15K", 15, "4", "400 V three-phase", 32, "C"),
        ("30K", 30, "4", "400 V three-phase", 60, "D"),
        ("4K0", 4, "U", "480 V three-phase, UL listed", 7.6, "B"),
        ("7K5", 7.5, "U", "480 V three-phase, UL listed", 14, "B"),
        ("15K", 15, "U", "480 V three-phase, UL listed", 27, "C"),
        ("30K", 30, "U", "480 V three-phase, UL listed", 52, "D"),
    ]
    out = []
    for power_code, kw, supply_code, supply, amps, frame in variants:
        code = f"VF-{power_code}-{supply_code}"
        chopper = "A brake chopper is built in." if kw <= 15 else "The brake chopper is an external option."
        out.append(passage(
            f"prod:{code}", "product", f"{code} variable frequency drive",
            f"The {code} is a variable frequency drive for motors up to {kw} kW on a {supply} "
            f"supply. Rated output current {amps} A, frame size {frame}. Safe torque off and "
            f"Modbus RTU are standard; EtherNet/IP is added with the VF-OPT-EIP option card. "
            f"{chopper} Enclosure IP20.",
        ))
    return out


def fm_meters() -> list[dict]:
    sizes = [(15, 6.4), (25, 17.7), (50, 70.7), (80, 181), (100, 283), (150, 636)]
    liners = [
        ("T", "PTFE", "aggressive chemicals and food products"),
        ("R", "hard rubber", "drinking water and wastewater"),
    ]
    out = []
    for dn, qmax in sizes:
        for letter, liner, duty in liners:
            code = f"FM-E{dn:03d}-{letter}"
            out.append(passage(
                f"prod:{code}", "product", f"{code} electromagnetic flow meter",
                f"The {code} is a DN{dn} electromagnetic flow meter with a {liner} liner for "
                f"{duty}. Full-scale flow is {qmax} m³/h at 10 m/s, accuracy ±0.3% of reading. "
                f"The liquid needs a conductivity of at least 5 µS/cm. Outputs: 4–20 mA, pulse "
                f"and status.",
            ))
    clamp_on = [
        ("FM-U-S", "DN15 to DN100"),
        ("FM-U-M", "DN50 to DN400"),
        ("FM-U-L", "DN300 to DN2000"),
    ]
    for code, span in clamp_on:
        out.append(passage(
            f"prod:{code}", "product", f"{code} clamp-on ultrasonic flow meter",
            f"The {code} measures flow from outside the pipe using a pair of clamp-on "
            f"ultrasonic transducers, so the line is never opened. This version suits pipes "
            f"from {span} in steel, stainless steel, copper or plastic. Accuracy ±1% of "
            f"reading on a fully developed flow profile. Battery operation up to 14 hours.",
        ))
    return out


def controllers() -> list[dict]:
    items = [
        ("HC-100", "compact controller",
         "The HC-100 is a compact programmable controller with 8 digital inputs, 6 relay "
         "outputs and 2 analogue inputs. It communicates over one RS-485 port using Modbus "
         "RTU and has no Ethernet port. It cannot take expansion modules. Supply 24 V DC."),
        ("HC-300", "programmable controller",
         "The HC-300 is a programmable controller with 16 digital inputs, 12 digital "
         "outputs, 4 analogue inputs and 2 analogue outputs. One Ethernet port supports "
         "Modbus TCP. Up to 4 expansion modules can be added on the right-hand side. "
         "Supply 24 V DC."),
        ("HC-500", "modular controller",
         "The HC-500 is a modular controller CPU with two Ethernet ports. It can act as an "
         "EtherNet/IP adapter or a PROFINET device, logs data to an SD card and accepts up "
         "to 16 expansion modules. It has no built-in inputs or outputs. Supply 24 V DC."),
        ("HC-X8DI", "digital input module",
         "The HC-X8DI expansion module adds 8 digital inputs for 24 V DC signals, sink or "
         "source, with a 3 ms input filter. For HC-300 and HC-500 controllers."),
        ("HC-X8DO", "relay output module",
         "The HC-X8DO expansion module adds 8 relay outputs, each rated 2 A at 250 V AC. "
         "For HC-300 and HC-500 controllers."),
        ("HC-X8TO", "transistor output module",
         "The HC-X8TO expansion module adds 8 transistor outputs, 0.5 A at 24 V DC, with "
         "short-circuit protection. Use it for fast switching such as pulse outputs. For "
         "HC-300 and HC-500 controllers."),
        ("HC-X4AI", "analogue input module",
         "The HC-X4AI expansion module adds 4 analogue inputs, each selectable as 0–10 V or "
         "4–20 mA, with 16-bit resolution. For HC-300 and HC-500 controllers."),
        ("HC-X4AO", "analogue output module",
         "The HC-X4AO expansion module adds 4 analogue outputs, each selectable as 0–10 V or "
         "4–20 mA, with 12-bit resolution. For HC-300 and HC-500 controllers."),
        ("HC-X4RTD", "resistance thermometer input module",
         "The HC-X4RTD expansion module connects 4 resistance thermometers, Pt100 or Pt1000, "
         "in 2-, 3- or 4-wire circuits, with 0.1 °C resolution. For HC-300 and HC-500 "
         "controllers."),
        ("HC-XCOM2", "serial communication module",
         "The HC-XCOM2 expansion module adds two isolated RS-485 ports for Modbus RTU, as "
         "master or slave. For HC-300 and HC-500 controllers."),
        ("HC-XIOL4", "IO-Link master module",
         "The HC-XIOL4 expansion module is a 4-port IO-Link master. Each port can also be "
         "used as a standard digital input. Requires controller firmware 2.4.0 or later. "
         "For HC-300 and HC-500 controllers."),
        ("HP-043", "operator panel",
         "The HP-043 is a 4.3 inch resistive touch operator panel, 480 × 272 pixels, with "
         "one Ethernet port and one RS-485 port. Front protection IP65. Supply 24 V DC."),
        ("HP-070", "operator panel",
         "The HP-070 is a 7 inch capacitive touch operator panel, 800 × 480 pixels, with "
         "one Ethernet port, one RS-485 port and a USB host port. Front protection IP65. "
         "Supply 24 V DC."),
        ("HP-101", "operator panel",
         "The HP-101 is a 10.1 inch capacitive touch operator panel, 1280 × 800 pixels, "
         "with two Ethernet ports, one RS-485 port and a USB host port. Front protection "
         "IP65. Supply 24 V DC."),
    ]
    return [passage(f"prod:{code}", "product", f"{code} {name}", text) for code, name, text in items]


def filters() -> list[dict]:
    base_flow = {1: 0.8, 5: 1.2, 10: 1.6, 25: 2.0, 50: 2.4, 100: 2.8}
    media = [
        ("P", "pleated polypropylene, disposable", 80),
        ("M", "316L stainless steel mesh, cleanable and reusable", 200),
    ]
    out = []
    for micron, flow in base_flow.items():
        for letter, medium, tmax in media:
            for inches in (10, 20):
                code = f"FE-{micron:03d}-{letter}{inches}"
                rated = flow * (inches // 10)
                out.append(passage(
                    f"prod:{code}", "product", f"{code} filter element",
                    f"The {code} is a {inches} inch filter element rated at {micron} micron. "
                    f"Filter medium: {medium}. Recommended flow up to {rated:.1f} m³/h of "
                    f"water, maximum temperature {tmax} °C. Fits the FH-{inches} filter housing.",
                ))
    housings = [
        ("FH-10-S", 10, "316L stainless steel", 16),
        ("FH-20-S", 20, "316L stainless steel", 16),
        ("FH-10-P", 10, "reinforced polypropylene", 8),
        ("FH-20-P", 20, "reinforced polypropylene", 8),
    ]
    for code, inches, material, bar in housings:
        out.append(passage(
            f"prod:{code}", "product", f"{code} filter housing",
            f"The {code} is a single-element filter housing for {inches} inch elements, made "
            f"of {material} and rated for {bar} bar. It has a vent valve on the lid, a drain "
            f"plug and two gauge ports for measuring differential pressure.",
        ))
    return out


def seal_kits() -> list[dict]:
    compounds = [
        ("V", "FKM fluoroelastomer",
         "mineral oils, fuels and most acids at up to 150 °C"),
        ("E", "EPDM",
         "hot water, steam condensate and caustic cleaning solutions at up to 140 °C; it must "
         "not be used with oils"),
        ("K", "FFKM perfluoroelastomer",
         "almost every chemical, including strong solvents and amines, at up to 230 °C"),
    ]
    out = []
    for size in (25, 40, 65, 80, 100):
        for letter, compound, duty in compounds:
            code = f"SK-HX{size}-{letter}"
            out.append(passage(
                f"prod:{code}", "product", f"{code} mechanical seal kit",
                f"The {code} is a replacement seal kit for size {size} centrifugal pumps of "
                f"the HX series. It contains a silicon carbide mechanical seal, the casing "
                f"O-ring and a shaft sleeve. The elastomer parts are {compound}, suitable for "
                f"{duty}.",
            ))
    return out


def cables() -> list[dict]:
    items = [
        ("CB-M12-4P-2M", "4-pin M12 sensor cable, 2 m, PUR jacket, straight female connector to open end."),
        ("CB-M12-4P-5M", "4-pin M12 sensor cable, 5 m, PUR jacket, straight female connector to open end."),
        ("CB-M12-4P-10M", "4-pin M12 sensor cable, 10 m, PUR jacket, straight female connector to open end."),
        ("CB-M12-5P-2M", "5-pin A-coded M12 cable, 2 m, male to female, for connecting sensors to an IO-Link master port."),
        ("CB-M12-5P-5M", "5-pin A-coded M12 cable, 5 m, male to female, for connecting sensors to an IO-Link master port."),
        ("CB-VF-SH-25M", "shielded motor cable, 4 × 2.5 mm², 25 m, with a braided copper screen for use between a drive and its motor."),
        ("CB-VF-SH-50M", "shielded motor cable, 4 × 2.5 mm², 50 m, with a braided copper screen for use between a drive and its motor."),
        ("CB-RS485-30M", "RS-485 bus cable, one shielded twisted pair plus a common conductor, 120 ohm characteristic impedance, 30 m."),
    ]
    return [
        passage(f"prod:{code}", "product", f"{code} cable", f"The {code} is a {text} Rated -25 to 80 °C.")
        for code, text in items
    ]


# ------------------------------------------------------------------------ fault codes

FAULTS = [
    # code, device family, short title, cause, remedy
    ("F-011", "VF series drives", "Overcurrent during acceleration",
     "The output current exceeded 200% of the rated value while the motor was speeding up.",
     "Lengthen the acceleration ramp, check that the motor is not mechanically blocked and confirm the motor data entered in the drive."),
    ("F-012", "VF series drives", "Overcurrent at constant speed",
     "A sudden load change or a short circuit between motor phases caused a current peak while running at steady speed.",
     "Inspect the motor cable and windings for insulation damage and look for shock loads on the machine."),
    ("F-021", "VF series drives", "DC bus overvoltage during deceleration",
     "The motor fed energy back into the drive faster than it could be absorbed while slowing a high-inertia load.",
     "Lengthen the deceleration ramp, enable overvoltage control or fit a braking resistor."),
    ("F-022", "VF series drives", "DC bus undervoltage",
     "The supply voltage dipped or a phase was lost for longer than the ride-through time.",
     "Measure the mains voltage under load, check input fuses and tighten the supply terminals."),
    ("F-031", "VF series drives", "Heatsink overtemperature",
     "The power stage reached 95 °C because cooling air is restricted or the ambient temperature is above 40 °C.",
     "Clean the cooling fins and the cabinet filter mats, check that the fan turns and leave 100 mm of clearance above and below the unit."),
    ("F-032", "VF series drives", "Motor thermal overload",
     "The calculated motor temperature exceeded its limit because the motor ran above rated current for too long, often at low speed with reduced self-cooling.",
     "Reduce the load, add forced ventilation to the motor or check the rated current parameter."),
    ("F-041", "VF series drives", "Output phase loss",
     "One of the three motor phases carries no current.",
     "Check the motor cable, the terminal box connections and any contactor or isolator between drive and motor."),
    ("F-042", "VF series drives", "Input phase loss",
     "One supply phase is missing or the mains is badly unbalanced, which raises the ripple on the DC bus.",
     "Check supply fuses and the upstream breaker; on a single-phase supply make sure the unit is a single-phase model."),
    ("F-051", "VF series drives", "Ground fault",
     "The sum of the output currents is not zero, meaning current is leaking to earth through damaged insulation or moisture in the motor.",
     "Disconnect the motor cable at the drive and test the insulation resistance of cable and motor with a 500 V tester."),
    ("F-061", "VF series drives", "Encoder signal loss",
     "The speed feedback pulses stopped while the drive was commanding rotation.",
     "Check the encoder cable and its shield, the encoder supply voltage and the coupling between encoder and shaft."),
    ("F-071", "VF series drives", "Fieldbus timeout",
     "No valid message arrived from the network master within the configured watchdog time.",
     "Check the network cable and the master's scan list, and increase the timeout if the network is slow."),
    ("F-081", "VF series drives", "Parameter memory checksum error",
     "The stored parameter set is corrupt, typically after power was removed while a parameter was being saved.",
     "Restore factory settings and reload the parameters from the keypad or a backup file."),
    ("F-091", "VF series drives", "Safe torque off active",
     "Both safety inputs are open, so the output stage is disabled. This is a status message rather than a failure.",
     "Close the safety circuit and reset; if only one channel is open the drive reports a discrepancy and must be power-cycled."),
    ("F-101", "VF series drives", "Brake chopper overload",
     "The braking resistor is being used more often than its duty cycle allows, or its resistance is too low.",
     "Fit a resistor with a higher power rating or lengthen the deceleration ramp."),
    ("F-111", "VF series drives", "Cooling fan failure",
     "The internal fan is blocked or has reached the end of its life and the speed signal is missing.",
     "Replace the fan cassette; it can be exchanged from the top of the unit without tools."),
    ("F-121", "VF series drives", "Analogue input wire break",
     "The 4–20 mA reference signal fell below 3 mA, which indicates an open circuit or a failed transmitter.",
     "Check the loop wiring and the transmitter supply; the response to this fault can be set to stop, hold speed or run at a preset speed."),
    ("E-1001", "HC series controllers", "Watchdog timeout",
     "The program cycle took longer than the watchdog limit, usually because of an endless loop or very large data blocks processed in one scan.",
     "Review recent program changes, split long operations over several cycles or raise the watchdog time."),
    ("E-1002", "HC series controllers", "Program checksum error",
     "The application stored in flash memory is damaged and cannot be started.",
     "Download the project again from the configuration software."),
    ("E-1010", "HC series controllers", "Backup battery low",
     "The battery voltage is below 2.5 V, so the clock and retentive variables may be lost at the next power failure.",
     "Replace the coin cell while the controller is powered."),
    ("E-1021", "HC series controllers", "Expansion module missing",
     "A module listed in the hardware configuration does not respond on the backplane bus.",
     "Check that the module is latched to its neighbour and that the bus connector pins are not bent."),
    ("E-1022", "HC series controllers", "Expansion module mismatch",
     "The module found in a slot is of a different type from the one configured for that slot.",
     "Correct the hardware configuration in the project or swap the modules into the configured order."),
    ("E-1030", "HC series controllers", "Supply undervoltage",
     "The 24 V DC supply dropped below 19 V.",
     "Check the power supply rating against the total load, including sensors powered from the same supply, and check for voltage drop on long cables."),
    ("E-2041", "HC series controllers", "Modbus RTU checksum errors",
     "Frames are arriving with CRC errors, which points to electrical noise, missing termination or two devices with different serial settings.",
     "Check baud rate and parity on every device, fit termination at both ends of the line and route the bus cable away from motor cables."),
    ("E-2042", "HC series controllers", "Modbus slave not responding",
     "A slave did not answer within the timeout after the configured number of retries.",
     "Verify the slave address, check that the slave is powered and swap the A and B wires if no device on the line answers."),
    ("E-2050", "HC series controllers", "Duplicate IP address",
     "Another device on the network is using the same IP address as the controller.",
     "Assign a unique address to one of the two devices and restart the Ethernet interface."),
    ("E-2061", "HC series controllers", "EtherNet/IP connection timeout",
     "The cyclic connection to the scanner was lost.",
     "Check switches and cables, and make sure the requested packet interval is not shorter than the network can sustain."),
    ("E-3001", "HC series controllers", "Analogue input over range",
     "The signal on an analogue input exceeds 21 mA or 10.5 V.",
     "Check the transmitter range and the input type selected for the channel."),
    ("E-3002", "HC series controllers", "Resistance thermometer open circuit",
     "A temperature input reads infinite resistance because a sensor wire is broken or disconnected.",
     "Check the sensor wiring at the terminals and measure the element resistance; a Pt100 reads about 110 ohms at room temperature."),
    ("E-3010", "HC series controllers", "Output short circuit",
     "A transistor output was switched off by its protection because the load current was too high.",
     "Remove the short circuit or reduce the load; the output recovers automatically once the fault is cleared."),
    ("E-4001", "HC series controllers", "SD card write failure",
     "Logging stopped because the card is full, write-protected or not formatted as FAT32.",
     "Insert a FAT32 card with free space and release the write-protect switch."),
    ("E-4002", "HC series controllers", "Real-time clock not set",
     "The date and time were lost while the controller was unpowered, so log entries carry a default timestamp.",
     "Set the clock and replace the backup battery."),
    ("E-5001", "HC series controllers", "Function licence missing",
     "The project uses an optional function block library for which no licence key is installed on this controller.",
     "Enter the licence key in the device settings or remove the function from the project."),
    ("A-01", "DM series metering pumps", "Diaphragm rupture detected",
     "The leak sensor behind the diaphragm has detected liquid, so the diaphragm has split.",
     "Stop dosing, flush the liquid end and replace the diaphragm before restarting."),
    ("A-02", "DM series metering pumps", "Stroke sensor fault",
     "The pump commanded a stroke but the position sensor saw no movement.",
     "Check for a blocked discharge line or a seized solenoid and make sure the stroke length is not set to zero."),
    ("A-03", "DM series metering pumps", "Low level in the chemical tank",
     "The float switch on the suction lance reports that the chemical container is nearly empty.",
     "Refill or change the container; the pump resumes automatically when the level contact closes."),
    ("A-04", "DM series metering pumps", "Discharge overpressure",
     "The pressure in the dosing line exceeded the rated pressure of the pump, typically because an injection valve is blocked or an isolating valve is closed.",
     "Open the discharge path, clean the injection valve and check the back-pressure valve setting."),
    ("A-05", "DM series metering pumps", "Pulse input overflow",
     "Pulses from the water meter are arriving faster than the pump can stroke, so the requested dose cannot be delivered.",
     "Reduce the strokes per pulse factor, use a larger pump or check the contact for bounce."),
    ("A-06", "DM series metering pumps", "Motor stall",
     "The drive motor could not complete a revolution.",
     "Check for crystallised chemical in the liquid end and for a discharge pressure above the pump rating."),
    ("A-07", "DM series metering pumps", "Calibration value out of range",
     "The volume entered during calibration differs from the theoretical output by more than 50%.",
     "Repeat the calibration and check for air in the suction line or worn check valves."),
    ("A-08", "DM series metering pumps", "Signal current out of range",
     "The 4–20 mA control signal is below 3.5 mA or above 20.5 mA.",
     "Check the loop wiring and the output range of the controller that sends the signal."),
    ("W-201", "FM series flow meters", "Empty pipe",
     "The electrodes are not covered by liquid, so the reading is forced to zero.",
     "Make sure the pipe runs full at the meter; if the pipe is full, clean the electrodes and check the empty-pipe sensitivity setting."),
    ("W-202", "FM series flow meters", "Electrode coating",
     "The resistance between the electrodes and the liquid has risen because deposits have formed on the electrodes.",
     "Clean the measuring tube or start the electrode cleaning cycle."),
    ("W-203", "FM series flow meters", "Flow above full scale",
     "The velocity exceeds 10 m/s and the analogue output is saturated.",
     "Increase the full-scale setting or fit a larger meter."),
    ("W-204", "FM series flow meters", "Coil temperature high",
     "The coil is too hot, usually because the liquid temperature is above the limit of the liner.",
     "Reduce the liquid temperature or change to a remote-mounted transmitter."),
    ("W-205", "FM series flow meters", "Reverse flow",
     "Liquid is moving against the arrow on the sensor.",
     "Check the installation direction; if flow in both directions is intended, enable bidirectional mode."),
    ("W-206", "FM series flow meters", "Low conductivity",
     "The conductivity of the liquid is too low for a stable signal.",
     "Electromagnetic meters cannot measure deionised water, oils or solvents; use a clamp-on ultrasonic meter instead."),
]


def faults() -> list[dict]:
    return [
        passage(
            f"err:{code}", "fault", f"{code}: {title}",
            f"Code {code} on {family}. {cause} Remedy: {remedy}",
        )
        for code, family, title, cause, remedy in FAULTS
    ]


# ---------------------------------------------------------------------- release notes

RELEASES = [
    # id, product, version, month, notes
    ("HC-2.3.0", "HC series controller firmware", "2.3.0", "February 2024",
     "Adds Modbus TCP client function blocks so the controller can poll other devices over Ethernet. The shortest data logging interval is reduced from ten seconds to one second."),
    ("HC-2.3.1", "HC series controller firmware", "2.3.1", "April 2024",
     "Fixes the real-time clock shifting by one hour twice at the daylight saving change. Fixes a false E-4001 alarm with SD cards larger than 16 GB."),
    ("HC-2.4.0", "HC series controller firmware", "2.4.0", "September 2024",
     "Adds support for the HC-XIOL4 IO-Link master module. Adds a built-in web visualisation that shows up to 20 variables in a browser without extra software."),
    ("HC-2.4.1", "HC series controller firmware", "2.4.1", "November 2024",
     "Fixes Modbus RTU timeouts that appeared when more than 16 slaves were polled at 115200 baud. Fixes a brief output glitch on the HC-X4AO module at power-up."),
    ("HC-2.5.0", "HC series controller firmware", "2.5.0", "March 2025",
     "Adds an MQTT publisher for sending values to a broker, with optional TLS encryption. Adds a password policy with a minimum length of ten characters."),
    ("HC-2.5.2", "HC series controller firmware", "2.5.2", "June 2025",
     "Security update for the web server that closes a session fixation weakness. Fixes a memory leak in MQTT reconnection that led to an E-1001 watchdog stop after roughly 40 days of continuous operation."),
    ("HC-3.0.0", "HC series controller firmware", "3.0.0", "October 2025",
     "For the HC-500 only. Adds operation as a PROFINET device. Existing projects must be converted, and FlowStudio 5.2 or later is required. The HC-100 and HC-300 remain on the 2.x line."),
    ("VF-1.8.2", "VF series drive firmware", "1.8.2", "January 2024",
     "Fixes nuisance F-051 ground fault trips on 30 kW units with long motor cables by filtering the capacitive leakage current."),
    ("VF-1.9.0", "VF series drive firmware", "1.9.0", "May 2024",
     "Adds cascade control for pump sets of up to four drives, with automatic duty rotation. Adds a sleep boost that raises pressure briefly before the pump stops."),
    ("VF-1.9.1", "VF series drive firmware", "1.9.1", "July 2024",
     "Fixes the PID sleep function failing to wake when the setpoint was changed over the fieldbus. Fixes keypad parameter copy failing between units of different frame sizes."),
    ("VF-2.0.0", "VF series drive firmware", "2.0.0", "February 2025",
     "Adds control of permanent-magnet motors. Adds support for the VF-OPT-EIP EtherNet/IP option card. Improves catching a motor that is already spinning."),
    ("VF-2.0.3", "VF series drive firmware", "2.0.3", "August 2025",
     "Fixes an F-071 fieldbus timeout that occurred after an EtherNet/IP connection was re-established. Corrects the energy counter rolling over at 65535 kWh."),
    ("FM-4.1.0", "FM series flow meter firmware", "4.1.0", "March 2024",
     "Adds an adjustable sensitivity for empty-pipe detection. Raises the maximum pulse output frequency to 10 kHz."),
    ("FM-4.1.2", "FM series flow meter firmware", "4.1.2", "October 2024",
     "Fixes the totaliser returning to zero after a brown-out. Fixes the W-205 warning being shown although bidirectional mode was enabled."),
    ("FM-4.2.0", "FM series flow meter firmware", "4.2.0", "May 2025",
     "Adds Modbus RTU communication over the service port. Adds an automatic electrode cleaning cycle that can be scheduled daily or weekly."),
    ("DM-1.2.0", "DM series metering pump firmware", "1.2.0", "June 2024",
     "Adds a batch mode that doses a preset volume on a start signal and then stops."),
    ("DM-1.3.0", "DM series metering pump firmware", "1.3.0", "January 2025",
     "Fixes spurious A-05 alarms caused by contact bounce from mechanical water meters. Adds an adjustable debounce time for the pulse input."),
    ("DM-1.3.1", "DM series metering pump firmware", "1.3.1", "April 2025",
     "Fixes the stroke counter being cleared when the supply was switched off. The total is now kept in non-volatile memory."),
    ("FlowStudio-5.0", "FlowStudio configuration software", "5.0", "November 2023",
     "Introduces a new project file format and support for Windows 11. Projects from version 4 are converted when opened and cannot be saved back to the old format."),
    ("FlowStudio-5.1", "FlowStudio configuration software", "5.1", "June 2024",
     "Adds an online trend recorder with export to CSV. Adds import of IO-Link device description files."),
    ("FlowStudio-5.2", "FlowStudio configuration software", "5.2", "September 2025",
     "Adds PROFINET configuration for the HC-500. Adds a simulation mode that runs a project on the PC without hardware."),
    ("FlowStudio-5.2.1", "FlowStudio configuration software", "5.2.1", "November 2025",
     "Fixes a crash when importing projects with more than 2000 tags. Fixes the USB driver failing to install on ARM-based laptops."),
    ("HP-1.4.0", "HP series operator panel firmware", "1.4.0", "April 2024",
     "Adds VNC remote access so the screen can be viewed and operated from a PC. Adds a screen saver with adjustable brightness."),
    ("HP-1.4.2", "HP series operator panel firmware", "1.4.2", "December 2024",
     "Fixes touchscreen calibration being lost after a power cycle on the HP-101. Fixes alarm history export producing an empty file."),
]


def releases() -> list[dict]:
    return [
        passage(
            f"rel:{rid}", "release", f"Release notes: {product} {version}",
            f"{product} version {version}, released {month}. {notes}",
        )
        for rid, product, version, month, notes in RELEASES
    ]


# ------------------------------------------------------------------------ KB articles

ARTICLES = [
    ("pump-cavitation", "Cavitation in centrifugal pumps",
     "Cavitation occurs when the pressure at the impeller eye falls below the vapour pressure of the liquid, so vapour bubbles form and then collapse. It sounds like gravel passing through the pump and erodes the impeller. Increase the available NPSH: raise the level in the supply tank, shorten or widen the suction line, clean the strainer or lower the liquid temperature."),
    ("pump-priming", "Loss of prime after start-up",
     "A centrifugal pump that is not self-priming must have its casing and suction line completely full of liquid before it is started. If it runs but delivers nothing, air is trapped in the casing. Stop the pump, open the vent plug until liquid flows without bubbles, check that the foot valve holds and look for air leaks at joints on the suction side."),
    ("seal-leak", "Mechanical seal leakage",
     "A few drops per hour from a new mechanical seal are normal during the first hours while the faces bed in. A steady drip or a stream means the seal faces are worn, cracked by thermal shock or scored by solids. Replace the seal using the matching seal kit and check the shaft sleeve for grooves before reassembly."),
    ("pump-vibration", "Vibration and coupling alignment",
     "Excessive vibration on a base-mounted pump usually comes from misalignment between the pump and motor shafts, a soft foot or strain from the pipework. Check alignment with a dial indicator or laser tool after the pipes are connected; angular and parallel offset should be within 0.05 mm. Check again after the first week of operation."),
    ("dry-running", "Dry-running protection",
     "Running a pump without liquid destroys the mechanical seal within seconds, because the seal faces rely on the pumped liquid for lubrication and cooling. Fit a level switch in the supply tank or a flow switch on the discharge, or enable the under-load trip in the drive so the motor stops when its power draw falls below the no-flow threshold."),
    ("frost", "Winter shutdown and frost protection",
     "Before a period of freezing temperatures, drain pumps, filter housings and exposed pipework completely through the drain plugs, because trapped water expands as it turns to ice and splits casings. Leave the drain plugs out and valves half open during storage. Damage caused by freezing is not covered by warranty."),
    ("pump-sizing", "Selecting a pump: duty point and NPSH",
     "Size a pump from the required flow and the total head, which is the static lift plus the friction losses in pipes and fittings. Pick a model whose best efficiency point lies close to the duty point. Then confirm that the NPSH available on site exceeds the NPSH required by the pump by a margin of at least 0.5 m."),
    ("chemical-compatibility", "Chemical compatibility of wetted materials",
     "Cast iron suits water and glycol only. 316L stainless steel resists most food products and dilute acids but is attacked by chlorides and hydrochloric acid. PVDF handles strong acids, bleach and many solvents up to 90 °C. For seals, EPDM tolerates caustics but swells in oil, FKM tolerates oils and acids, and FFKM is the choice when nothing else survives."),
    ("metering-calibration", "Calibrating a metering pump with a calibration column",
     "Dosing output depends on back pressure and viscosity, so calibrate on site. Fill the calibration column, switch the suction to draw from it, run the pump for exactly 60 seconds at the working stroke setting and read how much the level has fallen. Enter the measured volume in the pump menu under Calibration so that the displayed dose matches reality."),
    ("pulsation-dampener", "Pulsation dampeners on dosing lines",
     "Diaphragm pumps deliver liquid in pulses, which makes pipework knock and disturbs flow measurement. A pulsation dampener installed close to the pump discharge smooths the flow with a gas cushion behind a bladder. Pre-charge the gas side to about 80% of the operating pressure and check the charge every six months."),
    ("siphoning", "Preventing siphoning with a back-pressure valve",
     "When the injection point is lower than the chemical tank, or is under vacuum, liquid can flow through a metering pump by itself and overdose the process. A back-pressure valve set about 1 bar above line pressure keeps the pump's check valves seated. Combine it with an anti-siphon injection valve at the dosing point."),
    ("actuator-air", "Compressed air quality for pneumatic actuators",
     "Pneumatic valve actuators need clean, dry air at 5.5 to 8 bar. Water or oil in the air swells the piston seals and makes the valve slow or stuck. Fit a filter-regulator with a 40 micron element at each valve group and drain its bowl weekly unless it has an automatic drain."),
    ("valve-seat-leak", "Ball valve passing when closed",
     "If a closed ball valve still passes liquid, the PTFE seats have been scratched by solids or deformed by overheating, or the actuator does not reach the fully closed position. Check the actuator end stops first. If they are correct, fit a seat and stem seal repair kit; do not overtighten the body bolts to stop the leak."),
    ("fail-safe", "Fail-safe position on loss of air or power",
     "A double-acting actuator stays where it is when the air supply is lost. Where the process needs the valve to move to a safe position by itself, order a spring-return actuator and state whether it should be normally closed or normally open. Electric actuators can be supplied with a capacitor pack that drives the valve to the safe position on power failure."),
    ("pressure-zero-drift", "Re-zeroing a pressure transmitter",
     "A reading that is slightly off with the line vented to atmosphere indicates zero drift, which is common after overpressure events or large temperature swings. Isolate and vent the transmitter, then perform a zero adjustment: on IO-Link models with the Teach Zero command, on analogue models by pressing the recessed button under the cap for three seconds."),
    ("pressure-spikes", "Protecting transmitters from pressure spikes",
     "Water hammer from fast-closing valves produces spikes many times higher than line pressure and can rupture the measuring cell. Install a snubber or a damping orifice ahead of the transmitter, and choose a range so that normal operating pressure sits between 40% and 70% of full scale."),
    ("mag-grounding", "Grounding electromagnetic flow meters",
     "An electromagnetic flow meter measures a signal of a few millivolts, so stray currents in the liquid cause an unstable or drifting reading. In plastic or lined pipes fit grounding rings on both flanges and bond them to the earth terminal of the sensor. In unlined metal pipes bond the flanges directly."),
    ("straight-runs", "Inlet and outlet runs for flow meters",
     "Elbows, valves and pumps distort the flow profile and cause measurement error. Allow a straight length of at least five pipe diameters upstream and two downstream of an electromagnetic meter. Clamp-on ultrasonic meters are more sensitive and need ten diameters upstream and five downstream."),
    ("meter-full-pipe", "Mounting position to keep the meter full",
     "The measuring tube must be completely full for a correct reading. Install the meter in a rising vertical pipe or at a low point of the line, never at the highest point where air collects or just before a free discharge. The electrodes should lie on a horizontal axis so that bubbles do not insulate them."),
    ("loop-wiring", "Wiring a two-wire 4–20 mA loop",
     "In a two-wire loop the transmitter is powered through the same pair that carries the signal. Connect the positive of the 24 V DC supply to the transmitter positive, and the transmitter negative to the analogue input, which returns to supply negative. Total loop resistance including the input must stay below 600 ohms at 24 V. Use shielded twisted pair, grounded at one end only."),
    ("io-link-setup", "Commissioning an IO-Link device",
     "Connect the sensor to an IO-Link master port with a standard unshielded three-wire M12 cable up to 20 m long. Import the device description file (IODD) into the configuration tool so that parameters appear in plain text. The master stores the parameters and writes them automatically into a replacement sensor of the same type."),
    ("rtd-wiring", "Two-, three- and four-wire RTD connections",
     "The resistance of the lead wires adds to the reading of a resistance thermometer. A two-wire connection is acceptable only for short leads or Pt1000 elements. A three-wire connection cancels lead resistance provided all three conductors are identical. Four-wire gives the best accuracy and is used for calibration work."),
    ("thermowell", "Choosing a thermowell",
     "A thermowell lets you remove a temperature sensor without draining the process. Its immersion length should reach the middle third of the pipe. In fast-flowing liquids or steam, vortex shedding can make a long well resonate and snap, so run a wake-frequency calculation for velocities above 5 m/s."),
    ("thermocouple-cable", "Extension cable for thermocouples",
     "Thermocouple signals must be carried to the instrument in compensating cable of the same type. Ordinary copper wire creates an extra junction and a reading error equal to the temperature difference along the copper section. Observe polarity: under the ANSI colour code the red conductor of type K is negative."),
    ("vfd-cable-length", "Motor cable length and EMC for drives",
     "Use shielded motor cable and bond the shield over 360 degrees at both the drive and the motor terminal box. Without an output filter the maximum cable length is 50 m shielded or 100 m unshielded. Longer runs need a dV/dt filter or a sine filter to protect the motor winding insulation from voltage reflections."),
    ("vfd-autotune", "Motor identification run",
     "Before the first start, enter the motor nameplate data: rated voltage, current, frequency, speed and power factor. Then launch the identification run. The drive measures stator resistance and leakage inductance with the motor at standstill, which takes about 30 seconds and improves torque at low speed."),
    ("vfd-param-backup", "Saving and copying drive parameters",
     "The removable keypad stores one complete parameter set. Use Upload to keypad to save the configuration of a commissioned drive, move the keypad to another unit of the same rating and choose Download to drive. Parameters can also be exported to a file from the configuration software over USB."),
    ("harmonics", "Line reactors and harmonics",
     "Drives draw current in pulses that distort the supply voltage. A 3% line reactor on the input reduces harmonic current distortion by roughly a third and protects the rectifier from mains transients. Fit one whenever the supply transformer rating is more than ten times the drive rating or several drives share a feeder."),
    ("braking-resistor", "Sizing a braking resistor",
     "When a load with high inertia is decelerated quickly, the motor acts as a generator and raises the DC bus voltage. A braking resistor dissipates this energy as heat. Choose a resistance no lower than the minimum listed for the drive and take the power rating from the braking duty cycle; a centrifuge stopping once a minute needs roughly 20% of motor power."),
    ("pid-tuning", "Tuning the built-in PID controller",
     "For pressure or flow control start with a proportional gain of 1.0, an integral time of 10 s and the derivative term off. If the process variable oscillates, halve the gain. If it approaches the setpoint too slowly, shorten the integral time. Enable sleep mode so that the pump stops when demand is zero instead of idling at minimum speed."),
    ("skip-frequencies", "Skip frequencies to avoid resonance",
     "If a fan or pump set hums loudly at one particular speed, the mechanical structure is resonating. Program a skip frequency band around that speed. The drive then passes through the band during acceleration and deceleration but will not dwell inside it."),
    ("plc-battery", "Replacing the controller backup battery",
     "The backup battery keeps the real-time clock and retentive data while the controller is unpowered. Replace the CR2032 cell every five years or when the BAT indicator lights. Change it with the controller powered on so that no data is lost; with power off you have about 30 seconds before the memory clears."),
    ("firmware-update", "Updating controller firmware",
     "Download the firmware package, copy it to the root folder of a FAT32-formatted SD card and insert the card with the controller in STOP mode. Hold the MODE button while cycling power. The RUN light flashes during the update, which takes about two minutes. Do not remove power until the light is steady. The application program is preserved."),
    ("sd-logging", "Data logging to SD card",
     "The data logger writes selected variables to CSV files on the SD card at intervals from one second to one hour. A new file is started every day at midnight. When the card is 90% full the oldest files are deleted automatically if ring-buffer mode is enabled; otherwise logging stops and a warning is raised."),
    ("modbus-addressing", "Modbus register addressing",
     "Register numbers in the manuals are one-based, while many master devices use zero-based addresses, so a value that appears shifted by one register is an offset problem. Holding registers are read with function code 03 and written with 06 or 16. 32-bit values occupy two registers with the high word first."),
    ("rs485-wiring", "RS-485 network wiring and termination",
     "Wire RS-485 devices in a single daisy chain, not as a star. Fit a 120 ohm terminating resistor at each end of the line and nowhere else. The maximum length is 1200 m at 9600 baud. Connect the signal common between devices and keep the cable away from motor cables."),
    ("default-ip", "Default network settings and first connection",
     "Controllers leave the factory with IP address 192.168.1.10, subnet mask 255.255.255.0 and DHCP disabled. Set your laptop to a fixed address in the same subnet, connect with a standard Ethernet cable and open the configuration software. Change the address before putting more than one controller on the network."),
    ("password-reset", "Lost password on a controller or operator panel",
     "A forgotten access code cannot be read out. Restoring factory defaults clears the password and also erases the application, so make sure a backup of the project exists. Hold the MODE button for ten seconds during power-up until all indicators flash. Support can issue a one-time unlock code if you can prove ownership with the serial number."),
    ("filter-change-interval", "When to change a filter element",
     "Replace or clean the element when the pressure drop across the housing reaches 1.0 bar above the value measured when it was new, or after six months, whichever comes first. Running beyond 2.5 bar differential risks collapsing the element and releasing the trapped dirt downstream."),
    ("filter-opening", "Opening a filter housing safely",
     "Close the inlet and outlet valves and release the trapped pressure through the vent valve on the lid before loosening the clamp. Never open a housing while the gauge shows pressure. Drain the bowl, lift out the element, wipe the sealing surface and lightly grease the O-ring with a compatible lubricant before closing."),
    ("micron-rating", "Nominal versus absolute micron ratings",
     "A nominal rating means the element stops roughly 90% of particles of the stated size. An absolute rating guarantees 99.9%. The pleated polypropylene elements in this range are nominally rated; the stainless mesh elements are absolute because the weave has a fixed opening."),
    ("returns", "Returns policy",
     "Unused standard catalogue items can be sent back within 30 days of delivery for a credit, less a 15% restocking fee. Request a return authorisation number first and quote it on the parcel. Items made to order, cut cables and products that have been in contact with process liquid cannot be returned."),
    ("warranty", "Warranty period",
     "Products are warranted against defects in material and workmanship for 24 months from the date of shipment. Wear parts such as seals, diaphragms and filter elements are covered for six months. A repaired or replaced item carries the remainder of the original period."),
    ("warranty-exclusions", "What the warranty does not cover",
     "Claims are rejected where damage results from dry running, freezing, chemical attack on unsuitable materials, lightning or supply overvoltage, or modification by unauthorised persons. Opening the enclosure of a drive or transmitter beyond the terminal cover breaks the seal label and ends cover."),
    ("delivery-times", "Delivery times for stock items",
     "Orders for stock items received before 14:00 Central European Time on a working day leave the warehouse the same day. Standard delivery within the EU takes two to four working days. Tracking details are emailed when the parcel is collected."),
    ("express-delivery", "Express delivery",
     "Next-day delivery is available in most EU countries for parcels under 30 kg at a surcharge. Select Express at checkout or ask your sales contact. Pallet freight and items classed as dangerous goods cannot travel by express."),
    ("decontamination", "Sending in equipment that has handled hazardous chemicals",
     "Any pump, valve or sensor sent in for repair must be flushed, drained and accompanied by a signed decontamination declaration naming the liquids it has been in contact with. Parcels that arrive without the declaration are quarantined unopened and sent back at the sender's cost."),
    ("lead-times-custom", "Lead times for made-to-order products",
     "Non-stock configurations such as special flange standards, exotic alloys or custom cable lengths are built to order. The typical lead time is four to six weeks from order confirmation. Wetted parts in Hastelloy C-276 take ten weeks because the castings are sourced externally."),
    ("minimum-order", "Minimum order value and small-order fee",
     "There is no minimum quantity, but orders below 75 euros net attract a handling fee of 12 euros. The fee is waived for spare parts ordered through the web shop."),
    ("payment-terms", "Payment terms",
     "Account customers are invoiced on dispatch, with payment due within 30 days net. A 2% discount applies if the invoice is settled within 10 days. New customers pay in advance by bank transfer or card for their first three orders."),
    ("quote-validity", "Validity of quotations",
     "Written quotations remain valid for 60 days. Prices for products containing a high proportion of copper or nickel alloys may carry a metal surcharge that is fixed on the day the order is confirmed."),
    ("cancellation", "Cancelling or changing an order",
     "Stock items can be cancelled free of charge until they are handed to the carrier. Made-to-order items can be cancelled within 48 hours of confirmation; after that, the costs already incurred for material and labour are charged."),
    ("calibration-certificates", "Calibration certificates",
     "Pressure transmitters, temperature sensors and flow meters can be supplied with a factory calibration certificate showing five measured points traceable to national standards. Order it together with the instrument using the suffix /CAL. Recalibration of instruments in service is recommended every 12 months."),
    ("atex", "Use in explosive atmospheres",
     "Standard catalogue products are not approved for hazardous areas. ATEX and IECEx certified versions of the pressure transmitters and electric actuators are available for Zone 1 and Zone 2 and carry the suffix /EX. Install them with certified barriers and follow the control drawing supplied with the unit."),
    ("material-certificates", "Material certificates",
     "An inspection certificate 3.1 according to EN 10204 lists the heat number and chemical analysis of pressure-bearing parts. It must be requested when ordering, because traceability cannot be reconstructed after shipment. A declaration of compliance 2.1 is free of charge on request."),
    ("food-contact", "Food-contact compliance",
     "Stainless steel pumps and PTFE-lined meters use wetted materials that comply with EC 1935/2004 and FDA 21 CFR 177. Elastomers must be ordered in the food-grade compound, identified by the suffix /FG. Cast iron and hard-rubber-lined products are not suitable for foodstuffs."),
    ("rohs-reach", "RoHS and REACH statements",
     "All electronic products comply with the RoHS directive on restricted substances. Brass fittings contain more than 0.1% lead and are declared as containing a substance of very high concern under REACH. Current declarations can be downloaded from the product page."),
    ("repair-service", "Repair service and turnaround",
     "Send faulty equipment to the service centre with the repair form. A cost estimate is issued within three working days of receipt and the repair is completed within ten working days of your approval. If the repair would cost more than 60% of the price of a new unit, replacement is recommended."),
    ("loan-units", "Loan units during repair",
     "For drives and controllers a loan unit can be shipped within 24 hours so that the plant keeps running while yours is repaired. The loan is free for 30 days under a service contract; otherwise a weekly rental applies."),
    ("commissioning", "On-site commissioning service",
     "A field engineer can attend site to check the installation, set parameters, run the equipment under load and train operators. Book at least two weeks ahead. The visit is charged per day plus travel, and a signed commissioning report extends the warranty on drives to 36 months."),
    ("training", "Training courses",
     "Two-day courses on drive commissioning and on controller programming run monthly at the training centre and can also be delivered at customer premises for groups of up to eight. Participants receive a certificate and the course material on a USB stick."),
    ("support-hours", "Technical support hours",
     "The support line is staffed Monday to Friday from 07:30 to 17:30 Central European Time. Outside those hours an emergency number is available to customers with a service contract, with a call-back within two hours."),
    ("spare-parts", "Availability of spare parts",
     "Spare parts remain available for at least ten years after a product is withdrawn from sale. When a product is discontinued, a last-time-buy notice is published twelve months in advance together with the recommended successor."),
    ("disposal", "Disposal of old equipment",
     "Electrical products must not be thrown away with general waste. Return end-of-life drives, controllers and sensors to us free of charge under the take-back scheme, or hand them to a licensed electronics recycler. Remove batteries first and dispose of them separately."),
    ("isolation", "Isolation before maintenance",
     "Before working on a pump or drive, switch off and padlock the isolator, attach a tag with your name and verify the absence of voltage. The DC bus capacitors of a drive stay charged after power is removed; wait five minutes and measure before touching the terminals."),
    ("ppe-dosing", "Protective equipment for handling dosing chemicals",
     "Wear chemical splash goggles, a face shield, gloves rated for the chemical and an apron when disconnecting dosing lines. Relieve the pressure through the bleed valve first. Keep an eyewash station within ten seconds' reach of every chemical dosing point."),
    ("elastomer-storage", "Shelf life of rubber parts",
     "O-rings, diaphragms and seals age even when unused. Store them in the original sealed bag, away from sunlight, heat and ozone sources such as electric motors. Shelf life is five years for EPDM and nitrile and ten years for FKM; check the cure date printed on the bag."),
    ("diaphragm-replacement", "Replacing the metering pump diaphragm",
     "Change the diaphragm every 12 months or 5000 operating hours as preventive maintenance. Remove the liquid end, set the stroke to zero, unscrew the diaphragm anticlockwise and check the cavity behind it for chemical, which would show that it had already split. Tighten the head bolts crosswise to the torque on the label."),
    ("gas-locking", "Gas locking with sodium hypochlorite",
     "Bleach releases gas bubbles that collect in the pump head and stop a small metering pump from dosing even though it keeps stroking. Use a liquid end with an automatic degassing valve, keep the suction line short and flooded, and store the chemical cool and out of sunlight to slow its decomposition."),
]


def articles() -> list[dict]:
    return [passage(f"kb:{key}", "article", title, text) for key, title, text in ARTICLES]


# --------------------------------------------------------------------------- contacts

PEOPLE = [
    # name, role, coverage, focus, office, extension
    ("Ingrid Solheim", "field service engineer", "Norway, Sweden, Denmark and Finland",
     "She specialises in metering pumps and chemical dosing for water treatment", "Bergen", 214),
    ("Tomasz Wieczorek", "applications engineer", "Poland and the Baltic states",
     "He specialises in drives and motor control", "Gdańsk", 331),
    ("Maëlle Kerbrat", "regional sales manager", "France and French-speaking Belgium",
     "She looks after distributors and large pump projects", "Nantes", 118),
    ("Joaquín Etxeberria", "field service engineer", "Spain and Portugal",
     "He specialises in flow measurement and meter verification", "Bilbao", 407),
    ("Dario Benedetti", "sales engineer", "Italy and Ticino",
     "He looks after food and beverage accounts", "Bologna", 152),
    ("Annika Brückner", "key account manager", "Germany and Austria",
     "She looks after customers in the chemical industry", "Leverkusen", 126),
    ("Callum Ferreira-Lang", "technical support team lead", "the United Kingdom and Ireland",
     "He specialises in controllers and operator panels", "Leeds", 509),
    ("Yusuf Demirkan", "regional sales manager", "Turkey and the Gulf states",
     "He looks after desalination and irrigation projects", "Izmir", 173),
    ("Priyanka Raghunathan", "applications engineer", "India and Sri Lanka",
     "She specialises in water and wastewater plants", "Pune", 362),
    ("Kenji Morishita", "distributor manager", "Japan and South Korea",
     "He supports the local distributors with product training and stock planning", "Osaka", 145),
    ("Lucía Villanueva", "sales engineer", "Mexico and Central America",
     "She looks after bottling plants and breweries", "Monterrey", 188),
    ("Rafael Quintanilha", "field service engineer", "Brazil",
     "He specialises in commissioning drives and pump control systems", "Campinas", 421),
    ("Thandiwe Mokoena", "sales engineer", "South Africa, Namibia and Botswana",
     "She looks after mining and mineral processing customers", "Johannesburg", 167),
    ("Harriet Oyelaran", "warranty and returns coordinator", "all regions",
     "She issues return authorisation numbers and decides warranty claims", "Rotterdam", 602),
    ("Bogdan Ilieșcu", "calibration laboratory manager", "all regions",
     "He is responsible for calibration certificates and recalibration of instruments", "Rotterdam", 615),
    ("Soo-ah Bang", "training coordinator", "all regions",
     "She takes bookings for courses and arranges training at customer premises", "Rotterdam", 630),
    ("Mateus Ostrowski", "spare parts desk lead", "all regions",
     "He identifies parts from serial numbers and handles urgent spares orders", "Rotterdam", 641),
    ("Nilufar Rashidova", "export documentation specialist", "all regions",
     "She prepares customs paperwork, certificates of origin and dual-use checks for shipments outside the EU", "Rotterdam", 655),
]


def contacts() -> list[dict]:
    return [
        passage(
            f"contact:{slug(name)}", "contact", f"{name}, {role}",
            f"{name} is the {role} for {coverage}. {focus}. Reach {name.split()[0]} through "
            f"the {office} office, extension {ext}.",
        )
        for name, role, coverage, focus, office, ext in PEOPLE
    ]


# ------------------------------------------------------------------------------- main


def build() -> list[dict]:
    corpus: list[dict] = []
    for part in (
        hx_pumps, dm_pumps, bv_valves, pt_transmitters, ts_sensors, vf_drives, fm_meters,
        controllers, filters, seal_kits, cables, faults, releases, articles, contacts,
    ):
        corpus.extend(part())
    ids = [p["id"] for p in corpus]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise SystemExit(f"duplicate passage ids: {sorted(duplicates)}")
    return corpus


def main() -> None:
    corpus = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="\n") as handle:
        for record in corpus:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    kinds: dict[str, int] = {}
    for record in corpus:
        kinds[record["kind"]] = kinds.get(record["kind"], 0) + 1
    print(f"wrote {len(corpus)} passages to {OUT.name}: {kinds}")


if __name__ == "__main__":
    main()
