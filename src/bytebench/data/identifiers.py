"""T1: synthetic Indian-format identifiers in English and Hinglish carrier sentences.

The IDs are random, so no model can have memorized them, and the gold answer is exact.
"""

from __future__ import annotations

import random
import string
from typing import Callable

from ..schema import Example

DIGITS = string.digits
UPPER = string.ascii_uppercase


def _d(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(DIGITS) for _ in range(n))


def _u(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(UPPER) for _ in range(n))


# --- ID formats: slot -> list of (format name, generator) ---------------------------------

def _order_flipkart(rng):
    return "OD" + rng.choice("123456789") + _d(rng, 17)


def _order_amazon(rng):
    return f"{rng.choice(['402', '403', '404', '405', '406', '407', '408'])}-{_d(rng, 7)}-{_d(rng, 7)}"


def _pin(rng):
    return rng.choice("12345678") + _d(rng, 5)


def _phone_plain(rng):
    return rng.choice("6789") + _d(rng, 9)


def _phone_spaced(rng):
    p = _phone_plain(rng)
    return f"{p[:5]} {p[5:]}"


def _phone_intl(rng):
    p = _phone_plain(rng)
    return f"+91 {p[:5]} {p[5:]}"


BANKS = ["SBIN", "HDFC", "ICIC", "UTIB", "PUNB", "BARB", "KKBK", "CNRB", "UBIN", "IDIB"]


def _ifsc(rng):
    tail = "".join(rng.choice(DIGITS + UPPER) if rng.random() < 0.2 else rng.choice(DIGITS) for _ in range(6))
    return rng.choice(BANKS) + "0" + tail


STATES = ["KA", "MH", "DL", "TN", "UP", "WB", "GJ", "RJ", "TS", "KL", "HR", "PB"]


def _vehicle_parts(rng):
    return rng.choice(STATES), _d(rng, 2), _u(rng, rng.choice([1, 2])), _d(rng, 4)


def _vehicle_spaced(rng):
    return " ".join(_vehicle_parts(rng))


def _vehicle_compact(rng):
    return "".join(_vehicle_parts(rng))


def _vehicle_hyphen(rng):
    return "-".join(_vehicle_parts(rng))


def _pnr(rng):
    return rng.choice("123456789") + _d(rng, 9)


NAMES = ["rahul", "priya", "amit", "neha", "arjun", "kavya", "rohan", "sneha", "vikas", "pooja",
         "aditya", "ananya", "karan", "isha", "manish", "divya", "suresh", "meera", "nikhil", "tanvi"]
UPI_HANDLES = ["okaxis", "oksbi", "okhdfcbank", "okicici", "ybl", "paytm", "ibl", "axl"]


def _upi(rng):
    name = rng.choice(NAMES)
    style = rng.random()
    if style < 0.4:
        name += _d(rng, rng.choice([2, 3, 4]))
    elif style < 0.7:
        name += "." + rng.choice(NAMES)[: rng.choice([1, 2, 5])]
    return f"{name}@{rng.choice(UPI_HANDLES)}"


def _model_a(rng):  # e.g. WH-1000XM5
    return f"{_u(rng, 2)}-{_d(rng, 4)}{_u(rng, 2)}{_d(rng, 1)}"


def _model_b(rng):  # e.g. UA43T5450/XL
    return f"{_u(rng, 2)}{_d(rng, 2)}{_u(rng, 1)}{_d(rng, 4)}/{_u(rng, 2)}"


def _model_c(rng):  # e.g. RMX3741
    return f"{_u(rng, 3)}{_d(rng, 4)}"


def _model_d(rng):  # e.g. B09-KX2.1
    return f"{_u(rng, 1)}{_d(rng, 2)}-{_u(rng, 2)}{_d(rng, 1)}.{_d(rng, 1)}"


def _tracking(rng):  # India Post style, e.g. EE123456789IN
    return f"{_u(rng, 2)}{_d(rng, 9)}IN"


FORMATS: dict[str, list[tuple[str, Callable[[random.Random], str]]]] = {
    "order ID": [("flipkart", _order_flipkart), ("amazon", _order_amazon)],
    "PIN code": [("pin", _pin)],
    "phone number": [("plain", _phone_plain), ("spaced", _phone_spaced), ("intl", _phone_intl)],
    "IFSC code": [("ifsc", _ifsc)],
    "vehicle number": [("spaced", _vehicle_spaced), ("compact", _vehicle_compact), ("hyphen", _vehicle_hyphen)],
    "PNR number": [("pnr", _pnr)],
    "UPI ID": [("upi", _upi)],
    "model number": [("a", _model_a), ("b", _model_b), ("c", _model_c), ("d", _model_d)],
    "tracking number": [("indiapost", _tracking)],
}

# --- Carrier sentences: (language, template). {X} is the ID. --------------------------------

TEMPLATES: dict[str, list[tuple[str, str]]] = {
    "order ID": [
        ("hinglish", "Mera order {X} abhi tak deliver nahi hua, please jaldi check karo."),
        ("hinglish", "Order {X} ka refund ₹{amount} kab tak aayega?"),
        ("hinglish", "Hi, order no. {X} cancel karna hai, galti se place ho gaya."),
        ("english", "My order {X} was delivered damaged on {date}. Please arrange a replacement."),
        ("english", "Can you share the invoice for order {X}? I paid ₹{amount}."),
    ],
    "PIN code": [
        ("hinglish", "Delivery address ka PIN code {X} hai, {city} mein."),
        ("hinglish", "Mera pincode {X} hai, yahan COD milega kya?"),
        ("english", "Is delivery available for PIN code {X} near {city}?"),
        ("english", "Please change the PIN code on my address to {X}."),
    ],
    "phone number": [
        ("hinglish", "Delivery boy ko {X} pe call karne bolo, main ghar pe hoon."),
        ("hinglish", "Mera naya number {X} hai, OTP ispe bhejo."),
        ("english", "Please update my contact number to {X} for order updates."),
        ("english", "Call me on {X} after {time} today."),
    ],
    "IFSC code": [
        ("hinglish", "Refund ke liye IFSC code {X} hai, branch {city}."),
        ("hinglish", "Bhai ₹{amount} bhej do, IFSC {X} hai."),
        ("english", "Please transfer ₹{amount} to my account, IFSC {X}."),
        ("english", "The IFSC code of my {city} branch is {X}."),
    ],
    "vehicle number": [
        ("hinglish", "Gaadi number {X} wali cab abhi tak nahi aayi."),
        ("hinglish", "Parking mein {X} wali car galat jagah khadi hai."),
        ("english", "My car {X} was parked outside the mall on {date}."),
        ("english", "The driver of vehicle {X} cancelled my ride."),
    ],
    "PNR number": [
        ("hinglish", "Mera PNR {X} hai, ticket confirm hua kya?"),
        ("hinglish", "PNR {X} ka chart prepare hua ya nahi?"),
        ("english", "Please check the status of PNR {X} for the {date} train."),
        ("english", "I want to cancel the ticket with PNR {X}."),
    ],
    "UPI ID": [
        ("hinglish", "Paise {X} pe bhej do, ₹{amount}."),
        ("hinglish", "Refund mere UPI {X} pe kar dena."),
        ("english", "My UPI ID is {X}, please send the refund there."),
        ("english", "Send ₹{amount} to {X} before {time}."),
    ],
    "model number": [
        ("hinglish", "Mujhe {X} model wala {product} chahiye, original wala."),
        ("hinglish", "{product} ka model {X} hai, warranty mein hai kya?"),
        ("english", "Is the {product} with model number {X} in stock?"),
        ("english", "I bought the {product} {X} on {date}, but it stopped working."),
    ],
    "tracking number": [
        ("hinglish", "Courier ka tracking number {X} hai, status update nahi ho raha."),
        ("hinglish", "Parcel {X} {city} mein atka hua hai kya?"),
        ("english", "Please track consignment {X} sent from {city} on {date}."),
        ("english", "The tracking number {X} shows no movement since {date}."),
    ],
}

CITIES = ["Pune", "Indore", "Lucknow", "Kochi", "Jaipur", "Bhopal", "Nagpur", "Surat", "Patna", "Mysuru"]
PRODUCTS = ["headphones", "charger", "TV", "phone", "trimmer", "speaker", "router", "power bank"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _fillers(rng: random.Random) -> dict[str, str]:
    return {
        "amount": f"{rng.randint(1, 49)},{rng.choice(['499', '999', '299', '000', '750'])}",
        "date": f"{rng.randint(1, 28)} {rng.choice(MONTHS)}",
        "time": f"{rng.randint(1, 11)} pm",
        "city": rng.choice(CITIES),
        "product": rng.choice(PRODUCTS),
    }


def generate_identifiers(n: int, seed: int = 13) -> list[Example]:
    """Generate ``n`` clean T1 items, balanced over slots. Every span is unique and occurs once."""
    rng = random.Random(seed)
    slots = list(FORMATS)
    seen: set[str] = set()
    out: list[Example] = []
    i = 0
    while len(out) < n:
        slot = slots[i % len(slots)]
        i += 1
        fmt_name, gen = rng.choice(FORMATS[slot])
        span = gen(rng)
        if span in seen:
            continue
        lang, template = rng.choice(TEMPLATES[slot])
        left_t, right_t = template.split("{X}")
        fill = _fillers(rng)
        left, right = left_t.format(**fill), right_t.format(**fill)
        if (left + span + right).count(span) != 1:
            continue
        seen.add(span)
        out.append(
            Example(
                id=f"t1-{len(out):05d}",
                task="t1_identifiers",
                slot=slot,
                left=left,
                span=span,
                right=right,
                canonical=span,
                meta={"format": fmt_name, "lang": lang, "template": template},
            )
        )
    return out
