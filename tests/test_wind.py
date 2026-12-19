import pytest

from backend.bench.facts import check_directions
from backend.bench.wind import check, compass, split
from backend.llm import text_evidence
from backend.llm_judge import blocked_claims


def packet(deg, bearing="N", status="present"):
    return {
        "signals": [
            {"id": "wind", "status": status, "direction_deg": deg},
            {"id": "firms_upwind", "status": "present", "nearest": {"bearing": bearing}},
        ]
    }


# Phrases from the confirmation answers that the gate used to replace. Each states the wind correctly,
# or within a few degrees of a sixteen-point sector edge.
CORRECT = [
    (153, "but winds are very light from the south-southeast, so they don't line up"),
    (282, "Winds are light, from the west-northwest, which could carry smoke"),
    (274, "There is a gentle west-northwest breeze."),
    (79, "An east-northeasterly wind is blowing."),
    (280, "Winds are west-northwesterly at roughly 11 mph."),
    (74, "Winds were light from the east-northeast, so the smoke"),
    (281, "Winds at 9 mph from the west-northwest."),
    (308, "A light west-northwest wind."),
    (301, "Winds are light, from the northwest, and it's a hot day."),
    (292, "while winds were brisk from the west-northwest."),
    (105, "A southeasterly breeze is moving air in."),
    (172, "A light wind from the south-southeast."),
    (90, "Winds are light, from the east at about 4 mph."),
    (350, "A north-northwest wind."),
    (351, "while the light wind (4.4 mph) blows from the north, so it isn't clearly upwind"),
    (186, "Winds were from the south, though, so the smoke"),
    (173, "but winds were nearly calm and from the south, so that cluster"),
    (201, "Winds were light from the south-southwest, and there"),
    (263, "Winds were blowing from the west at 17 mph."),
    (109, "Winds are light, from the east-southeast, and six clusters"),
    (356, "A north-northwest wind."),
    (136, "while the wind blows from the southeast, so it isn't clearly upwind"),
    (193, "Winds were very light, from the south-southwest, and one hotspot"),
    (351, "Winds were from the north at 8.2 mph."),
    (90, "the air is coming from the east at about 6 mph."),
    (225, "Light southwest winds are carrying it in."),
]


@pytest.mark.parametrize("deg,text", CORRECT)
def test_correct_wind_directions_pass(deg, text):
    assert check(text, packet(deg)) == []
    assert check_directions(text, packet(deg)) == []


WRONG = [
    (153, "Winds are very light from the north-northwest."),
    (282, "Winds are light, from the east."),
    (90, "the light wind (4.4 mph) blows from the west"),
    (186, "Winds were from the north, though."),
    (0, "Winds are south-southeast at roughly 11 mph."),
    (270, "A light easterly breeze."),
    (180, "Light northeast winds are carrying it in."),
    (45, "Winds were blowing from the southwest at 17 mph."),
]


@pytest.mark.parametrize("deg,text", WRONG)
def test_wrong_wind_directions_fail(deg, text):
    issues = check(text, packet(deg))
    assert [i["check"] for i in issues] == ["direction"]


def test_wind_direction_without_weather_is_unsupported():
    assert check("Winds were from the south.", packet(None, status="unavailable"))


def test_fire_bearings_still_need_the_evidence():
    p = packet(180, bearing="W")
    assert check("Winds were from the south. The nearest hotspot is 20 miles west.", p) == []
    issues = check("Winds were from the south. The nearest hotspot is 20 miles east.", p)
    assert [i["claim"] for i in issues] == ["east"]
    # A sixteen-point name is fine when half of it matches the bearing.
    assert check("The nearest hotspot is 20 miles west-northwest.", p) == []
    assert check("The nearest hotspot is 20 miles east-northeast.", p)


def test_wind_words_are_not_confused_with_smoke_from_elsewhere():
    p = packet(180, bearing="W")
    # "from the west" belongs to the smoke, not the wind, so it is a bearing and W is in the evidence.
    assert check("Winds are light, but smoke from the west is overhead.", p) == []
    assert check("Winds are light, but smoke from the east is overhead.", p)


def test_split_blanks_only_wind_directions():
    issues, rest = split("Winds were from the south. A fire lies west.", packet(180))
    assert issues == []
    assert "south" not in rest and "west" in rest


def test_writer_sees_the_wind_direction_named():
    p = text_evidence(packet(153))
    assert p["signals"][0]["from_direction"] == "south-southeast"
    assert compass(359) == "north" and compass(11.3) == "north-northeast" and compass(281) == "west"
    assert "from_direction" not in text_evidence(packet(None, status="unavailable"))["signals"][0]


def test_gate_does_not_replace_correct_wind_directions():
    evidence = {
        "location": {"name": "Somewhere"},
        "observation": {"aqi": 120, "category": "Unhealthy for Sensitive Groups", "source": "AirNow"},
        **packet(186, bearing="W"),
        "hypotheses": [],
        "open_questions": [],
    }
    assert "direction" not in blocked_claims(evidence, "Winds were from the south, though, so the smoke is unclear.")
    assert "direction" in blocked_claims(evidence, "Winds were from the north, so the smoke is unclear.")
