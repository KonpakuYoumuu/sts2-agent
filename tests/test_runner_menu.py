"""Menu requests the runner sends (no game needed)."""
from agent.harness.runner import Runner

CHAR_SELECT = {"state_type": "menu", "menu_screen": "character_select"}


def test_embark_carries_ascension_zero_by_default():
    req = Runner(None, None)._menu_request(CHAR_SELECT, "embark")
    assert req == {"action": "menu_select", "option": "embark", "ascension": 0}


def test_confirm_carries_chosen_ascension():
    req = Runner(None, None, ascension=5)._menu_request(CHAR_SELECT, "confirm")
    assert req["ascension"] == 5


def test_none_keeps_the_games_own_ascension():
    req = Runner(None, None, ascension=None)._menu_request(CHAR_SELECT, "embark")
    assert "ascension" not in req


def test_only_embark_on_character_select_carries_ascension():
    runner = Runner(None, None)
    assert "ascension" not in runner._menu_request(CHAR_SELECT, "ironclad")
    main = {"state_type": "menu", "menu_screen": "main"}
    assert "ascension" not in runner._menu_request(main, "singleplayer")
