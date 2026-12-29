"""Headless render of the Streamlit app (no browser, no credentials needed)."""
from streamlit.testing.v1 import AppTest

from tests.conftest import ROOT


def test_app_renders_all_tabs_without_credentials(seeded):
    at = AppTest.from_file(str(ROOT / "ui" / "streamlit_app.py"), default_timeout=120)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.tabs) == 13  # 6 top-level + 3 log tabs in Progress + 4 inside "Under the hood"
    assert at.selectbox(key="who").value in {"priya", "marcus", "lena"}
    # switch persona and re-render
    at.selectbox(key="who").set_value("marcus").run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("marcus" in c.value for c in at.caption)


def test_add_a_person_creates_a_profile_and_selects_it(seeded):
    from app import db

    at = AppTest.from_file(str(ROOT / "ui" / "streamlit_app.py"), default_timeout=120)
    at.run()
    at.selectbox(key="who").set_value("__new__").run()
    assert not at.exception, [e.value for e in at.exception]
    at.text_input[0].input("Sam Lee")
    at.multiselect[0].set_value(["sesame"])
    at.button[0].click().run()  # "Create profile"
    assert not at.exception, [e.value for e in at.exception]
    assert at.selectbox(key="who").value == "sam-lee"
    prof = db.get_profile("sam-lee")
    assert prof["food_allergies"] == ["sesame"]
    assert prof["equipment"] == ["bodyweight", "mat"]


def test_chat_opens_from_the_floating_button_and_closes_again(seeded):
    at = AppTest.from_file(str(ROOT / "ui" / "streamlit_app.py"), default_timeout=120)
    at.run()
    assert not at.sidebar.selectbox  # no left panel any more
    assert not any(b.key == "chat-close" for b in at.button)
    at.button(key="chat-fab").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any(b.key == "chat-close" for b in at.button)
    assert not any(b.key == "chat-fab" for b in at.button)
    at.button(key="chat-close").click().run()
    assert any(b.key == "chat-fab" for b in at.button)


def test_new_person_sees_the_welcome_and_seeded_person_sees_activity(seeded):
    from app import db

    db.upsert_user("newbie", "New Bie", {})
    at = AppTest.from_file(str(ROOT / "ui" / "streamlit_app.py"), default_timeout=120)
    at.run()
    at.selectbox(key="who").set_value("marcus").run()
    html = " ".join(m.value for m in at.markdown)
    assert "Recent activity" in html and "Welcome to SattvaAI" not in html
    at.selectbox(key="who").set_value("newbie").run()
    assert not at.exception, [e.value for e in at.exception]
    html = " ".join(m.value for m in at.markdown)
    assert "Welcome to SattvaAI" in html and "Recent activity" not in html


def test_wrapped_steps_through_the_slides(seeded):
    at = AppTest.from_file(str(ROOT / "ui" / "streamlit_app.py"), default_timeout=120)
    at.run()
    at.selectbox(key="who").set_value("marcus").run()
    assert any("that's a wrap" in m.value for m in at.markdown)
    for _ in range(3):
        at.button(key="wrap-next").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("wr-rest" in m.value or "wr-food" in m.value or "wr-move" in m.value for m in at.markdown)
