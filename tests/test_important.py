from rngdetect.report.important import HEADING, SECTION, TEXT, add_important, has_important, without_important

README = "# Title\n\n## Paper\n\nA paper.\n\n## Run\n\n```\npython replay.py\n```\n\n**Funding stated.** None in the article.\n"


def test_added_at_the_end_once():
    out = add_important(README)
    assert out.endswith("\n\n" + SECTION)
    assert out.startswith(README.rstrip())
    assert has_important(out) and not has_important(README)
    assert add_important(out) == out                     # idempotent


def test_old_or_edited_copy_is_replaced_and_moved_last():
    edited = README.replace("## Paper", HEADING + "\n\nold wording\n\n## Paper")
    out = add_important(edited)
    assert out.count(HEADING) == 1 and has_important(out) and "old wording" not in out
    assert not has_important(README.rstrip() + "\n\n## Important\n\nchanged text\n")


def test_without_important_gives_the_write_up():
    assert without_important(add_important(README)) == README
    assert "Findings discussed in this README file" in TEXT and "misconduct" in TEXT
