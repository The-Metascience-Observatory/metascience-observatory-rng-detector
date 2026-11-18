from rngdetect.report.important import HEADING, SECTION, TEXT, add_important, has_important, without_important

README = ("# Title\n\n- one\n\n## Paper\n\nA paper.\n\n## Dataset\n\nValues.\n\n## Run\n\n```\npython replay.py\n```\n\n"
          "**Funding stated.** None in the article.\n")


def test_goes_between_paper_and_the_next_section_once():
    out = add_important(README)
    assert "A paper.\n\n" + SECTION + "\n## Dataset\n" in out
    assert has_important(out) and not has_important(README)
    assert add_important(out) == out                     # idempotent
    assert without_important(out) == README


def test_paper_paragraph_and_no_paper():
    para = "# Title\n\n**Paper.** Someone. \"A title.\"\n\n## Finding\n\nx\n"
    assert "**Paper.** Someone. \"A title.\"\n\n" + SECTION + "\n## Finding\n" in add_important(para)
    kit = "# Kit\n\n## Blocks\n\nrows\n"
    assert add_important(kit) == kit + "\n" + SECTION and has_important(add_important(kit))


def test_copy_elsewhere_or_edited_is_moved_and_replaced():
    at_end = README.rstrip() + "\n\n" + SECTION
    assert not has_important(at_end)
    out = add_important(at_end)
    assert out == add_important(README) and out.count(HEADING) == 1
    assert out.rstrip().endswith("None in the article.")
    assert not has_important(add_important(README).replace("informational purposes", "information"))
    assert "Findings discussed in this README file" in TEXT and "misconduct" in TEXT
