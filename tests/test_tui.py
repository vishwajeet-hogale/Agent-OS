def test_read_input_keeps_a_pasted_job_description_whole():
    """Regression: each line of a pasted JD was sent as its own answer."""
    from app.ui.tui import PASTE_END, PASTE_START, read_input

    class FakeConsole:
        def __init__(self, first):
            self.first = first

        def input(self, prompt):
            return self.first

    rest = iter(["Requirements:", f"- 3+ years perception{PASTE_END}"])
    got = read_input(FakeConsole(f"{PASTE_START}Perception ML Engineer"), "› ", lambda: next(rest))
    assert got == "Perception ML Engineer\nRequirements:\n- 3+ years perception"

    fenced = iter(["line one", "line two", '"""'])
    assert read_input(FakeConsole('"""'), "› ", lambda: next(fenced)) == "line one\nline two"
    assert read_input(FakeConsole("just one line"), "› ") == "just one line"
