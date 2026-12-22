from app.llm.thinking import ThinkStreamParser, split_thinking


def _run(chunks: list[str]) -> tuple[str, str]:
    p = ThinkStreamParser()
    out = [piece for c in chunks for piece in p.feed(c)] + p.flush()
    think = "".join(t for k, t in out if k == "thinking")
    content = "".join(t for k, t in out if k == "content")
    return think, content


def test_split_separate_field():
    s = split_thinking("The answer is 51.", reasoning="17*3 = 51")
    assert s.thinking == "17*3 = 51"
    assert s.content == "The answer is 51."


def test_split_inline_tags():
    s = split_thinking("<think>\nadd them\n</think>\n\n51")
    assert s.thinking == "add them"
    assert s.content == "51"


def test_split_empty_think_block_dropped():
    s = split_thinking("<think>\n\n</think>\n\nHi there")
    assert s.thinking is None
    assert s.content == "Hi there"


def test_split_orphan_close_tag():
    s = split_thinking("reasoning first</think>answer")
    assert s.thinking == "reasoning first"
    assert s.content == "answer"


def test_split_unterminated_think():
    s = split_thinking("<think>still going")
    assert s.thinking == "still going"
    assert s.content == ""


def test_stream_tags_split_across_chunks():
    think, content = _run(["<th", "ink>plan ", "it</thi", "nk>\n\nDo", "ne"])
    assert think == "plan it"
    assert content == "Done"


def test_stream_empty_block_emits_no_thinking():
    p = ThinkStreamParser()
    out = p.feed("<think>\n") + p.feed("\n</think>\n\n") + p.feed("Hello") + p.flush()
    assert out == [("content", "Hello")]


def test_stream_plain_text_untouched():
    think, content = _run(["Hello ", "world, 3 < 4"])
    assert think == ""
    assert content == "Hello world, 3 < 4"
