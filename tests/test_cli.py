import builtins

from specdec import cli


class _FakeFile:
    encoding = "utf-8"


class _RaisingConsole:
    file = _FakeFile()

    def print_json(self, text: str) -> None:
        raise UnicodeEncodeError("gbk", "¶", 0, 1, "illegal multibyte sequence")


def test_print_json_payload_falls_back_to_ascii_when_console_write_raises(
    monkeypatch,
) -> None:
    captured: list[str] = []

    def fake_print(text: str) -> None:
        captured.append(text)

    monkeypatch.setattr(cli, "console", _RaisingConsole())
    monkeypatch.setattr(builtins, "print", fake_print)

    cli._print_json_payload({"text": "Cost Function¶"})

    assert captured == ['{"text": "Cost Function\\u00b6"}']
