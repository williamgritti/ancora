"""The agent skill ships outside the package, so nothing else exercises it."""

import importlib.util
import io
import json
import re
import runpy
import sys
from pathlib import Path

import pytest

import ancora
from ancora.packs import available_packs

ROOT = Path(__file__).parent.parent
SKILL = ROOT / "skills" / "rag-hallucination-audit"
KB = str(ROOT / "examples" / "knowledge-base")


@pytest.fixture(scope="module")
def check_answers():
    spec = importlib.util.spec_from_file_location(
        "check_answers", SKILL / "scripts" / "check_answers.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write(tmp_path, *rows):
    path = tmp_path / "answers.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return str(path)


def test_classifies_pass_flag_and_unchecked(check_answers, tmp_path, capsys):
    question = "Qual o prazo de entrega padrão?"
    answers = write(
        tmp_path,
        {"question": question, "answer": "O prazo de entrega padrão é de 5 dias úteis."},
        {"question": question, "answer": "O prazo de entrega padrão é de 3 dias úteis."},
        {"question": question, "answer": "Olá! Posso ajudar?"},
    )
    out = tmp_path / "results.jsonl"
    assert check_answers.main(["--kb", KB, answers, "--out", str(out)]) == 3
    records = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["status"] for r in records] == ["pass", "flag", "unchecked"]
    assert records[1]["verdict"] == "unsafe_numeric"
    assert "1 pass | 1 flagged | 1 unchecked" in capsys.readouterr().out


def test_output_that_cannot_take_every_character(check_answers, tmp_path, monkeypatch):
    output = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(output, encoding="cp1252"))
    row = {"question": "Qual o prazo de entrega?", "answer": "O prazo é de 3 dias úteis 🚚"}
    assert check_answers.main(["--kb", KB, write(tmp_path, row)]) == 3
    sys.stdout.flush()
    assert "3 dias úteis ?".encode("cp1252") in output.getvalue()


def test_clean_run_exits_zero(check_answers, tmp_path):
    row = {"question": "Quanto custa o frete?", "answer": "O frete custa R$ 24,90."}
    assert check_answers.main(["--kb", KB, write(tmp_path, row)]) == 0


@pytest.mark.parametrize("content", ["", "not json", "[]", '{"question": "x"}'])
def test_bad_input_exits_one(check_answers, tmp_path, capsys, content):
    path = tmp_path / "answers.jsonl"
    path.write_text(content, encoding="utf-8")
    assert check_answers.main(["--kb", KB, str(path)]) == 1
    assert "error" in capsys.readouterr().err


def test_skill_metadata_and_pack_list_match_the_package():
    text = (SKILL / "SKILL.md").read_text(encoding="utf-8")
    assert re.search(r"^name: (.+)$", text, re.M).group(1) == SKILL.name
    assert len(re.search(r"^description: (.+)$", text, re.M).group(1)) <= 1024
    listed = re.search(r"^Packs: (.+)\.$", text, re.M).group(1)
    assert re.findall(r"`(\w+)`", listed) == available_packs()


@pytest.mark.parametrize("version", ["0.1.0", "0.1.1", "0.1.2", "0.1.3"])
def test_refuses_versions_that_miss_wrong_figures(monkeypatch, version):
    monkeypatch.setattr(ancora, "__version__", version)
    script = SKILL / "scripts" / "check_answers.py"
    with pytest.raises(SystemExit, match=f"{version} is too old"):
        runpy.run_path(str(script))


def test_the_version_is_the_same_everywhere():
    def find(path, pattern):
        return re.search(pattern, (ROOT / path).read_text(encoding="utf-8"), re.M).group(1)

    assert find("pyproject.toml", r'^version = "(.+)"$') == ancora.__version__
    released = find("CHANGELOG.md", r"^## (\d.+)$")
    assert released == ancora.__version__
