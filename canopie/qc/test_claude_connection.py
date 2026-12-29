"""Modules > Claude connection: the key is kept as typed, the test says what is wrong, the sign-in is followed by a test."""
import json
import subprocess
import sys
import types

import pytest
from PyQt5 import QtCore, QtTest, QtWidgets

from .. import claude_connection as CC
from .. import crown_annotator as ca
from .. import crown_annotator_dialog as CAD

pytestmark = [pytest.mark.polygons]


@pytest.fixture
def store(qapp, own_settings, monkeypatch):
    monkeypatch.setattr(ca, "find_claude_cli", lambda: "claude-for-tests")
    return QtCore.QSettings(*own_settings)


def _wait(qapp, until, sec=10):
    for _ in range(int(sec / 0.02)):
        qapp.processEvents()
        if until():
            return True
        QtTest.QTest.qWait(20)
    return False


def test_a_pasted_key_is_kept_without_any_other_click(store):
    d = CC.ClaudeConnectionDialog()
    assert d.backend() == "claude-cli"                      # nothing saved, Claude Code is there
    QtTest.QTest.keyClicks(d.key, " sk-abc ")
    assert d.backend() == "api" and CAD.saved_connection(store) == ("api", "sk-abc")
    d.reject()
    again = CC.ClaudeConnectionDialog()
    assert (again.backend(), again.key.text()) == ("api", "sk-abc")
    again.by_login.click()
    assert CAD.saved_connection(store) == ("claude-cli", "sk-abc")      # the key is there when one goes back to it
    again.by_key.click(); again.key.clear(); again._key_edited()
    assert CAD.saved_connection(store) == ("api", "")


@pytest.mark.parametrize("status, works, words", [(200, True, "works"), (401, False, "does not accept"), (529, False, "529")])
def test_the_key_is_tested_with_a_free_call(monkeypatch, status, works, words):
    import requests
    asked = []
    monkeypatch.setattr(requests, "get", lambda url, **k: asked.append((url, k["headers"]["x-api-key"])) or
                        types.SimpleNamespace(status_code=status))
    ok, text = CC.check("api", "sk-abc")
    assert ok is works and words in text and asked == [("https://api.anthropic.com/v1/models", "sk-abc")]


def test_an_expired_login_is_told_as_one(monkeypatch):
    def answer(data):
        monkeypatch.setattr(subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout=json.dumps(data), stderr="", returncode=0))
        return CC.check("claude-cli", cli="claude")
    ok, text = answer({"is_error": True, "result": "Failed to authenticate: this login reached its time limit"})
    assert not ok and "Sign in" in text
    assert answer({"is_error": False, "result": "OK"})[0] is True
    assert CC.check("claude-cli", cli=None)[0] is False


def test_the_sign_in_is_followed_by_a_test(store, qapp, monkeypatch):
    monkeypatch.setattr(CC, "check", lambda backend, key, cli: (True, "tested " + backend))
    real, ran = subprocess.Popen, []
    monkeypatch.setattr(CC.subprocess, "Popen", lambda cmd, **k: ran.append(cmd) or real([sys.executable, "-c", "pass"]))
    d = CC.ClaudeConnectionDialog()
    d.by_key.click()
    d.btn_sign_in.click()
    assert ran == [["claude-for-tests", "auth", "login"]] and "browser" in d.note.text()
    assert _wait(qapp, lambda: d.note.text() == "tested claude-cli") and d.btn_sign_in.isEnabled()
    assert _wait(qapp, lambda: not CC._RUNNING)


def test_open_windows_follow_what_is_set(store, synthetic_project, monkeypatch):
    pt = synthetic_project
    monkeypatch.setattr(CAD.CrownAnnotateDialog, "_project_file", lambda self: None)
    dlg = pt._crown_annotate_dialog = CAD.CrownAnnotateDialog(pt)
    assert dlg.sec_claude._title == "Claude: Sonnet 5.6, your Claude login"

    def paste(self):
        self.key.setText("sk-new"); self._key_edited()
    monkeypatch.setattr(CC.ClaudeConnectionDialog, "exec_", paste)
    try:
        dlg.sec_claude.set_open(True)
        dlg.btn_connect.click()
        assert dlg.sec_claude._title == "Claude: Sonnet 5.6, API key saved" and CAD.saved_connection(store) == ("api", "sk-new")
        assert "Claude connection" in pt.claudeConnectionAct.text()
    finally:
        dlg.close()
        pt._crown_annotate_dialog = None
