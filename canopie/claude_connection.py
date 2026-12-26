"""Modules > Claude connection: how CanoPie reaches Claude, with an API key or the user's Claude login.

One setting for all that asks Claude: Annotate crowns, Outline crowns, the redraw of Find canopy. What is
given here is kept at once (crown_annotator_dialog.save_connection); *Test* says whether it works.
"""
import logging
import subprocess
import tempfile

from PyQt5 import QtCore, QtWidgets

from . import crown_annotator as ca
from . import crown_annotator_dialog as CAD

MODELS_URL = "https://api.anthropic.com/v1/models"
KEYS_PAGE = "https://console.anthropic.com/settings/keys"
TEST_MODEL = "claude-haiku-5-5"          # the login is tested with one word from the cheapest model
_RUNNING = set()                         # tests whose window may be closed before they end


def check(backend, key="", cli=None):
    """(works, what to tell the user). The key: a list of models, which costs nothing. The login: a short
    question, as `claude auth status` does not see that a login has expired."""
    if backend == "api":
        import requests
        try:
            r = requests.get(MODELS_URL, params={"limit": 1}, timeout=20,
                             headers={"x-api-key": key, "anthropic-version": ca.API_VERSION})
        except (requests.RequestException, UnicodeError, ValueError) as e:
            return False, "Anthropic could not be reached: %s" % type(e).__name__
        if r.status_code == 200:
            return True, "The key works. Whether the account has credit shows only with the first picture."
        if r.status_code in (401, 403):
            return False, "Anthropic does not accept this key. Copy it again, or make a new one."
        return False, "Anthropic answered with error %d. Try again in a while." % r.status_code
    if not cli:
        return False, "Claude Code was not found on this computer. Install it, or use an API key."
    try:
        with tempfile.TemporaryDirectory(prefix="canopie_claude_") as td:
            p = subprocess.run([cli, "-p", "--output-format", "json", "--tools", "", "--no-session-persistence",
                                "--strict-mcp-config", "--model", TEST_MODEL], input="Answer with the word OK.",
                               capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=td, timeout=90,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if not p.stdout.strip():
            return False, "Claude Code stopped with an error: %s" % (p.stderr.strip()[:200] or p.returncode)
        ca.read_cli_output(p.stdout)
    except SystemExit:
        return False, "You are not signed in, or the login has expired. Press Sign in."
    except subprocess.TimeoutExpired:
        return False, "Claude Code gave no answer in 90 seconds."
    except (OSError, ValueError, RuntimeError) as e:
        return False, "Claude Code: %s" % str(e)[:200]
    return True, "Your Claude login works."


class _Check(QtCore.QThread):
    told = QtCore.pyqtSignal(object, bool, str)          # (backend, key) tested, works, text

    def __init__(self, backend, key, cli):
        super().__init__()
        self.args = backend, key, cli

    def run(self):
        try:
            ok, text = check(*self.args)
        except Exception as e:
            logging.exception("the connection to Claude was not tested")
            ok, text = False, str(e)[:200]
        self.told.emit(self.args[:2], ok, text)

    @QtCore.pyqtSlot()
    def over(self):                                      # on the UI thread: this object lives there
        self.wait()
        _RUNNING.discard(self)


class ClaudeConnectionDialog(QtWidgets.QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Claude connection")
        self.setMinimumWidth(520)
        self.cli = ca.find_claude_cli()
        self.sign_in = None                              # the terminal of the sign-in
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(CAD._hint("For everything in CanoPie that asks Claude: annotate crowns, outline crowns and "
                                "Find canopy. Kept on this computer as you set it."))

        self.by_key = QtWidgets.QRadioButton("API key: billed per call on your Anthropic account")
        lay.addWidget(self.by_key)
        row = QtWidgets.QHBoxLayout(); row.setContentsMargins(24, 0, 0, 0)
        self.key = QtWidgets.QLineEdit()
        self.key.setEchoMode(QtWidgets.QLineEdit.Password)
        self.key.setPlaceholderText("paste it here: sk-ant-…")
        self.show_key = QtWidgets.QCheckBox("Show")
        self.show_key.toggled.connect(lambda on: self.key.setEchoMode(
            QtWidgets.QLineEdit.Normal if on else QtWidgets.QLineEdit.Password))
        row.addWidget(self.key, 1); row.addWidget(self.show_key)
        lay.addLayout(row)
        page = QtWidgets.QLabel('<a href="%s">Get a key</a>' % KEYS_PAGE)
        page.setOpenExternalLinks(True); page.setContentsMargins(24, 0, 0, 8)
        lay.addWidget(page)

        self.by_login = QtWidgets.QRadioButton("My Claude login (Pro or Max): no API bill, counts against your plan")
        lay.addWidget(self.by_login)
        row = QtWidgets.QHBoxLayout(); row.setContentsMargins(24, 0, 0, 8)
        self.btn_sign_in = QtWidgets.QPushButton("Sign in…")
        self.btn_sign_in.setEnabled(bool(self.cli))
        self.btn_sign_in.setToolTip("Opens a terminal and your browser. Finish the sign-in there; it is then tested here.")
        row.addWidget(self.btn_sign_in)
        row.addWidget(CAD._hint("Needed once, and again when the login expires." if self.cli else
                                "Claude Code was not found on this computer: install it, or use an API key."), 1)
        lay.addLayout(row)

        self.note = QtWidgets.QLabel(); self.note.setWordWrap(True); self.note.setMinimumHeight(36)
        lay.addWidget(self.note)
        row = QtWidgets.QHBoxLayout(); row.addStretch(1)
        self.btn_test = QtWidgets.QPushButton("Test"); self.btn_close = QtWidgets.QPushButton("Close")
        row.addWidget(self.btn_test); row.addWidget(self.btn_close)
        lay.addLayout(row)
        for b in (self.btn_sign_in, self.btn_close):
            b.setAutoDefault(False)

        backend, key = CAD.saved_connection()
        self.key.setText(key)
        (self.by_login if backend == "claude-cli" or (not backend and not key and self.cli) else self.by_key).setChecked(True)
        self.key.textEdited.connect(self._key_edited)
        self.by_key.clicked.connect(self._keep); self.by_login.clicked.connect(self._keep)
        self.btn_sign_in.clicked.connect(self._sign_in)
        self.btn_test.clicked.connect(self.test)
        self.btn_close.clicked.connect(self.accept)
        self._clock = QtCore.QTimer(self); self._clock.setInterval(500)
        self._clock.timeout.connect(self._signed_in)
        self._say("The key is saved. Press Test to see whether it works." if key and self.backend() == "api" else
                  "Press Test to see whether it works.")

    def backend(self):
        return "api" if self.by_key.isChecked() else "claude-cli"

    def _say(self, text, ok=None):
        self.note.setText(text)
        self.note.setStyleSheet("font-weight:bold; color:%s;" % ("#1b7a2f" if ok else "#b3261e") if ok is not None else "")

    def _key_edited(self, *_):
        self.by_key.setChecked(True)
        self._keep()

    def _keep(self, *_):
        CAD.save_connection(self.backend(), self.key.text(), True)
        if self.backend() == "claude-cli":
            self._say("Your Claude login is used. Press Test to see whether it works.")
        elif self.key.text().strip():
            self._say("The key is saved. Press Test to see whether it works.")
        else:
            self._say("No key yet: paste one above.")

    def test(self):
        backend, key = self.backend(), self.key.text().strip()
        self._keep()
        if backend == "api" and not key:
            return
        self._say("Testing…")
        self.btn_test.setEnabled(False)
        t = _Check(backend, key, self.cli)
        _RUNNING.add(t)
        t.told.connect(self._told)
        t.finished.connect(t.over)
        t.start()

    def _told(self, tested, ok, text):
        self.btn_test.setEnabled(True)
        if tested == (self.backend(), self.key.text().strip()):          # else it was changed meanwhile
            self._say(text, ok)

    def _sign_in(self):
        self.by_login.setChecked(True)
        self._keep()
        try:
            self.sign_in = subprocess.Popen([self.cli, "auth", "login"],
                                            creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))
        except OSError as e:
            self._say("The sign-in did not start: %s" % e, False)
            return
        self.btn_sign_in.setEnabled(False)
        self._say("Finish the sign-in in your browser. If it gives you a code, paste it in the terminal that opened.")
        self._clock.start()

    def _signed_in(self):
        if self.sign_in is None or self.sign_in.poll() is None:
            return
        self._clock.stop()
        self.sign_in = None
        self.btn_sign_in.setEnabled(True)
        if self.backend() == "claude-cli":
            self.test()
