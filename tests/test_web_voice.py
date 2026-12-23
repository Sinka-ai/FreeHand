"""The Tauri voice bridge is the only microphone boundary. Browser tests never record audio."""
from __future__ import annotations

import pytest

import browser_ui as ui
import test_web_timeline as timeline

page = timeline.page


def fake_voice(page):
    page.eval("""window.calls = [];
      setupVoice(async (action, id, update) => {
        calls.push([action, id]);
        if (action === 'start') {
          window.partial = update;
          update({listening: true, text: 'Привет <b>', level: 0.4});
          return new Promise(resolve => window.finishVoice = text => resolve({text}));
        }
      });
      input.focus(); input.value = 'До замена после'; grow(); input.setSelectionRange(3, 9);""")


def test_dictation_is_desktop_only_and_replaces_selection_once_without_sending(page):
    assert page.eval("$('voice').hidden")
    fake_voice(page)
    ui.click(page, "#voice")
    assert page.eval("$('voice-preview').textContent") == 'Привет <b>'
    assert not page.eval("$('voice-preview').querySelector('b') !== null")
    assert page.eval("input.value === drafts[draftKey()] && input.value === 'До замена после'")
    page.eval("input.focus()")
    ui.key(page, "Enter")
    assert page.eval("calls[1][0] === 'finish' && calls[0][1] === calls[1][1]")
    page.eval("finishVoice('привет')")
    page.wait_for("!view.voice")
    assert page.eval("input.value") == 'До привет после'
    assert page.eval("input.selectionStart") == len('До привет')
    assert page.eval("drafts[draftKey()] === input.value && $('voice-preview').hidden && !view.session")
    page.eval("document.execCommand('undo')")
    assert page.eval("input.value") == 'До замена после'


@pytest.mark.parametrize('action', ['escape', 'switch', 'button'])
def test_voice_cancel_rejects_late_updates_even_during_an_agent_turn(page, action):
    fake_voice(page)
    page.eval("view.state = {busy:true}")
    ui.key(page, 'd', modifiers=10)
    page.wait_for("view.voice?.listening")
    if action == 'escape':
        ui.key(page, 'Escape')
    elif action == 'switch':
        page.eval('clearSession()')
    else:
        ui.click(page, '#voice-cancel')
    assert page.eval("!view.voice && !view.state?.stopping && calls[1][0] === 'cancel'")
    page.eval("partial({listening: true, text: 'late'}); finishVoice('late')")
    assert page.eval("input.value === 'До замена после' && $('voice-preview').textContent === ''")


def test_voice_download_requires_consent_and_does_not_open_microphone_after_install(page):
    page.eval("""window.calls = [];
      setupVoice(async (action, id, update) => {
        calls.push(action);
        if (action === 'start') return {missing:true};
        if (action === 'install') { update({percent:43}); return new Promise(r => window.done = r); }
      });""")
    ui.click(page, '#voice')
    page.wait_for('dialog.open')
    assert '251 MB' in page.eval('dialog.textContent')
    ui.key(page, 'Escape')
    page.wait_for('!view.voice')
    assert page.eval('calls') == ['start']
    ui.click(page, '#voice')
    page.wait_for('dialog.open')
    ui.click(page, '#dialog .btn.ink')
    page.wait_for("$('voice-state').textContent.includes('43%')")
    page.eval('done({installed:true})')
    page.wait_for('!view.voice')
    assert page.eval('calls') == ['start', 'start', 'install']
    assert page.eval("!$('voice').disabled && $('voice-track').hidden")


def test_microphone_failure_preserves_draft_and_allows_retry(page):
    page.eval("""setupVoice(async () => { throw new Error('No microphone'); });
      input.value = 'Оставить'; grow();""")
    ui.click(page, '#voice')
    page.wait_for("$('toasts').textContent.includes('No microphone')")
    assert page.eval("!view.voice && input.value === 'Оставить' && !$('voice').disabled")


def test_mic_button_finishes_at_caret_and_keeps_adjacent_punctuation(page):
    fake_voice(page)
    page.eval("input.value = 'Привет!'; grow(); input.setSelectionRange(6, 6)")
    ui.click(page, '#voice')
    page.wait_for('view.voice?.listening')
    assert page.eval("!$('send').getClientRects().length && !$('voice-meter').getClientRects().length")
    page.call('Emulation.setEmulatedMedia', {
        'features': [{'name': 'prefers-reduced-motion', 'value': 'no-preference'}]})
    page.wait_for("$('voice-meter').getClientRects().length > 0")
    ui.click(page, '#voice')
    assert page.eval("calls[1][0] === 'finish' && $('voice').disabled")
    page.eval("finishVoice(' мир ')")
    page.wait_for('!view.voice')
    assert page.eval('input.value') == 'Привет мир!'
    assert page.eval("input.selectionStart === 10 && $('send').getClientRects().length > 0")


def test_silence_never_deletes_selected_text_or_submits_draft(page):
    fake_voice(page)
    ui.click(page, '#voice')
    page.wait_for('view.voice?.listening')
    page.eval("send(); finishVoice(' ')")
    page.wait_for('!view.voice')
    assert page.eval("$('toasts').textContent.includes('No speech detected') && !view.session")
    assert page.eval("input.value === 'До замена после' && drafts[draftKey()] === input.value")
