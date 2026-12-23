"""Conversation navigation and nested scrolling in a real browser, without model calls."""
from __future__ import annotations

import json
import threading

import pytest

import test_web_e2e as e2e
from browser_ui import click
from freehand import server, session


@pytest.fixture()
def page(tmp_path, isolated_home, chrome_binary):
    page = e2e.CDPPage(chrome_binary)
    httpd, hub = server.make_server(tmp_path, 0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        page.navigate(server.address(httpd, hub))
        page.wait_for("Boolean(view.overview) && document.querySelector('#log .welcome') !== null")
        page.call("Emulation.setEmulatedMedia", {"features": [{"name": "prefers-reduced-motion", "value": "reduce"}]})
        yield page
        assert not page.exceptions
    finally:
        page.close()
        httpd.shutdown()
        httpd.server_close()


def history(count):
    events = []
    for i in range(count):
        at = 1732500000 + i * 120
        events.extend([
            {"type": "user", "n": i, "at": at, "text": f"问题 {i + 1} <img src=x onerror=alert(1)>"},
            {"type": "assistant", "at": at + 1, "text": "\n\n".join([f"Answer {i + 1}"] * 8)},
            {"type": "turn_end", "at": at + 2, "status": "done"},
        ])
    return events


def draw(page, events):
    page.eval(f"drawHistory({json.dumps(events)})")
    turns = sum(1 for event in events if event.get("type") == "user" and not event.get("queued"))
    # a single turn has no rail beside it (nothing to navigate between); the rail of several is drawn a frame on
    page.wait_for("!document.querySelector('.timeline').hidden" if turns > 1
                  else f"document.querySelectorAll('#log > .you').length === {turns}")
    if turns < 2:                                         # the same frame the rail would have been drawn in
        page.eval("new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => done(true))))")


def hover(page, selector):
    x, y = page.eval("(() => { const r = document.querySelector(" + json.dumps(selector)
                     + ").getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; })()")
    page.call("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y})


def test_turn_previews_jump_follow_scroll_and_clear(page):
    draw(page, history(4))
    page.wait_for("document.querySelectorAll('.timeline-mark').length === 4")
    assert page.eval("document.querySelector('.timeline-mark[aria-current]').dataset.start") == "3"
    hover(page, '.timeline-mark[data-start="1"]')
    page.wait_for("!document.querySelector('.timeline-preview').hidden")
    assert "2 of 4" in page.eval("document.querySelector('.timeline-meta').textContent")
    assert "问题 2 <img" in page.eval("document.querySelector('.timeline-title').textContent")
    assert "2024" in page.eval("document.querySelector('.timeline-meta').textContent")
    assert not page.eval("document.querySelector('.timeline-preview img')")
    page.eval("document.querySelector('.timeline-mark[data-start=\"1\"]').click()")
    page.wait_for("document.querySelector('.timeline-mark[aria-current]').dataset.start === '1'")
    assert page.eval("!view.stuck && document.querySelector('.timeline-preview').hidden")
    assert page.eval("Math.abs(log.children[2].getBoundingClientRect().top - log.getBoundingClientRect().top) < 70")
    top = page.eval("log.scrollTop")
    page.eval("show({type:'text', delta:'Text arriving while reading an older turn'}); scheduleRender()")
    page.wait_for("!view.pendingRender")
    assert page.eval("log.scrollTop") == top
    page.eval("toBottom()")
    page.wait_for("document.querySelector('.timeline-mark[aria-current]').dataset.start === '3'")
    # A replayed echo is not another navigation point; another message with the same text is.
    page.eval("show({type:'user', n:3, text:'duplicate'}); show({type:'user', n:4, text:'duplicate'})")
    page.wait_for("document.querySelectorAll('.timeline-mark').length === 5")
    draw(page, history(2))  # rewinding or switching sessions replaces, rather than appends to, the rail
    page.wait_for("document.querySelectorAll('.timeline-mark').length === 2")
    hover(page, '.timeline-mark[data-start="0"]')
    page.eval("clearSession()")
    page.wait_for("document.querySelector('.timeline').hidden && document.querySelector('.timeline-preview').hidden")


def draw_long_reply(page):
    page.call("Emulation.setEmulatedMedia", {
        "features": [{"name": "prefers-reduced-motion", "value": "no-preference"}]})
    events = history(3)
    events[-2]["text"] = "A long reply.\n\n" * 140
    draw(page, events)


@pytest.mark.parametrize("position", ["before", "after"])
def test_last_turn_jump_finishes_when_an_image_loads_mid_scroll(page, position):
    draw_long_reply(page)
    # Start the image request on the way up, independent of the browser's lazy loading threshold.
    page.eval(f"window.chart = new Image(); log.querySelector('.you[data-n=\"2\"]').{position}(chart)")
    page.eval("""
      window.target = log.querySelector('.you[data-n="2"]');
      window.offset = () => target.getBoundingClientRect().top - log.getBoundingClientRect().top;
      log.addEventListener('scroll', function loadChart() {
        if (fromBottom() < 300) return;
        log.removeEventListener('scroll', loadChart);
        chart.src = document.createElement('canvas').toDataURL();
      });
    """)
    click(page, '.timeline-mark:last-child')
    page.wait_for("chart.naturalHeight > 0")
    page.wait_for("Math.abs(offset() - 16) < 2", timeout=3)
    assert page.eval("document.activeElement === target && !view.stuck")


def test_wheel_interrupts_a_timeline_jump(page):
    draw_long_reply(page)
    page.eval("""
      log.addEventListener('scroll', function interrupt() {
        if (fromBottom() < 300) return;
        log.removeEventListener('scroll', interrupt);
        log.dispatchEvent(new WheelEvent('wheel', {deltaY: 100}));
        window.interrupted = log.scrollTop;
      });
    """)
    click(page, '.timeline-mark:last-child')
    page.wait_for("window.interrupted > 0")
    page.eval("new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => done(true))))")
    assert page.eval("log.scrollTop === interrupted && document.activeElement.getBoundingClientRect().top < 0")


def test_long_chat_groups_preview_list_keyboard_and_mobile(page):
    draw(page, history(143))
    page.wait_for("document.querySelector('.timeline-mark[aria-current]')?.dataset.start === '142'")
    # A compact column: earlier turns fold into equal bars from the start, the latest keep their own dots.
    marks = page.eval("[...document.querySelectorAll('.timeline-mark')].map(m => "
                      "[m.classList.contains('group'), +m.dataset.start, +m.dataset.end])")
    bars = [m for m in marks if m[0]]
    size = bars[0][2] - bars[0][1] + 1
    assert size > 1 and all(m[2] - m[1] + 1 == size for m in bars)
    assert marks[:len(bars)] == bars and bars[0][1] == 0
    assert [m[1] for m in marks[len(bars):]] == list(range(len(bars) * size, 143))
    assert len(marks) - len(bars) >= 2
    assert page.eval("document.querySelector('.timeline-marks').getBoundingClientRect().height") <= 180
    hover(page, '.timeline-mark[data-start="0"]')
    page.wait_for(f"document.querySelectorAll('.timeline-row').length === {size}")
    assert f"{size} turns" in page.eval("document.querySelector('.timeline-meta').textContent")
    # The preview stays open across the gap, and its own list can scroll.
    hover(page, '.timeline-list')
    page.eval("document.querySelector('.timeline-list').scrollTop = 90")
    assert page.eval("!document.querySelector('.timeline-preview').hidden")
    page.eval(f"document.querySelectorAll('.timeline-row')[{size - 2}].click()")
    hover(page, '#input')
    # Reading inside a folded run lights its bar; the rail does not reshuffle under the reader.
    page.wait_for("document.querySelector('.timeline-mark[aria-current]')?.dataset.start === '0'")
    assert page.eval("document.querySelector('.timeline-mark[aria-current]').classList.contains('group')")
    assert page.eval("document.querySelectorAll('.timeline-mark').length") == len(marks)
    page.eval("document.querySelector('.timeline-mark[aria-current]').focus()")
    e2e._press(page, "End", 35)
    assert page.eval("document.activeElement.dataset.start") == "142"
    e2e._press(page, "Home", 36)
    assert page.eval("document.activeElement.classList.contains('group')")
    e2e._press(page, "ArrowRight", 39)
    assert page.eval("document.activeElement.classList.contains('timeline-row')")
    page.eval("document.dispatchEvent(new KeyboardEvent('keydown', {key:'Escape', isComposing:true}))")
    assert page.eval("!document.querySelector('.timeline-preview').hidden")
    e2e._press(page, "Escape", 27)
    assert page.eval("document.querySelector('.timeline-preview').hidden && "
                     "document.activeElement.classList.contains('timeline-mark')")
    for width, height in [(390, 600), (740, 460)]:
        page.set_viewport(width, height)
        page.eval("document.activeElement.blur()")
        page.wait_for("document.querySelector('.timeline').getBoundingClientRect().bottom <= "
                      "log.getBoundingClientRect().bottom")
        hover(page, '.timeline-mark[aria-current]')
        page.wait_for("!document.querySelector('.timeline-preview').hidden")
        assert page.eval("(() => { const r = document.querySelector('.timeline-preview').getBoundingClientRect();"
                         "return r.left >= 0 && r.right <= innerWidth && r.top >= 0 && r.bottom <= innerHeight; })()")
        assert page.eval("document.documentElement.scrollWidth <= innerWidth")


def work_history():
    events = [{"type": "user", "n": 0, "at": 1732500000, "text": "Run commands"}]
    for i in range(24):
        events.append({"type": "tool", "name": "bash", "args": {"command": f"echo {i}"}, "ok": True,
                       "at": 1732500001 + i, "output": "\n".join(f"output line {k}" for k in range(150))})
    events.extend([{"type": "assistant", "text": "All done", "at": 1732500030},
                   {"type": "turn_end", "at": 1732500031, "status": "done"}])
    return events


def test_work_and_output_have_independent_bounded_scroll_areas(page):
    draw(page, work_history())
    page.eval("document.querySelector('.turn').open = true; document.querySelector('.work').open = true; "
              "document.querySelector('.step').open = true; view.stuck = false; log.scrollTop = 0")
    page.wait_for("document.querySelector('.turn > .body').clientHeight > 0")
    page.eval("new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
    page.eval("view.stuck = false; log.scrollTop = 0")
    assert "Worked for" in page.eval("document.querySelector('.turn > summary').textContent")
    assert page.eval("document.querySelector('.turn > .body').clientHeight") <= 320
    assert page.eval("document.querySelector('.step pre').getBoundingClientRect().height") <= 200
    assert page.eval("document.querySelector('.turn > .body').scrollHeight") > 400
    assert page.eval("document.querySelector('.step pre').scrollHeight") > 2000
    outer_top = page.eval("log.scrollTop")
    x, y = page.eval("(() => { const r = document.querySelector('.step pre').getBoundingClientRect(); "
                     "return [r.left + 50, r.top + 50]; })()")
    wheel = {"type": "mouseWheel", "x": x, "y": y, "deltaX": 0, "deltaY": 180}
    page.call("Input.dispatchMouseEvent", wheel)
    page.wait_for("document.querySelector('.step pre').scrollTop > 0")
    assert page.eval("document.querySelector('.turn > .body').scrollTop") == 0
    assert page.eval("log.scrollTop") == outer_top
    page.eval("document.querySelector('.step pre').scrollTop = 1e6")
    page.call("Input.dispatchMouseEvent", wheel)
    assert page.eval("log.scrollTop") == outer_top
    assert page.eval("document.querySelector('.turn > .body').scrollTop") == 0
    page.eval("document.querySelector('.turn > .body').scrollTop = 1e6")
    assert page.eval("document.querySelector('.turn > .body').scrollTop") > 0
    # The summary remains outside the scrollport, available to collapse it at any inner scroll offset.
    page.eval("document.querySelector('.turn > summary').click()")
    assert not page.eval("document.querySelector('.turn').open")
    page.set_viewport(390, 460)
    page.eval("document.querySelector('.turn').open = true")
    assert page.eval("document.querySelector('.turn > .body').clientHeight") <= 230
    assert page.eval("document.querySelector('.step pre').getBoundingClientRect().height") <= 161


@pytest.mark.parametrize("tool", [False, True])
@pytest.mark.parametrize("distance", [0, 150, 450])
def test_finishing_a_reply_keeps_the_reading_position_or_follows_the_bottom(page, tool, distance):
    draw(page, history(3))
    page.eval("show({type:'user', text:'A long reply', n:3}); show({type:'model_call'})")
    if tool:
        page.eval("show({type:'tool_start', name:'bash', args:{command:'echo ready'}}); "
                  "show({type:'tool_end', ok:true, output:'ready'}); show({type:'model_call'})")
    page.eval("show({type:'text', delta:'One long paragraph.\\n\\n'.repeat(60)}); show({type:'block_end'})")
    page.wait_for("view.text.node.querySelectorAll('p').length === 60 && fromBottom() < 2")
    if distance:
        page.eval(f"log.scrollTop -= {distance}")
        page.wait_for("!view.stuck")
        top = page.eval("window.answer = view.text.node; window.mark = [...answer.querySelectorAll('p')].findIndex("
                        "p => p.getBoundingClientRect().top > log.getBoundingClientRect().top + 40); "
                        "answer.querySelectorAll('p')[mark].getBoundingClientRect().top")
    page.eval("show({type:'turn_end', status:'replied'})")
    if distance:
        assert abs(page.eval("answer.querySelectorAll('p')[mark].getBoundingClientRect().top") - top) < 2
    else:
        assert page.eval("fromBottom() < 2 && view.stuck")


def test_live_output_does_not_drag_reader_back_to_bottom(page):
    page.eval("drawHistory([{type:'user', n:0, text:'Working'}], true); "
              "show({type:'tool_start', name:'bash', args:{command:'long-running command'}}); foldLive(); "
              "for (const d of log.querySelectorAll('details')) d.open = true; "
              "show({type:'tool_output', delta:'line\\n'.repeat(160)})")
    page.wait_for("view.tool.output.clientHeight > 0 && view.tool.output.scrollTop > 0")
    page.eval("view.tool.output.scrollTop = 30; show({type:'tool_output', delta:'more\\n'})")
    assert page.eval("view.tool.output.scrollTop") == 30
    page.eval("view.tool.output.scrollTop = view.tool.output.scrollHeight; "
              "show({type:'tool_output', delta:'tail\\n'})")
    assert page.eval("view.tool.output.scrollHeight - view.tool.output.clientHeight - view.tool.output.scrollTop") < 2
    assert page.eval("document.querySelector('.turn > .body').clientHeight") <= 320


def test_find_uses_original_offsets_when_lowercasing_would_expand_a_letter(page):
    draw(page, [{"type": "user", "n": 0, "text": "Example"},
                {"type": "assistant", "text": "Turkish test: İSTANBUL finalmark"}])
    page.eval("openFind()")
    for query in ("finalmark", "İSTANBUL"):
        page.eval(f"$('findtext').value = {json.dumps(query)}; findMatches()")
        assert page.eval("finder.ranges.map(r => r.toString())") == [query]


def test_find_spans_inline_formatting_but_not_separate_lines_or_paragraphs(page):
    reply = ("Build **release** package. Verify `module` path. Build release package.\n\n"
             "Build **release**\npackage.\n\nBuild release\n\npackage.\n\n**Check** *the* `a.b()` call.\n\n"
             "See [release notes](https://github.com/microsoft/FreeHand) today.")
    draw(page, [{"type": "user", "n": 0, "text": "Instructions"}, {"type": "assistant", "text": reply}])
    page.eval("openFind()")

    def matches(query):
        page.eval(f"$('findtext').value = {json.dumps(query)}; findMatches()")
        return page.eval("finder.ranges.map(r => r.toString())")

    assert matches("build release package") == ["Build release package"] * 2
    assert page.eval("$('findcount').textContent") == "1 of 2"
    page.eval("stepMatch(1)")
    assert page.eval("$('findcount').textContent") == "2 of 2"
    assert matches("Verify module path") == ["Verify module path"]
    assert matches("eck the a.b()") == ["eck the a.b()"]
    assert matches("releasepackage") == []
    assert matches("See release notes today") == ["See release notes today"]


def test_find_reveals_matches_inside_both_scroll_areas(page):
    draw(page, work_history())
    page.eval("openFind(); $('findtext').value = 'output line 149'; findMatches()")
    page.wait_for("finder.ranges.length === 24")
    assert page.eval("""(() => {
      const range = finder.ranges[finder.at], r = range.getBoundingClientRect();
      const output = range.startContainer.parentElement.getBoundingClientRect();
      const work = document.querySelector('.turn > .body').getBoundingClientRect();
      const outer = log.getBoundingClientRect();
      return [output, work, outer].every(b => r.top >= b.top && r.bottom <= b.bottom);
    })()""")


def test_find_searches_the_conversation_that_replaced_the_one_on_screen(page):
    def said(*texts):
        return [{"type": "user", "n": i, "at": 1732500000 + i, "text": text} for i, text in enumerate(texts)]

    def count(expected):
        page.wait_for(f"document.getElementById('findcount').textContent === '{expected}'", timeout=5)

    draw(page, said("a needle here"))
    page.eval("openFind(); $('findtext').value = 'needle'; findMatches()")
    count("1 of 1")
    draw(page, said("nothing to see"))
    count("none")
    draw(page, said("needle one", "needle two"))
    count("1 of 2")
    page.eval("clearSession()")
    count("none")


def test_history_replay_scrolls_only_once(page):
    page.call('Performance.enable')

    def layouts():
        return next(m['value'] for m in page.call('Performance.getMetrics')['metrics'] if m['name'] == 'LayoutCount')

    before = layouts()
    page.eval(f'drawHistory({json.dumps(history(40))})')
    assert layouts() - before < 12
    assert page.eval('fromBottom() < 2')


def long_session(count=75):
    d = session.create(None, interactive=True)
    (d / 'log').mkdir(exist_ok=True)
    with (d / 'log' / 'journal.jsonl').open('w', encoding='utf-8') as journal:
        for i in range(count):
            for event in [dict(kind='user', text=f'Question {i}', ts=1700000000 + i * 10),
                          dict(kind='tool_call', tool='bash', args=json.dumps({'command': f'echo example-{i}'})),
                          dict(kind='tool_result', tool='bash', exit_code=0),
                          dict(kind='assistant', text=f'Answer {i}', ts=1700000005 + i * 10)]:
                journal.write(json.dumps(event) + '\n')
    return d.name


def test_scroll_requests_history_before_the_top_and_keeps_the_reader_visible(page):
    sid = long_session()
    page.eval(f'openSession("{sid}")')
    page.eval("""
        window.first = log.querySelector('.you');
        window.requests = 0;
        window.gate = new Promise(resolve => window.release = resolve);
        const original = window.fetch;
        window.fetch = async (...args) => {
          if (String(args[0]).includes('&before=')) { requests++; await gate; }
          return original(...args);
        };
        log.scrollTop = Math.floor(log.clientHeight / 2);
    """)
    page.wait_for('requests === 1', timeout=2)
    page.eval("log.scrollTop = 0; window.position = first.getBoundingClientRect().top")
    page.wait_for("log.querySelector('.earlier').disabled")
    assert page.eval("first.isConnected && first.getBoundingClientRect().bottom > log.getBoundingClientRect().top")
    page.eval("release()")
    page.wait_for("log.querySelectorAll('.you').length === 64")
    assert page.eval("requests === 1 && first.isConnected")
    assert page.eval("Math.abs(first.getBoundingClientRect().top - position) < 2")


def test_large_history_page_is_reused_without_skipping_or_splitting_turns(page):
    sid = long_session()
    page.eval(f'openSession("{sid}")')
    page.eval("""
        window.requests = 0;
        const original = window.api;
        window.api = async path => {
          const data = await original(path);
          if (path.includes('&before=') && !requests++) {
            const expanded = [];
            for (const ev of data.history) {
              if (ev.type === "assistant") {
                expanded.push({ type: "user", text: "queued", queued: true });
                ev.text += "x".repeat(10000);
              }
              expanded.push(ev);
            }
            data.history = expanded;
          }
          return data;
        };
        window.first = log.querySelector('.you');
        log.scrollTop = 0;
        window.anchorY = first.getBoundingClientRect().top;
    """)
    page.wait_for("log.querySelector('.you') !== first")
    assert page.eval("log.querySelector('.you').dataset.n === '42' && log.querySelectorAll('.you.queued').length === 1")
    assert page.eval("Math.abs(first.getBoundingClientRect().top - anchorY) < 2")
    page.eval("log.scrollTop = 0")
    page.wait_for("log.querySelector('.you').dataset.n === '41'")
    assert page.eval("requests === 1 && log.querySelector('.earlier').previews.length === 41")
    assert page.eval("loadThrough(0)")
    assert page.eval("requests === 2 && !log.querySelector('.earlier')")
    assert page.eval("[...log.querySelectorAll('.you:not(.queued)')].map(n=>Number(n.dataset.n))") == list(range(75))
    assert page.eval("log.querySelectorAll('.you.queued').length === 32 && view.sent.length === 107")


def test_older_turns_prepend_without_moving_the_reader_or_disturbing_a_live_reply(page):
    sid = long_session()
    page.eval(f'openSession("{sid}")')
    page.wait_for("document.querySelector('.timeline-mark[aria-current]')?.dataset.start === '74'")
    assert page.eval("log.querySelectorAll('.you').length") == 32
    page.eval("setState({...view.state,busy:true}); show({type:'user',text:'Question 75',n:75}); "
              "show({type:'model_call'}); show({type:'text',delta:'Streaming'}); "
              "window.reply = view.text; window.first = log.querySelector('.you'); "
              "window.work = log.querySelector('.turn'); work.open = true; log.scrollTop = 0; "
              "window.startTop = first.getBoundingClientRect().top")
    page.wait_for("log.querySelectorAll('.you').length === 65")
    assert page.eval("Math.abs(first.getBoundingClientRect().top - startTop) < 2")
    assert page.eval("work.isConnected && work.open && reply === view.text && reply.node.isConnected")
    page.eval("show({type:'text',delta:' more'}); show({type:'block_end'})")
    assert page.eval("reply.raw === 'Streaming more' && view.asked.n === 75 && !view.stuck")
    page.eval("document.querySelector('.timeline-mark').click()")
    page.wait_for("document.activeElement?.dataset.n === '0'")
    assert page.eval("[...log.querySelectorAll('.you')].map(n=>Number(n.dataset.n))") == list(range(76))
    assert page.eval("!log.querySelector('.earlier') && view.sent.length === 76")


def test_find_fetches_old_work_and_stale_pages_cannot_overwrite_a_session(page):
    sid = long_session()
    page.eval(f'openSession("{sid}")')
    page.eval("openFind(); $('findtext').value = 'example-0'; findMatches()")
    assert page.eval("finder.ranges.length === 1 && log.querySelector('.step').open")
    page.eval('closeFind()')
    page.eval(f'openSession("{sid}")')
    page.eval("window.originalFetch = fetch; window.requestCount = 0; "
              "window.gate = new Promise(resolve => window.release = resolve); "
              "fetch = async (...args) => {if (String(args[0]).includes('&before=')) {requestCount++; await gate;} "
              "return originalFetch(...args)}; window.more = loadThrough(0); log.querySelector('.earlier').click()")
    assert page.eval('requestCount') == 1
    page.eval(f'openSession("{long_session(1)}")')
    assert not page.eval('release(); more')
    assert page.eval("log.querySelectorAll('.you').length === 1 && !log.querySelector('.earlier')")


def test_up_recalls_unloaded_session_inputs_before_other_sessions_without_rendering_work(page):
    d = session.create(None, interactive=True)
    (d / 'log').mkdir(exist_ok=True)
    first = 'First request ' + 'x' * 300  # the timeline preview alone cannot restore this
    events = [dict(kind='user', text=first), dict(kind='user', text='Follow-up', queued=True),
              dict(kind='user', text='Latest request')]
    for i in range(210):
        events.extend([dict(kind='tool_call', tool='bash', args='{}'), dict(kind='tool_result', tool='bash')])
    (d / 'log' / 'journal.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in events))
    page.eval(f'openSession("{d.name}")')
    page.eval("rememberSent('Another conversation'); setInput('Draft', 0)")
    assert page.eval("log.querySelectorAll('.you').length") == 1
    for expected in ['Latest request', 'Follow-up', first, 'Another conversation']:
        e2e._press(page, 'ArrowUp', 38)
        page.wait_for(f'input.value === {json.dumps(expected)}', timeout=2)
    for expected in [first, 'Follow-up', 'Latest request', 'Draft']:
        e2e._press(page, 'ArrowDown', 40)
        assert page.eval('input.value') == expected
    assert page.eval("log.querySelectorAll('.you').length === 1 && !!log.querySelector('.earlier')")


def test_rapid_recall_shares_a_page_request_and_never_replaces_new_typing(page):
    sid = long_session(35)
    page.eval(f'openSession("{sid}")')
    page.eval("window.originalFetch = fetch; window.requestCount = 0; "
              "fetch = async (...args) => {if (String(args[0]).includes('history=sent')) {requestCount++; await gate;} "
              "return originalFetch(...args)}")
    for edit in (False, True):
        page.eval("window.gate = new Promise(resolve => window.release = resolve); "
                  "input.focus(); for(let i=0; i<34; i++) backlogStep(true)")
        assert page.eval('input.value') == 'Question 3'
        if edit:
            e2e._type(page, ' edited')
        page.eval('release()')
        page.wait_for('!backlog.loading')
        assert page.eval('input.value') == ('Question 3 edited' if edit else 'Question 1')
        assert page.eval('requestCount') == (2 if edit else 1)
        if not edit:
            page.eval('for (let i=0; i<34; i++) backlogStep(false)')
            assert page.eval('input.value') == ''


def test_old_search_finishing_after_navigation_keeps_the_new_match_count(page):
    page.eval(f'openSession("{long_session()}")')
    page.eval("window.originalFetch = fetch; window.gate = new Promise(resolve => window.release = resolve); "
              "fetch = async (...args) => { if (String(args[0]).includes('&before=')) { "
              "window.blocked = true; await gate; } return originalFetch(...args); }; "
              "openFind(); $('findtext').value = 'Question 0'; window.pending = findMatches(); void 0")
    try:
        page.wait_for("window.blocked === true")
        page.eval(f'openSession("{long_session(1)}")')
        assert page.eval("$('findcount').textContent") == "1 of 1"
    finally:
        page.eval("fetch = originalFetch; release(); pending")
    assert page.eval("$('findcount').textContent") == "1 of 1"
    assert page.eval("finder.ranges.map(r => r.toString())") == ["Question 0"]
