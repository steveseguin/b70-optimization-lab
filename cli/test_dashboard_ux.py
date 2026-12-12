"""Exercise the /ui playground with the real inline script and local fixtures."""
import ast
import json
import re
import unittest
from unittest import mock

from b70_cli import daemon
from test_b70_daemon_stream import serve
from test_dashboard import Controls, DashboardScriptCase, request


class PlaygroundMarkupTests(unittest.TestCase):
    def test_served_playground_is_self_contained_and_keyboard_accessible(self):
        with serve(daemon.make_handler(mock.Mock())) as port:
            status, _, raw = request(port, "GET", "/ui")
        self.assertEqual(status, 200)
        html = raw.decode()
        controls = Controls()
        controls.feed(html)
        self.assertFalse(controls.external)
        ids = re.findall(r'\bid="([^"]+)"', html.split("<script>")[0])
        self.assertEqual(len(ids), len(set(ids)))
        for name, tag in (("c-response-format", "select"), ("c-schema-preset", "select"),
                          ("c-schema", "textarea"), ("c-system", "textarea"), ("c-prompt", "textarea"),
                          ("export-dialog", "dialog"), ("export-format", "select"), ("export-code", "textarea")):
            self.assertEqual(controls.elements[name][0], tag)
        for label in ("Text", "JSON Object", "Strict JSON Schema", "Entity Extraction", "Classification",
                      "UI Action", "Export as Code", "OpenAI Python SDK", "Ollama", "Anthropic"):
            self.assertIn(label, html)
        self.assertIn("readonly", controls.elements["export-code"][1])
        self.assertIn("Control+Enter", controls.elements["btn-chat"][1]["aria-keyshortcuts"])
        self.assertEqual(controls.elements["btn-stop"][1]["aria-keyshortcuts"], "Escape")
        for name in ("btn-export", "btn-copy-response", "btn-copy-code", "btn-stop", "btn-clear"):
            self.assertEqual(controls.elements[name][1]["type"], "button")


# Send SSE as bytes through the real fetch Response reader.
PLAYGROUND = r"""
    activeSlot = 'fixture';
    const mode = value => {
      $('c-response-format').value = value;
      $('c-response-format').change();
    };
    const frame = ev => 'data: ' + JSON.stringify(ev) + '\r\n\r\n';
    const delta = (content, reasoning_content) => frame({choices:[{delta:{content, reasoning_content}}]});
    const done = 'data: [DONE]\n\n';
    const tick = () => new Promise(setImmediate);
    const clipboard = [];
    const navigator = {clipboard:{writeText:async s => clipboard.push(s)}};
    const send = () => submit('chat-form');
    function sampling(values) {
      $('sampling-controls').disabled = false;
      $('sampling-controls').querySelectorAll = () => Object.entries(values).map(([name, value]) => {
        const input = $('c-' + name);
        input.value = String(value);
        return input;
      });
    }
"""


class StructuredOutputTests(DashboardScriptCase):
    def test_presets_custom_schema_and_invalid_edits_gate_send_and_export(self):
        self.run_dashboard(PLAYGROUND + r"""
            const calls = [];
            fetch = async (url, options) => {
              calls.push(JSON.parse(options.body));
              return new Response(delta('{}') + done);
            };
            assert.ok($('schema-panel').hidden && $('c-schema').disabled);
            mode('json_schema');
            const editor = $('c-schema'), preset = $('c-schema-preset');
            assert.ok(!editor.disabled && !$('schema-panel').hidden);
            for (const name of ['entity_extraction', 'classification', 'ui_action']) {
              preset.value = name;
              preset.change();
              const schema = JSON.parse(editor.value);
              assert.equal(schema.type, 'object');
              assert.equal(schema.additionalProperties, false);
              assert.deepEqual(schema.required, Object.keys(schema.properties));
              assert.equal(editor['aria-invalid'], 'false');
              await send();
              assert.deepEqual(calls.at(-1).response_format, {
                type:'json_schema', json_schema:{name, strict:true, schema},
              });
            }
            for (const bad of ['{', '{"oops":}', '[]', 'null', '42', '']) {
              editor.value = bad;
              editor.input();
              assert.equal(preset.value, '');
              assert.ok(editor.validationMessage);
              assert.equal(editor['aria-invalid'], 'true');
              await send();
              assert.equal(calls.length, 3);
            }
            $('btn-export').click();
            assert.equal($('export-code').value, '');
            assert.ok($('btn-copy-code').disabled);
            assert.match($('export-status').textContent, /Invalid JSON/);
            $('btn-close-export').click();
            editor.value = '{"type":"object","properties":{}}';
            editor.input();
            assert.equal(editor.validationMessage, '');
            assert.match($('schema-status').textContent, /Valid JSON/);
            $('c-schema-name').value = 'bad name';
            await send();
            assert.equal(calls.length, 3);
            $('c-schema-name').value = 'my-schema_2';
            await send();
            assert.deepEqual(calls.at(-1).response_format.json_schema,
              {name:'my-schema_2', strict:true, schema:JSON.parse(editor.value)});
            editor.value = '{';
            editor.input();
            mode('text');
            await send();
            assert.ok(editor.disabled && $('c-schema-name').disabled);
            assert.equal('response_format' in calls.at(-1), false);
            assert.equal(calls.length, 5);
        """)

    def test_json_badge_uses_final_answer_and_request_mode_not_reasoning_or_next_edit(self):
        self.run_dashboard(PLAYGROUND + r"""
            mode('json_object');
            fetch = async (url, {body}) => {
              const payload = JSON.parse(body);
              assert.deepEqual(payload.response_format, {type:'json_object'});
              assert.deepEqual(payload.messages, [{role:'user', content:''}]);
              assert.equal('temperature' in payload, false);
              mode('text');
              return new Response(delta('{"n":', 'thinking') + delta('1}') + done);
            };
            await send();
            const badge = $('json-badge');
            assert.equal($('chat-out').textContent, 'thinking{"n":1}');
            assert.equal(badge.hidden, false);
            assert.equal(badge.className, 'badge ok');
            assert.equal(badge.textContent, 'Valid JSON');
            await $('btn-copy-response').click();
            assert.deepEqual(clipboard, ['{"n":1}']);
            fetch = async () => new Response(delta('```json\n{}\n```') + done);
            mode('json_schema');
            await send();
            assert.equal(badge.className, 'badge bad');
            assert.equal(badge.textContent, 'Invalid JSON');
            mode('text');
            await send();
            assert.ok(badge.hidden);
            const previous = $('turn-list').lastElementChild;
            assert.equal(previous.children[1].children[1].textContent, 'Valid JSON');
            await previous.children[1].children[0].click();
            assert.equal(clipboard.at(-1), '{"n":1}');
        """)

    def test_no_false_validation_or_retry_on_worker_errors_or_incomplete_stream(self):
        self.run_dashboard(PLAYGROUND + r"""
            mode('json_object');
            const error = {error:{message:'Structured response_format is not supported'}};
            const cases = [
              [new Response(JSON.stringify(error), {status:400}), /HTTP 400/],
              [new Response(delta('{}') + frame(error) + done), /Error: Structured/],
              [new Response(delta('{}')), /Incomplete/],
            ];
            for (const [response, expected] of cases) {
              let count = 0;
              fetch = async () => { count++; return response; };
              await send();
              assert.equal(count, 1);
              assert.match($('chat-status').textContent, expected);
              assert.equal($('json-badge').hidden, true);
              assert.equal($('btn-chat').disabled, false);
              assert.equal($('btn-stop').hidden, true);
            }
        """)


EXPORT = PLAYGROUND + r"""
    class FileReader {
      readAsDataURL(blob) { this.result = blob; this.onload(); }
    }
    const showCode = async format => {
      $('export-format').value = format;
      await $('export-format').change();
      return $('export-code').value;
    };
    function curlBody(code, path) {
      assert.ok(code.startsWith("curl -sS -N 'http://127.0.0.1:8765" + path + "'"));
      const [command, body] = code.split("<<'B70_JSON'\n");
      assert.match(command, /--data-binary @-/);
      assert.ok(body.endsWith('\nB70_JSON'));
      return JSON.parse(body.slice(0, -'\nB70_JSON'.length));
    }
"""


class ExportTests(DashboardScriptCase):
    def test_image_schema_system_and_sampling_round_trip_for_all_clients(self):
        # Parse the generated Python without installing the SDK or making a network request.
        output = self.run_dashboard(EXPORT + r"""
            $('c-plusctx').checked = true;
            $('c-system').value = "Return JSON.\nKeep this apostrophe: '";
            $('c-prompt').value = "A '$HOME' \\ \"\nB70_JSON\n☃ " + "'".repeat(3);
            sampling({temperature:0, top_p:0.87, min_p:0.1, repetition_penalty:1.2, seed:0});
            attachment = {kind:'image', type:'image/png', blob:'data:image/png;base64,YWJj'};
            mode('json_schema');
            let sent;
            fetch = async (url, {body}) => {
              assert.equal(url, '/v1/chat/completions');
              sent = JSON.parse(body);
              return new Response(delta('{}') + done);
            };
            await send();
            assert.equal(sent.model, 'fixture+ctx');
            assert.equal(sent.max_tokens, 192);
            assert.deepEqual(sent.stream_options, {include_usage:true});
            assert.deepEqual(sent.messages, [
              {role:'system', content:$('c-system').value},
              {role:'user', content:[{type:'image_url', image_url:{url:attachment.blob}},
                                     {type:'text', text:$('c-prompt').value}]},
            ]);
            $('btn-export').click();
            await tick();
            assert.deepEqual(curlBody($('export-code').value, '/v1/chat/completions'), sent);
            const python = await showCode('python');
            assert.match(python, /from openai import OpenAI/);
            assert.ok(python.includes('http://127.0.0.1:8765/v1'));
            assert.ok(python.includes('client.chat.completions.create(**params)'));
            console.log(JSON.stringify({python,sent}));
            const ollama = curlBody(await showCode('ollama'), '/api/chat');
            assert.deepEqual(ollama, {
              model:sent.model, stream:true, format:sent.response_format.json_schema.schema,
              messages:[sent.messages[0],{role:'user',content:$('c-prompt').value,images:['YWJj']}],
              options:{temperature:0, top_p:0.87, min_p:0.1, repeat_penalty:1.2, seed:0, num_predict:192},
            });
            const anthropic = await showCode('anthropic');
            assert.match(anthropic, /anthropic-version:/);
            assert.deepEqual(curlBody(anthropic, '/v1/messages'), {
              model:sent.model, system:$('c-system').value, stream:true, temperature:0, top_p:0.87, max_tokens:192,
              messages:[{role:'user',content:[
                {type:'image',source:{type:'base64',media_type:'image/png',data:'YWJj'}},
                {type:'text',text:$('c-prompt').value},
              ]}],
              output_config:{format:{type:'json_schema',schema:sent.response_format.json_schema.schema}},
            });
            await $('btn-copy-code').click();
            assert.deepEqual(clipboard, [anthropic]);
            $('btn-close-export').click();
            assert.equal($('export-dialog').open, false);
            assert.equal($('export-code').value, '');
        """)
        data = json.loads(output)
        tree = ast.parse(data["python"])
        params = next(stmt for stmt in tree.body if isinstance(stmt, ast.Assign) and stmt.targets[0].id == "params")
        sdk = json.loads(ast.literal_eval(params.value.args[0]))
        self.assertEqual(sdk.pop("extra_body"), {"min_p": 0.1, "repetition_penalty": 1.2})
        self.assertEqual(sdk, {k: v for k, v in data["sent"].items() if k not in ("min_p", "repetition_penalty")})

    def test_export_tracks_edits_active_target_json_object_and_disabled_sampling(self):
        self.run_dashboard(EXPORT + r"""
            activeSlot = '';
            $('btn-export').click();
            assert.ok($('btn-copy-code').disabled);
            assert.match($('export-status').textContent, /model/);
            $('c-model').value = 'other+ctx';
            $('c-plusctx').checked = true;
            $('c-prompt').value = 'Edited';
            sampling({temperature:0.3,top_p:1});
            $('sampling-controls').disabled = true;
            await $('chat-form').input();
            assert.deepEqual(curlBody($('export-code').value, '/v1/chat/completions'), {
              model:'other+ctx',messages:[{role:'user',content:'Edited'}],
              max_tokens:192,stream:true,stream_options:{include_usage:true},
            });
            mode('json_object');
            await $('chat-form').change();
            assert.deepEqual(curlBody($('export-code').value, '/v1/chat/completions').response_format,
                             {type:'json_object'});
            assert.equal(curlBody(await showCode('ollama'), '/api/chat').format, 'json');
            assert.deepEqual(curlBody(await showCode('anthropic'), '/v1/messages').output_config,
                             {format:{type:'json_schema',schema:{type:'object'}}});
        """)

    def test_audio_and_video_are_preserved_or_explicitly_flagged(self):
        self.run_dashboard(EXPORT + r"""
            $('btn-export').click();
            for (const [kind, type, part] of [
              ['audio', 'audio/mpeg', {type:'input_audio',input_audio:{format:'mp3', data:'YQ=='}}],
              ['video', 'video/mp4', {type:'video_url',video_url:{url:'data:video/mp4;base64,YQ=='}}],
            ]) {
              attachment = {kind, type, blob:'data:' + type + ';base64,YQ=='};
              for (const [format, path] of [['curl','/v1/chat/completions'], ['ollama','/api/chat']]) {
                assert.deepEqual(curlBody(await showCode(format), path).messages[0].content[0], part);
              }
              assert.ok((await showCode('python')).includes(part.type));
              assert.equal(await showCode('anthropic'), '');
              assert.equal($('btn-copy-code').disabled, true);
              assert.match($('export-status').textContent, /audio or video/);
            }
        """)

    def test_late_media_read_cannot_overwrite_a_newer_export(self):
        self.run_dashboard(EXPORT + r"""
            const pending = [];
            FileReader.prototype.readAsDataURL = function() { pending.push(this); };
            attachment = {kind:'image', type:'image/png'};
            $('btn-export').click();
            assert.ok($('btn-copy-code').disabled);
            attachment = null;
            $('c-prompt').value = 'New text';
            const latest = await showCode('ollama');
            pending[0].result = 'data:image/png;base64,YQ==';
            pending[0].onload();
            await tick();
            assert.equal($('export-code').value, latest);
            assert.match(latest, /New text/);
        """)


class TurnTests(DashboardScriptCase):
    def test_live_split_utf8_usage_only_terminal_frame_and_browser_timings(self):
        self.run_dashboard(PLAYGROUND + r"""
            let clock = 100, pipe;
            Object.defineProperty(performance, 'now', {value:() => clock});
            fetch = async () => new Response(new ReadableStream({start(c) { pipe = c; }}));
            const push = async (ms, bytes) => { clock = ms; pipe.enqueue(Buffer.from(bytes)); await tick(); };
            const pending = send();
            await tick();
            await push(110, frame({choices:[{delta:{role:'assistant'}}]}));
            assert.equal($('chat-ttft').textContent, 'TTFT — ms');
            const bytes = Buffer.from(delta('α', 'idea'));
            const split = bytes.indexOf('α') + 1;
            await push(120, bytes.subarray(0,split));
            assert.equal($('chat-out').textContent, '');
            await push(150, bytes.subarray(split));
            assert.equal($('chat-ttft').textContent, 'TTFT 50 ms');
            assert.equal($('chat-out').textContent, 'ideaα');
            await push(350, delta('β'));
            assert.match($('chat-tps').textContent, /5\.0 chunks\/s/);
            assert.equal($('chat-output-tokens').textContent, 'Output 2 chunks');
            await push(440, frame({choices:[],usage:{
              prompt_tokens:18, completion_tokens:6, prompt_tokens_details:{cached_tokens:0},
            }}));
            assert.match($('chat-tps').textContent, /25\.0 tok\/s/);
            assert.equal($('chat-prompt-tokens').textContent, 'Prompt 18 tokens');
            assert.equal($('chat-output-tokens').textContent, 'Output 6 tokens');
            assert.equal($('chat-cache').hidden, false);
            assert.match($('chat-cache').textContent, /0$/);
            await push(450, 'data: [DONE]');
            pipe.close();
            await pending;
            assert.equal($('chat-out').textContent, 'ideaαβ');
            assert.match($('chat-status').textContent, /^Done: 2 chunks/);
        """)

    def test_reported_timings_cache_and_bounded_history_are_local_to_each_turn(self):
        self.run_dashboard(PLAYGROUND + r"""
            for (let i=0; i<7; i++) {
              $('c-prompt').value = 'test-' + i;
              fetch = async (url, {body}) => {
                assert.equal(JSON.parse(body).messages.length, 1);
                return new Response(delta('test-' + i) + frame({
                  choices:[{delta:{},finish_reason:'stop'}],
                  usage:{prompt_tokens:12, completion_tokens:3, cache_restored:i},
                  timings:{ttft_ms:58,answer_tok_per_s:93.45},
                }) + done);
              };
              await send();
              assert.match($('chat-ttft').textContent, /58 ms/);
              assert.match($('chat-tps').textContent, /93\.5 tok\/s/);
              assert.ok($('chat-cache').textContent.endsWith(String(i)));
            }
            fetch = async () => new Response(delta('Hello') + done);
            await send();
            assert.equal($('chat-cache').hidden, true);
            assert.match($('chat-prompt-tokens').textContent, /—/);
            assert.match($('chat-tps').textContent, /—/);
            const list = $('turn-list');
            assert.equal(list.children.length, 5);
            assert.equal(list.lastElementChild.lastElementChild.textContent, 'test-2');
            assert.match(list.children[0].children[2].lastElementChild.textContent, /6$/);
            $('btn-clear').click();
            assert.equal(list.children.length, 0);
            assert.ok($('turns').hidden);
        """)

    def test_keyboard_send_escape_stop_and_late_stream_isolation(self):
        self.run_dashboard(PLAYGROUND + r"""
            const streams = [];
            fetch = async (url, {signal}) => new Response(new ReadableStream({
              start(controller) { streams.push({signal,controller}); },
            }));
            function key(key, options={}) {
              let prevented = false;
              document.keydown({key, target:$('c-prompt'), preventDefault(){prevented=true;}, ...options});
              return prevented;
            }
            assert.equal(key('Enter'), false);
            assert.equal(key('Enter',{ctrlKey:true,isComposing:true}), false);
            assert.equal(key('Enter',{ctrlKey:true,target:$('f-model')}), false);
            assert.equal(key('Enter',{ctrlKey:true}), true);
            await tick();
            assert.equal(key('Enter',{ctrlKey:true}), false);
            assert.equal(streams.length, 1);
            assert.equal($('btn-stop').hidden, false);
            streams[0].controller.enqueue(Buffer.from(delta('partial')));
            await tick();
            $('btn-export').click();
            assert.equal(key('Escape'), false);
            assert.equal(streams[0].signal.aborted, false);
            $('btn-close-export').click();
            assert.equal(key('Escape'), true);
            assert.equal(streams[0].signal.aborted, true);
            assert.match($('chat-status').textContent, /Stopped/);
            assert.equal($('chat-out').textContent, 'partial');
            assert.equal($('btn-chat').disabled, false);
            assert.equal(key('Enter',{metaKey:true}), true);
            await tick();
            streams[0].controller.enqueue(Buffer.from(delta('late') + frame({cache_restored:9}) + done));
            await tick();
            assert.equal($('chat-out').textContent, '');
            assert.ok($('chat-cache').hidden);
            assert.equal($('btn-chat').disabled, true);
            $('btn-stop').click();
            streams[1].controller.close();
            await tick();
            assert.equal(streams[1].signal.aborted, true);
            assert.ok($('btn-stop').hidden && !$('btn-chat').disabled && !$('mm-attachment').disabled);
        """)


if __name__ == "__main__":
    unittest.main()
