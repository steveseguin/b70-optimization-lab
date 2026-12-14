const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const { Blob } = require('node:buffer');
const path = require('node:path');

const html = fs.readFileSync(process.env.ARCANE_TTS_DEMO || path.join(__dirname, 'tts_browser_demo.html'), 'utf8');
const script = html.match(/<script>([\s\S]+)<\/script>/)[1];
const tick = () => new Promise(resolve => setImmediate(resolve));
const until = async (predicate) => {
    for (let turns = 0; turns < 100; turns++) {
        if (predicate()) return;
        await tick();
    }
    assert.fail('condition did not resolve');
};

function fixture(streams) {
    const handlers = {};
    const controls = {};
    for (const id of ['btnRefresh', 'btnWav', 'btnStream', 'btnStop', 'speed', 'speedVal', 'status',
                      'baseUrl', 'inputText', 'voice', 'audioPlayer', 'downloadLink']) {
        controls[id] = { value: '', style: {}, addEventListener: (name, fn) => { handlers[id] = fn; } };
    }
    controls.baseUrl.value = 'http://127.0.0.1:8001';
    const reads = [], nodes = [];
    let peakPending = 0;
    let processor;
    const context = vm.createContext({
        AudioWorkletProcessor: class { constructor() { this.port = {}; } },
        registerProcessor: (id, cls) => { processor = cls; },
        AbortController, Blob, URL, Uint8Array, Float32Array, DataView,
        performance, setTimeout, clearTimeout,
        document: { getElementById: id => controls[id] },
        AudioContext: class {
            constructor({ sampleRate }) {
                this.sampleRate = sampleRate;
                this.state = 'running';
                this.audioWorklet = { addModule: async () => {} };
                this.destination = {};
            }
            close() { this.state = 'closed'; return Promise.resolve(); }
        },
        AudioWorkletNode: class {
            constructor() {
                this.processor = new processor();
                this.pending = 0;
                this.frames = [];
                this.active = true;
                this.port = {
                    postMessage: data => {
                        this.processor.port.onmessage({ data });
                        if (data instanceof Float32Array) {
                            this.pending += data.length;
                            this.frames.push(...data);
                            peakPending = Math.max(peakPending, this.pending);
                        }
                    },
                    close() {},
                };
                this.processor.port.postMessage = data => {
                    this.pending -= data;
                    this.port.onmessage?.({ data });
                };
                nodes.push(this);
            }
            connect() {}
            disconnect() { this.active = false; }
            render(n) {
                const out = new Float32Array(n);
                this.processor.process([], [[out]]);
                return [...out];
            }
        },
        fetch: async (url, init) => {
            if (url.endsWith('/health')) return { json: async () => ({}) };
            const parts = streams.shift();
            assert.ok(parts);
            return {
                ok: true,
                headers: { get: () => '8000' },
                body: {
                    getReader() {
                        return {
                            async read() {
                                init.signal.throwIfAborted();
                                reads.push(parts.length);
                                return parts.length ? { value: parts.shift(), done: false } : { done: true };
                            },
                            releaseLock() {},
                        };
                    },
                },
            };
        },
    });
    vm.runInContext(script, context);
    vm.runInContext('eval(WORKLET_CODE)', context);
    return { nodes, reads, controls, handlers, peak: () => peakPending };
}
const bytesFor = values => {
    const bytes = new Uint8Array(values.length * 2);
    const view = new DataView(bytes.buffer);
    values.forEach((v, i) => view.setInt16(i * 2, v, true));
    return bytes;
};

test('splits large network reads, waits for credit, and renders every PCM sample in order', async () => {
    const values = Array.from({ length: 19999 }, (_, i) => (i * 257) % 65536 - 32768);
    const bytes = bytesFor(values);
    const h = fixture([[bytes.subarray(0, 1), bytes.subarray(1, 32001), bytes.subarray(32001)]]);
    const finished = h.handlers.btnStream();
    await until(() => h.nodes[0]?.pending >= 8000);
    const node = h.nodes[0], rendered = [];
    assert.equal(h.reads.length, 2);
    rendered.push(...node.render(3999));
    await tick();
    assert.equal(node.pending, 4001, 'does not refill above the low watermark');
    rendered.push(...node.render(1));
    await tick();
    assert.equal(node.pending, 8000);
    for (let i = 0; i < 10 && rendered.length < values.length; i++) {
        rendered.push(...node.render(Math.min(node.pending, 4000)));
        await tick();
    }
    await finished;
    assert.equal(h.peak(), 8000);
    assert.deepEqual(rendered, values.map(value => value / 32768));
    assert.match(h.controls.status.textContent, /Playback complete/);
    assert.equal(h.controls.btnStop.disabled, true);
});

test('Stop wakes a blocked reader at capacity and allows a fresh stream', async () => {
    const h = fixture([[bytesFor(Array(9000).fill(101))], [bytesFor([-32768, 32767])]]);
    const first = h.handlers.btnStream();
    await until(() => h.nodes[0]?.pending === 8000);
    h.handlers.btnStop();
    await first;
    assert.equal(h.reads.length, 1);
    assert.match(h.controls.status.textContent, /cancelled/);
    assert.equal(h.nodes[0].active, false);
    const second = h.handlers.btnStream();
    await until(() => h.nodes[1]?.pending === 2);
    assert.deepEqual(h.nodes[1].render(2), [-1, 32767 / 32768]);
    await second;
    assert.match(h.controls.status.textContent, /Playback complete/);
});

test('Stop still clears audio after HTTP EOF', async () => {
    const h = fixture([[bytesFor([123, 0, 17])]]);
    const done = h.handlers.btnStream();
    await until(() => /Finishing playback/.test(h.controls.status.textContent));
    assert.equal(h.controls.btnStop.disabled, false);
    assert.equal(h.nodes[0].pending, 3);
    h.handlers.btnStop();
    await done;
    assert.match(h.controls.status.textContent, /cancelled/);
    assert.equal(h.nodes[0].active, false);
});

test('a replacement stream owns playback and status immediately', async () => {
    const h = fixture([[bytesFor(Array(9000).fill(1))], [bytesFor([7])]]);
    const old = h.handlers.btnStream();
    await until(() => h.nodes[0]?.pending === 8000);
    const newer = h.handlers.btnStream();
    await old;
    await until(() => h.nodes[1]?.pending === 1);
    assert.equal(h.nodes[0].active, false);
    assert.equal(h.controls.btnStop.disabled, false);
    assert.deepEqual(h.nodes[1].render(1), [7 / 32768]);
    await newer;
    assert.match(h.controls.status.textContent, /Playback complete/);
});

test('a truncated last PCM sample is an error rather than silent success', async () => {
    const h = fixture([[Uint8Array.of(1)]]);
    await h.handlers.btnStream();
    assert.match(h.controls.status.textContent, /Incomplete PCM sample/);
    assert.equal(h.nodes[0].active, false);
});
