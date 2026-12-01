// TTS advanced controls and SSE parsing, including split network chunks and stream errors.
const fs = require('node:fs'), vm = require('node:vm'), assert = require('node:assert/strict');
const elements = {};
function node() {
  return {value: '', disabled: false, options: [], events: {}, children: [], classList: {add() {}, remove() {}},
    add(option) { this.options.push(option); if (this.value === '') this.value = option.value; },
    append(...children) { this.children.push(...children); }, replaceChildren() { this.children = []; },
    addEventListener(name, handler) { this.events[name] = handler; },
    set id(value) { elements[value] = this; }};
}
function element(id) {
  return elements[id] ??= node();
}
const health = {model: 'test', device: 'cpu', languages: ['auto', 'english'],
  speed: {default: 1, min: 0.5, max: 2}, volume: {default: -20, min: -40, max: -9},
  opus_page_ms: {default: 50, min: 50, max: 1600},
  sampling: {temperature: {default: 0.9, min: 0, max: 1.5}, max_tokens: {default: null, min: 1, max: 4096}}};
element('format').value = 'mp3';
element('format').options = ['mp3', 'opus', 'wav', 'flac', 'pcm'].map(value => ({value}));
element('opus_page_ms').disabled = true;
element('seed').value = '0';
const sources = [], decoders = [], requests = [], urls = [], contexts = [];
let response, timer = 0;
class AudioContext {
  currentTime = 0; destination = {}; state = 'running';
  constructor() { contexts.push(this); }
  async resume() {}
  async close() { this.state = 'closed'; }
  createBuffer(channels, length, sampleRate) {
    const samples = new Float32Array(length);
    return {length, sampleRate, duration: length / sampleRate, getChannelData: () => samples};
  }
  createBufferSource() {
    const source = {connect() {}, start(at) { this.at = at; }, stop() { this.stopped = true; }};
    sources.push(source); return source;
  }
  async decodeAudioData() { return this.createBuffer(1, 24000, 24000); }
}
class AudioDecoder {
  state = 'unconfigured';
  static async isConfigSupported() { return {supported: true}; }
  constructor(callbacks) { Object.assign(this, callbacks); decoders.push(this); }
  configure(config) { this.config = config; this.state = 'configured'; }
  decode(chunk) {
    this.output({numberOfFrames: chunk.duration * 48000 / 1e6, sampleRate: 48000,
      copyTo(target) { target.fill(0.25); }, close() {}});
  }
  async flush() {}
  close() { this.state = 'closed'; }
}
const context = {console, Blob, Headers, Response, TextDecoderStream, Uint8Array, atob, AudioContext, AudioDecoder,
  AbortController, AbortSignal, DOMException, performance, TypeError,
  setTimeout: () => ++timer, clearTimeout() {},
  URL: {createObjectURL(blob) { urls.push(blob); return 'blob:audio'; }, revokeObjectURL() {}},
  EncodedAudioChunk: class {constructor(init) { Object.assign(this, init); }},
  document: {getElementById: element, createElement: node, addEventListener() {}},
  Option: class {constructor(label, value) { this.value = value; }},
  fetch: async (url, options) => {
    if (options?.method === 'POST') { requests.push(JSON.parse(options.body)); return response; }
    return {ok: true, json: async () => url.includes('health') ? health : {voices: [{id: 'alice'}]}};
  }};
vm.createContext(context);
vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), context);
const run = code => vm.runInContext(code, context);
async function main() {
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(element('message').textContent, undefined);
  element('temperature').value = 0.9;
  element('max_tokens').value = '';
  let request = run('requestOptions()');
  assert.equal(request.response_format, 'mp3');
  assert.equal(request.speed, 1);
  assert.equal(request.volume, -20);
  assert.equal(request.seed, 0);
  assert.equal(request.max_tokens, undefined);
  assert.equal(request.opus_page_ms, undefined);
  element('format').value = 'opus'; element('stream').value = 'sse';
  element('stream').events.change();
  assert.equal(element('opus_page_ms').disabled, false);
  assert.equal(element('speed').disabled, true);
  element('opus_page_ms').value = '200'; element('speed').value = '1.5';
  element('seed').value = '42'; element('max_tokens').value = '200';
  request = run('requestOptions()');
  assert.equal(request.opus_page_ms, 200);
  assert.equal(request.stream_format, 'sse');
  assert.equal(request.speed, 1);
  assert.equal(request.seed, 42);
  assert.equal(request.max_tokens, 200);
  element('format').value = 'flac'; element('format').events.change();
  assert.equal(element('format').value, 'mp3');
  assert.equal(element('opus_page_ms').disabled, true);
  element('reset').events.click();
  request = run('requestOptions()');
  assert.equal(request.response_format, 'mp3');
  assert.equal(request.stream_format, undefined);
  assert.equal(request.seed, 0);
  assert.equal(element('opus_page_ms').value, 50);
  assert.equal(element('speed').disabled, false);
  assert.equal(element('max_tokens').value, '');

  const events = [{type: 'speech.audio.delta', audio: btoa('abc')},
    {type: 'speech.audio.delta', audio: btoa('def')},
    {type: 'speech.audio.done', audio_seconds: 1, synthesis_seconds: 2, rtf: 2, token_limited: false}];
  const sse = events.map(event => `data: ${JSON.stringify(event)}\n\n`).join('');
  context.reply = new Response(new ReadableStream({start(controller) {
    const bytes = new TextEncoder().encode(sse);
    for (let i = 0; i < bytes.length; i += 7) controller.enqueue(bytes.slice(i, i + 7));
    controller.close();
  }}), {headers: {'Content-Type': 'text/event-stream', 'X-Sample-Rate': '24000'}});
  const result = await run("audioResponse(reply, 'opus')");
  assert.equal(await result.blob.text(), 'abcdef');
  assert.equal(result.blob.type, 'audio/ogg');
  assert.equal(result.response.headers.get('X-Sample-Rate'), '24000');
  assert.equal(result.response.headers.get('X-Synthesis-Seconds'), '2');
  context.reply = new Response('data: {"type":"error","error":{"message":"failed"}}\n\n', {headers: {'Content-Type': 'text/event-stream'}});
  await assert.rejects(run("audioResponse(reply, 'opus')"), /failed/);
  context.reply = new Response('data: {"type":"speech.audio.delta","audio":"YQ=="}\n\n', {headers: {'Content-Type': 'text/event-stream'}});
  await assert.rejects(run("audioResponse(reply, 'opus')"), /without finishing/);
  context.reply = new Response('whole clip', {headers: {'Content-Type': 'audio/wav'}});
  assert.equal(await (await run("audioResponse(reply, 'wav')")).blob.text(), 'whole clip');

  const turn = () => element('form').events.submit({preventDefault() {}});
  const tick = () => new Promise(resolve => setImmediate(resolve));
  const until = async predicate => {
    for (let i = 0; i < 100 && !predicate(); i++) await tick();
    assert.ok(predicate(), 'streamed playback progressed before completion');
  };
  const done = {type: 'speech.audio.done', audio_seconds: 0.1, synthesis_seconds: 0.2, rtf: 2, token_limited: false};
  function heldStream() {
    let stream;
    response = new Response(new ReadableStream({start(controller) { stream = controller; }}),
      {headers: {'Content-Type': 'text/event-stream', 'X-Sample-Rate': '24000'}});
    return {event(event) { stream.enqueue(new TextEncoder().encode(`data: ${JSON.stringify(event)}\n\n`)); },
      close() { stream.close(); }, fail() { stream.error(new TypeError('Network failed')); }};
  }
  element('text').value = 'Hello';
  element('live').checked = true; element('live').events.change();
  assert.equal(element('format').value, 'pcm');
  assert.equal(element('stream').value, 'sse');
  assert.equal(element('stream').disabled, true);
  assert.equal(element('speed').disabled, true);
  let stream = heldStream(), submission = turn();
  await until(() => requests.length === 1);
  const pcm = new Uint8Array(4800); pcm[1] = 64;
  stream.event({type: 'speech.audio.delta', audio: Buffer.from(pcm).toString('base64')});
  await until(() => sources.length === 1);
  assert.equal(element('submit').disabled, true, 'generation is still in progress when playback starts');
  assert.equal(sources[0].buffer.sampleRate, 24000, 'TTS PCM stays at 24 kHz');
  assert.equal(sources[0].buffer.getChannelData(0)[0], 0.5);
  assert.match(element('stats').textContent, /first audio after/);
  stream.event(done); stream.close(); await submission;
  assert.equal(sources.length, 1, 'the completed clip is not automatically played a second time');
  assert.equal(urls.at(-1).type, 'audio/wav', 'finished PCM can be replayed');
  assert.equal(new DataView(await urls.at(-1).arrayBuffer()).getUint32(24, true), 24000);

  element('format').value = 'opus'; element('format').events.change();
  const opus = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
  const beforeOpus = sources.length;
  stream = heldStream(); submission = turn();
  await until(() => requests.length === 2);
  for (const event of opus) stream.event({type: 'speech.audio.delta', audio: event.opus});
  await until(() => sources.length > beforeOpus);
  assert.equal(decoders.at(-1).state, 'configured');
  assert.equal(element('submit').disabled, true);
  const playedOpus = sources.length;
  stream.event(done); stream.close(); await submission;
  assert.equal(sources.length, playedOpus);
  assert.equal(decoders.at(-1).state, 'closed');
  assert.equal(urls.at(-1).type, 'audio/ogg');

  // Stop during an Opus response, then deliver a decoder callback that was already queued.
  stream = heldStream(); submission = turn();
  await until(() => requests.length === 3);
  stream.event({type: 'speech.audio.delta', audio: opus[0].opus});
  await until(() => decoders.length === 2);
  const active = decoders.at(-1), stoppedAt = sources.length;
  element('stop').events.click();
  assert.equal(active.state, 'closed');
  assert.equal(contexts.at(-1).state, 'closed');
  assert.ok(sources.slice(playedOpus).every(source => source.stopped));
  active.output({numberOfFrames: 960, sampleRate: 48000, close() {}});
  assert.equal(sources.length, stoppedAt, 'late decoder callbacks cannot resume stopped playback');
  stream.event(done); stream.close(); await submission;
  assert.equal(element('message').textContent, 'Stopped.');

  element('format').value = 'pcm'; element('format').events.change();
  stream = heldStream(); submission = turn();
  await until(() => requests.length === 4);
  const beforeFailure = sources.length;
  stream.event({type: 'speech.audio.delta', audio: Buffer.from(pcm).toString('base64')});
  await until(() => sources.length > beforeFailure);
  stream.fail(); await submission;
  assert.equal(requests.length, 4, 'an interrupted live response is not replayed by retrying');
  assert.match(element('message').textContent, /interrupted/);
  assert.equal(contexts.at(-1).state, 'closed');

  element('split').checked = true; element('text').value = 'First\nSecond';
  stream = heldStream(); submission = turn();
  await until(() => requests.length === 5);
  const beforeParagraphs = sources.length;
  stream.event({type: 'speech.audio.delta', audio: Buffer.from(pcm).toString('base64')});
  await until(() => sources.length > beforeParagraphs);
  stream.event(done); stream.close();
  stream = heldStream();
  await until(() => requests.length === 6);
  stream.event({type: 'speech.audio.delta', audio: Buffer.from(pcm).toString('base64')});
  await until(() => sources.length > beforeParagraphs + 1);
  const firstParagraph = sources[beforeParagraphs], secondParagraph = sources[beforeParagraphs + 1];
  assert.equal(secondParagraph.at, firstParagraph.at + firstParagraph.buffer.duration + 0.5,
    'live paragraphs retain their pause and play in order');
  stream.event(done); stream.close(); await submission;

  element('format').value = 'opus'; element('format').events.change();
  context.AudioDecoder = undefined;
  await turn();
  assert.equal(requests.length, 6, 'unsupported live Opus is rejected before synthesizing');
  assert.match(element('message').textContent, /Select PCM/);
  console.log('TTS advanced settings and streamed responses passed');
}
main().catch(error => { console.error(error); process.exitCode = 1; });
