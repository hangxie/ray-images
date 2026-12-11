// Runs the TTS and STT console scripts against fake browser APIs (DOM, Web Audio) and Node's own fetch types: forms
// built from the engines' schema, the request each sends, and how each kind of answer is played or shown.
// Usage: node console_page.js <tts.js> <stt.js> <openapi.json>; exits 1 on a failed check.
const fs = require('fs');
const vm = require('vm');

const [ttsScript, sttScript] = [2, 3].map(i => fs.readFileSync(process.argv[i], 'utf8'));
const spec = JSON.parse(fs.readFileSync(process.argv[4], 'utf8'));

let failed = 0;
function check(ok, what) {
  console.log(ok ? 'ok  ' : 'FAIL', what);
  if (!ok) failed++;
}
const settle = async (rounds = 50) => { for (let i = 0; i < rounds; i++) await new Promise(resolve => setTimeout(resolve, 0)); };
const sorted = value => JSON.stringify(value, (key, v) => v && typeof v === 'object' && !Array.isArray(v) ? Object.fromEntries(Object.entries(v).sort()) : v);
const properties = name => Object.keys(spec.components.schemas[name].properties);
const stream = (pieces, headers) => new Response(new ReadableStream({
  start(controller) { for (const piece of pieces) controller.enqueue(typeof piece === 'string' ? new TextEncoder().encode(piece) : piece); controller.close(); },
}), {headers});

class Option { constructor(text = '', value = text) { Object.assign(this, {text, value}); } }

// A page in its own context; `model` is what its engine's v1/models serves.
function load(script, model) {
  const made = [], page = {requests: [], sources: [], blobs: [], answer: null};
  class Element {
    constructor(tag) {
      Object.assign(this, {tagName: tag.toUpperCase(), id: '', children: [], attributes: {}, textContent: '', className: '', hidden: false, disabled: false, checked: false, files: []});
      this.classList = {set: new Set(), add(c) { this.set.add(c); }, remove(c) { this.set.delete(c); }};
      made.push(this);
    }
    get value() { return this._value ?? (this.tagName === 'SELECT' ? this.children.find(c => c instanceof Option)?.value ?? '' : ''); }
    set value(value) { this._value = String(value); }
    append(...nodes) { this.children.push(...nodes); }
    replaceChildren(...nodes) { this.children = nodes; }
    setAttribute(name, value) { this.attributes[name] = value; }
    play() { this.played = true; return Promise.resolve(); }
  }
  // The pages' own elements, as their HTML declares them.
  const tags = {endpoint: 'select', audio: 'audio', file: 'input', form: 'form'};
  const initial = {submit: {disabled: true}, stop: {hidden: true}, audio: {hidden: true}, download: {hidden: true}, result: {hidden: true}};
  const element = id => made.find(e => e.id === id) ?? Object.assign(new Element(tags[id] ?? 'div'), {id}, initial[id]);
  const context = {
    console, setTimeout, atob, btoa, performance, TextEncoder, TextDecoderStream, Response, Headers, Blob, FormData, File, AbortController,
    Option,
    document: {getElementById: element, createElement: tag => new Element(tag)},
    localStorage: {items: {}, getItem(k) { return this.items[k] ?? null; }, setItem(k, v) { this.items[k] = v; }},
    URL: {createObjectURL: blob => { page.blobs.push(blob); return `blob:${page.blobs.length}`; }},
    AudioContext: class {
      currentTime = 0;
      async resume() {}
      close() { this.closed = true; }
      createBuffer(channels, length, sampleRate) {
        const data = new Float32Array(length);
        return {length, sampleRate, duration: length / sampleRate, getChannelData: () => data};
      }
      createBufferSource() {
        const source = {connect() {}, start(at) { this.at = at; }, stop() { this.stopped = true; }};
        page.sources.push(source);
        return source;
      }
    },
    fetch: async (url, init = {}) => {
      if (url === 'openapi.json') return Response.json(spec);
      if (url === 'version') return Response.json({version: '0.34.0'});
      if (url === 'v1/models') return Response.json({data: [model]});
      if (url === 'v1/audio/voices') return Response.json({voices: ['alice', 'bob']});
      page.requests.push({url, init});
      return page.answer();
    },
  };
  vm.createContext(context);
  vm.runInContext(script, context);
  // The form's current fields, by name: each row is a label and the input after it.
  const rows = () => ['main', 'more'].flatMap(id => element(id).children);
  page.fields = () => rows().map(row => row.children.find(c => c.tagName === 'LABEL').textContent.replace(/ \*$/, ''));
  page.input = name => {
    const row = rows().find(r => r.children.some(c => c.tagName === 'LABEL' && c.textContent.replace(/ \*$/, '') === name));
    return row.children[row.children.findIndex(c => c.tagName === 'LABEL') + 1];
  };
  page.el = element;
  page.submit = async () => { await element('form').onsubmit({preventDefault() {}}); await settle(); };
  return page;
}

async function tts() {
  const page = load(ttsScript, {id: 'tts', root: '/mnt/models/Qwen/Qwen3-TTS-12Hz-0.6B-Base', max_model_len: 2048});
  await settle();
  check(page.el('engine').textContent === 'vLLM 0.34.0 · tts: Qwen/Qwen3-TTS-12Hz-0.6B-Base, max_model_len 2048',
    `TTS shows its engine (${page.el('engine').textContent})`);
  const names = properties('OpenAICreateSpeechRequest');
  check(sorted(page.fields().sort()) === sorted([...names].sort()), `every one of the ${names.length} speech parameters has a field`);
  check(page.fields().slice(0, 8).join() === 'input,voice,language,response_format,stream_format,speed,seed,instructions',
    'the main parameters come first, in order');
  check(page.input('input').tagName === 'TEXTAREA' && page.input('voice').value === 'alice', 'text is a text area and the voice starts at the first one');
  const options = name => page.input(name).tagName === 'SELECT' ? page.input(name).children.map(o => o.value).join() : null;
  check(options('voice') === ',alice,bob' && options('model') === ',tts' && options('language').startsWith(',auto,chinese,'),
    'voice, model and language are dropdowns of what the engine offers, each with a default');
  check(page.input('stream_format').tagName === 'SELECT' && page.input('stream_format').children.map(o => o.value).join() === ',sse,audio',
    'a choice lists its values after the default');
  check(page.input('x_vector_only_mode').children.map(o => o.value).join() === ',true,false', 'a boolean can stay unset');
  check(page.input('seed').type === 'number' && page.input('seed').step === '1' && page.input('speed').step === 'any', 'numbers are typed');
  check(page.input('extra_params').tagName === 'TEXTAREA' && page.input('extra_params').placeholder === 'JSON', 'an object is entered as JSON');
  check(page.el('p-ref_audio').type === 'file', 'reference audio can come from a file');

  // SSE: two PCM pieces play back to back, and the whole is kept as a WAV.
  page.input('input').value = 'Hello';
  page.input('response_format').value = 'pcm';
  page.input('stream_format').value = 'sse';
  page.input('seed').value = '7';
  page.input('x_vector_only_mode').value = 'false';
  page.input('extra_params').value = '{"a": 1}';
  const delta = `data: ${JSON.stringify({type: 'speech.audio.delta', audio: Buffer.alloc(4800).toString('base64')})}\n\n`;
  const sse = delta + delta + 'data: {"type": "speech.audio.done"}\n\n';
  page.answer = () => stream([sse.slice(0, 7), sse.slice(7, 9001), sse.slice(9001)], {'Content-Type': 'text/event-stream', 'X-Audio-Sample-Rate': '24000'});
  await page.submit();
  const sent = JSON.parse(page.requests[0].init.body);
  check(page.requests[0].url === 'v1/audio/speech' && sorted(sent) === sorted({input: 'Hello', voice: 'alice', response_format: 'pcm', stream_format: 'sse', seed: 7, x_vector_only_mode: false, extra_params: {a: 1}}),
    `only the fields set are sent, typed (${page.requests[0].init.body})`);
  check(page.sources.length === 2 && page.sources.every(s => s.buffer.length === 2400 && s.buffer.sampleRate === 24000)
    && Math.abs(page.sources[1].at - page.sources[0].at - 0.1) < 1e-9, 'streamed pieces play back to back at their rate');
  check(page.blobs.at(-1).size === 44 + 9600 && page.el('download').download === 'speech.wav', 'the streamed audio is kept as a WAV');
  check(page.el('stats').textContent.startsWith('First audio after') && page.el('message').textContent === '', 'with its timing');
  check(page.el('headers').textContent.includes('x-audio-sample-rate: 24000'), 'the response headers are shown');

  // Raw audio stream: a WAV whose header and samples arrive split at odd places.
  const header = Buffer.alloc(44);
  header.write('RIFF', 0); header.writeUInt32LE(0xffffffff, 4); header.write('WAVEfmt ', 8); header.writeUInt32LE(16, 16);
  header.write('data', 36); header.writeUInt32LE(0xffffffff, 40);
  const raw = Buffer.concat([header, Buffer.alloc(4800)]);
  page.sources.length = 0;
  page.input('response_format').value = 'wav';
  page.input('stream_format').value = 'audio';
  page.answer = () => stream([raw.subarray(0, 10), raw.subarray(10, 47), raw.subarray(47, 2001), raw.subarray(2001)], {'Content-Type': 'audio/wav', 'X-Audio-Sample-Rate': '24000'});
  await page.submit();
  check(page.sources.reduce((n, s) => n + s.buffer.length, 0) === 2400 && page.blobs.at(-1).size === 44 + 4800,
    'a raw WAV stream loses its header and keeps every sample');

  // A whole PCM clip plays in the page's player, wrapped as WAV.
  page.sources.length = 0;
  page.input('response_format').value = 'pcm';
  page.input('stream_format').value = '';
  page.answer = () => new Response(new Uint8Array(4800), {headers: {'Content-Type': 'audio/pcm', 'X-Audio-Sample-Rate': '24000', 'X-Audio-Duration-Seconds': '0.100'}});
  await page.submit();
  check(page.el('audio').played && !page.sources.length && page.blobs.at(-1).size === 44 + 4800 && /RTF/.test(page.el('stats').textContent),
    'a whole clip plays in the player, with its real-time factor');

  page.input('seed').value = 'x';
  await page.submit();
  check(page.el('message').textContent === 'seed must be an integer' && page.requests.length === 3, 'a bad value is caught before sending');
  page.input('seed').value = '';
  page.answer = () => Response.json({error: {message: 'Voice not found'}}, {status: 400});
  await page.submit();
  check(page.el('message').textContent === 'Voice not found', "the engine's error is shown");
}

async function stt() {
  const page = load(sttScript, {id: 'whisper', root: '/mnt/models/openai/whisper-large-v3-turbo', max_model_len: 448});
  await settle();
  check(page.el('engine').textContent === 'vLLM 0.34.0 · whisper: openai/whisper-large-v3-turbo, max_model_len 448', 'STT shows its engine');
  check(page.el('endpoint').children.map(o => o.value).join() === '/v1/audio/transcriptions,/v1/audio/translations', 'both endpoints are offered');
  const names = properties('TranscriptionRequest').filter(name => name !== 'file');
  check(sorted(page.fields().sort()) === sorted([...names].sort()), `every transcription parameter but the file has a field (${names.length})`);
  check(page.el('submit').disabled, 'nothing to send before there is audio');
  const language = page.input('language');
  check(language.tagName === 'SELECT' && language.children[2].value === 'zh' && language.children[2].text === 'chinese (zh)'
    && page.input('to_language').tagName === 'SELECT' && page.input('model').children.map(o => o.value).join() === ',whisper',
    "languages are a dropdown of Whisper's, by name and code, and the model of what the engine serves");

  page.el('file').files = [new File([new Uint8Array([82, 73, 70, 70])], 'a.wav', {type: 'audio/wav'})];
  page.el('file').onchange();
  check(!page.el('submit').disabled && !page.el('audio').hidden, 'a chosen file can be played and sent');
  page.input('language').value = 'zh';
  for (const box of page.input('timestamp_granularities[]').children.map(label => label.children[0])) box.checked = true;
  page.input('temperature').value = '0.2';
  page.input('vllm_xargs').value = '{"k": "v"}';
  page.answer = () => Response.json({text: 'Hello', language: 'en'});
  await page.submit();
  const form = page.requests[0].init.body;
  const entries = [...form.entries()].map(([name, value]) => [name, typeof value === 'string' ? value : value.name]);
  check(page.requests[0].url === 'v1/audio/transcriptions' && sorted(entries) === sorted([['file', 'a.wav'], ['language', 'zh'],
    ['timestamp_granularities[]', 'word'], ['timestamp_granularities[]', 'segment'], ['temperature', '0.2'], ['vllm_xargs', '{"k":"v"}']]),
    `the audio and the fields set are sent as multipart, a list repeated (${JSON.stringify(entries)})`);
  check(page.el('text').textContent === 'Hello' && JSON.parse(page.el('response').textContent).language === 'en', 'the text and the whole answer are shown');

  page.input('stream').value = 'true';
  page.answer = () => stream(['data: {"choices":[{"delta":{"content":" Hel"}}]}\n\ndata: {"choi', 'ces":[{"delta":{"content":"lo"}}]}\n\ndata: [DONE]\n\n'],
    {'Content-Type': 'text/event-stream'});
  await page.submit();
  check(page.el('text').textContent === ' Hello' && page.el('message').textContent === '', 'a streamed transcript builds up as it arrives');

  page.el('endpoint').value = '/v1/audio/translations';
  page.el('endpoint').onchange();
  const translation = properties('TranslationRequest').filter(name => name !== 'file');
  check(sorted(page.fields().sort()) === sorted([...translation].sort()), 'switching to translation shows its own parameters');
  page.answer = () => Response.json({text: 'Hi'});
  await page.submit();
  check(page.requests.at(-1).url === 'v1/audio/translations' && page.el('text').textContent === 'Hi', 'and sends there');
}

(async () => {
  await tts();
  await stt();
  process.exit(failed ? 1 : 0);
})().catch(err => { console.error(err); process.exit(1); });
