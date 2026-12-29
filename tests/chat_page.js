// Runs chat.html's script against fake browser APIs (DOM, Web Audio, WebCodecs, MediaRecorder, fetch): typed turns
// played as Opus and as PCM, the codec choice, an interrupted Opus turn, the history with its compaction, and
// recorded turns, push-to-talk and hands-free, and scrolling.
// Usage: node chat_page.js <script.js> <turns.json>; exits 1 on a failed check.
const fs = require('fs');
const vm = require('vm');

const script = fs.readFileSync(process.argv[2], 'utf8');
const turns = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));

let failed = 0;
function check(ok, what) {
  console.log(ok ? 'ok  ' : 'FAIL', what);
  if (!ok) failed++;
}
const settle = async (rounds = 50) => { for (let i = 0; i < rounds; i++) await new Promise(resolve => setTimeout(resolve, 0)); };
const abortError = () => Object.assign(new Error('The user aborted a request.'), {name: 'AbortError'});

// A page in its own context; `opus` is 'supported', 'unsupported' (isConfigSupported says no) or 'absent', and
// `recordingTypes` what MediaRecorder encodes.
function load(opus, recordingTypes = ['audio/webm;codecs=opus', 'audio/ogg;codecs=opus', 'audio/mp4']) {
  const elements = {};
  const element = id => elements[id] ??= {
    id, textContent: '', className: '', value: '', children: [], style: {},
    classList: {set: new Set(), add(c) { this.set.add(c); }, remove(c) { this.set.delete(c); }, toggle(c, on) { on ? this.add(c) : this.remove(c); }},
    append(...c) { this.children.push(...c); }, replaceChildren() { this.children = []; }, scrollIntoView() {},
    listeners: {}, addEventListener(type, listener) { this.listeners[type] = listener; },
    get firstChild() { return this.children[0]; },
  };
  let made = 0;
  const page = {elements, requests: [], decoders: [], sources: [], copies: [], chat: null, hang: false,
    compactions: [], compacted: {summary: 'They met.', keep: 2}, recorders: [], recording: new Uint8Array([0x1a, 0x45, 0xdf, 0xa3, 7]),
    scroll: {scrollHeight: 2000, clientHeight: 600, scrollTop: 1400}, scrolls: []};
  const node = fields => ({...fields, connected: [], connect(to) { this.connected.push(to); return to; }});
  const AudioDecoder = class {
    static async isConfigSupported(config) { return {supported: opus === 'supported', config}; }
    constructor({output, error}) { Object.assign(this, {output, error, state: 'unconfigured', chunks: []}); page.decoders.push(this); }
    configure(config) { this.config = config; this.state = 'configured'; }
    decode(chunk) {
      this.chunks.push(chunk);
      setTimeout(() => {
        if (this.state !== 'configured') return;  // a closed decoder drops what it hasn't output
        this.output({
          numberOfFrames: chunk.duration * 48000 / 1e6, sampleRate: 48000,
          copyTo(destination, options) { page.copies.push(options); destination.fill(0.25); }, close() {},
        });
      }, 0);
    }
    flush() { return new Promise((resolve, reject) => setTimeout(() => this.state === 'configured' ? resolve() : reject(abortError()), 0)); }
    close() { this.state = 'closed'; }
  };
  const context = {
    console, setTimeout, atob, btoa, TextDecoder, AbortController, Blob, performance,
    document: {
      getElementById: element, createElement: () => element(`_${made++}`), createTextNode: text => ({textContent: text}),
      addEventListener() {}, activeElement: null, visibilityState: 'visible', scrollingElement: page.scroll,
    },
    window: {scrollTo(x, y) { page.scrolls.push(y); page.scroll.scrollTop = Math.min(y, page.scroll.scrollHeight - page.scroll.clientHeight); }},
    localStorage: {items: {}, getItem(k) { return this.items[k] ?? null; }, setItem(k, v) { this.items[k] = v; }},
    navigator: {mediaDevices: {getUserMedia: async constraints => (page.microphone = {constraints})}},
    Option: class { constructor(text, value, _, selected) { Object.assign(this, {text, value, selected}); } },
    URL: {createObjectURL: () => 'blob:worklet'},
    AudioContext: class {
      currentTime = 0; sampleRate = 48000; audioWorklet = {addModule: async () => {}};
      constructor() { page.audio = this; }
      async resume() {}
      createMediaStreamSource(stream) { return page.mic = node({stream}); }
      createDelay(maxDelayTime) { return page.delay = node({maxDelayTime, delayTime: {value: 0}}); }
      createMediaStreamDestination() { return page.destination = {stream: {delayed: true}, channelCount: 2}; }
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
    EncodedAudioChunk: class { constructor(init) { Object.assign(this, init); } },
    AudioWorkletNode: class { constructor() { this.port = {}; page.worklet = this; } },
    MediaRecorder: class {
      static isTypeSupported(type) { return recordingTypes.includes(type); }
      constructor(stream, options) { Object.assign(this, {stream, options, mimeType: options.mimeType}); page.recorders.push(this); }
      start() { this.state = 'recording'; }
      stop() {
        this.state = 'inactive';
        setTimeout(() => { this.ondataavailable({data: new Blob([page.recording])}); this.onstop(); }, 0);
      }
    },
    fetch: async (url, init) => {
      if (url === 'api/voices') return {ok: true, json: async () => ({voices: ['alice', 'bob'], default: 'bob'})};
      if (url === 'api/compact') {
        page.compactions.push(JSON.parse(init.body));
        return {ok: true, json: async () => page.compacted};
      }
      page.requests.push(JSON.parse(init.body));
      const encode = event => new TextEncoder().encode(JSON.stringify(event) + '\n');
      const chunks = page.chat.map(encode), hang = page.hang;
      let wake = null;
      page.push = event => { chunks.push(encode(event)); wake?.(); };  // a hanging reply goes on
      return {ok: true, body: {getReader: () => ({
        read: () => chunks.length ? Promise.resolve({value: chunks.shift(), done: false})
          : hang ? new Promise((resolve, reject) => {
            wake = () => { wake = null; resolve({value: chunks.shift(), done: false}); };
            init.signal.addEventListener('abort', () => reject(abortError()));
          })
          : Promise.resolve({done: true}),
      })}};
    },
  };
  if (opus !== 'absent') context.AudioDecoder = AudioDecoder;
  vm.createContext(context);
  vm.runInContext(script, context);
  page.context = context;
  page.say = async (events, {hang = false} = {}) => {
    Object.assign(page, {chat: events, hang});
    element('text').value = 'Hi';
    await element('typed').onsubmit({preventDefault() {}});
    await settle();
  };
  return page;
}

(async () => {
  const page = load('supported');
  await settle();
  check(page.elements.codec.value === 'auto', 'the codec defaults to Auto');
  page.elements.prompt.value = 'Keep it brief.';
  page.elements.prompt.oninput();
  await page.say(turns.opus);
  check(page.requests[0].system_prompt === 'Keep it brief.', 'the page sends the edited system prompt');
  check(page.context.localStorage.getItem('chatSystemPrompt') === 'Keep it brief.', 'the browser remembers the prompt');
  check(page.requests[0].codec === 'opus', 'Auto asks for Opus where WebCodecs decodes it');
  const [decoder] = page.decoders;
  check(page.decoders.length === 1 && decoder.config.codec === 'opus' && decoder.config.sampleRate === 48000
    && decoder.config.numberOfChannels === 1, 'one decoder per turn, for mono 48 kHz Opus');
  check(String.fromCharCode(...decoder.config.description.subarray(0, 8)) === 'OpusHead', 'configured with the first OpusHead');
  check(decoder.chunks.length === turns.packets, `both sentences' ${turns.packets} audio packets are decoded, headers skipped`);
  check(decoder.chunks.every((c, i) => c.type === 'key' && c.timestamp === (i && decoder.chunks[i - 1].timestamp + decoder.chunks[i - 1].duration)),
    'as chunks with running timestamps');
  check(decoder.chunks.at(-1).timestamp + decoder.chunks.at(-1).duration === turns.microseconds,
    'whose durations, from each packet TOC, add up');
  check(page.copies.every(o => o.format === 'f32-planar' && o.planeIndex === 0), 'decoded audio is copied as f32-planar');
  const starts = page.sources.map(s => [s.at, s.buffer.duration]);
  check(starts.every(([at], i) => i === 0 || Math.abs(at - starts[i - 1][0] - starts[i - 1][1]) < 1e-9),
    'decoded pieces are scheduled back to back');
  const total = starts.reduce((n, [, d]) => n + d, 0);
  check(Math.abs(total - turns.microseconds / 1e6) < 1e-6, `all ${turns.microseconds / 1e6} s are scheduled`);
  check(decoder.state === 'closed', 'the decoder is closed when the turn ends');
  const meta = page.elements.log.children.at(-1).children[1].textContent;
  check(/ · opus \d+ kB$/.test(meta), `the reply shows the codec and audio received (${meta})`);

  const carry = [], page1 = new Uint8Array(27 + 1 + 255), page2 = new Uint8Array(27 + 1 + 10);
  for (const [p, size, fill] of [[page1, 255, 1], [page2, 10, 2]]) {
    p.set([0x4f, 0x67, 0x67, 0x53]); p[26] = 1; p[27] = size; p.fill(fill, 28);
  }
  const first = page.context.oggPackets(page1, carry), second = page.context.oggPackets(page2, carry);
  check(first.length === 0 && second.length === 1 && second[0].length === 265 && second[0][0] === 1 && second[0][264] === 2,
    'a packet continued on the next page is joined');
  let threw = false;
  try { page.context.oggPackets(new Uint8Array([1, 2, 3]), []); } catch { threw = true; }
  check(threw, 'bytes that are not Ogg pages are refused');

  page.elements.codec.value = 'pcm';
  page.sources.length = 0;
  await page.say(turns.pcm);
  check(page.requests[1].codec === 'pcm' && page.decoders.length === 1, 'PCM, when chosen, asks for PCM and decodes nothing');
  check(page.sources.length === 1 && page.sources[0].buffer.sampleRate === 24000 && page.sources[0].buffer.length === 2400,
    'PCM pieces play at their sample rate');

  page.elements.codec.value = 'opus';
  page.sources.length = 0;
  await page.say(turns.opus.slice(0, 2), {hang: true});
  const live = page.decoders.at(-1);
  check(page.requests[2].codec === 'opus' && live.state === 'configured' && page.sources.length > 0, 'an Opus turn is playing');
  page.elements.clear.onclick();
  await settle();
  check(live.state === 'closed' && page.sources.every(s => s.stopped), 'an interrupt closes its decoder and stops playback');
  check(!/error/i.test(page.elements.status.textContent), 'without an error');

  // The history is kept as the LLM got it, and a full conversation is folded into a summary.
  const talk = load('supported');
  await settle();
  const sent = 'Hi\n\n(Reply in English.)';
  const reply = (text, done = {}) => [{type: 'user', content: sent}, {type: 'text', delta: text},
    {type: 'done', reply: text, timings: {}, ...done}];
  await talk.say(reply('One.', {usage: {prompt_tokens: 30, completion_tokens: 2, cached_tokens: 24}, compact: false}));
  const caption = talk.elements.log.children.at(-1).children[1].textContent;
  check(caption.endsWith(' · prompt 30 tokens, 24 cached'), `the reply shows its prompt's cached tokens (${caption})`);
  check(talk.requests[0].summary === '' && talk.requests[0].history.length === 0, 'the first turn has no history');
  await talk.say(reply('Two.', {compact: true}));
  check(JSON.stringify(talk.requests[1].history) === JSON.stringify([{role: 'user', content: sent}, {role: 'assistant', content: 'One.'}]),
    'the next turn sends the user message as the LLM got it');
  const [asked] = talk.compactions;
  check(talk.compactions.length === 1 && asked.summary === '' && asked.history.length === 4 && asked.history[3].content === 'Two.',
    'a turn the server says is full asks to compact the history, that turn included');
  await talk.say(reply('Three.'));
  check(talk.requests[2].summary === 'They met.' && JSON.stringify(talk.requests[2].history) === JSON.stringify(asked.history.slice(-2)),
    'later turns send the summary and the messages it kept');
  check(talk.compactions.length === 1 && !/failed/i.test(talk.elements.status.textContent), 'and compact only when asked');
  talk.elements.clear.onclick();
  await talk.say(reply('Four.'));
  check(talk.requests[3].summary === '' && talk.requests[3].history.length === 0, 'a new conversation drops the summary');

  // A recording goes up as MediaRecorder encoded it: push-to-talk records the microphone, hands-free a delayed copy.
  const rec = load('supported');
  await settle();
  const button = rec.elements.talk.listeners, press = async () => { button.pointerdown({preventDefault() {}}); await settle(); };
  const heard = [{type: 'transcript', text: 'Hi', language: 'english', seconds: 0.4, format: 'webm'}, {type: 'done', reply: '', timings: {}}];
  rec.chat = heard;
  await press();  // the first press opens the microphone
  check(rec.microphone.constraints.audio.echoCancellation && rec.mic.stream === rec.microphone, 'the first press opens the microphone');
  check(rec.mic.connected.includes(rec.delay) && rec.delay.connected[0] === rec.destination && rec.delay.delayTime.value === 0.3
    && rec.destination.channelCount === 1, 'which also feeds a mono copy 0.3 s behind');
  await press();
  const [pushed] = rec.recorders;
  check(pushed.stream === rec.microphone && pushed.state === 'recording', 'push-to-talk records the microphone');
  check(pushed.options.mimeType === 'audio/webm;codecs=opus' && pushed.options.audioBitsPerSecond === 32000, 'as 32 kb/s Opus in WebM');
  rec.audio.currentTime += 1;
  button.pointerup();
  await settle();
  check(pushed.state === 'inactive' && rec.requests.length === 1 && rec.requests[0].audio === Buffer.from(rec.recording).toString('base64'),
    'release sends the recording as it was encoded');
  const said = rec.elements.log.children.at(-1).children[1].textContent;
  check(/^STT 0\.4s · english · sent 0 kB webm, \d+\.\d\ds after release$/.test(said), `its caption shows the upload and its format (${said})`);

  await press();
  button.pointerup();
  await settle();
  check(rec.requests.length === 1 && /Too short/.test(rec.elements.status.textContent), 'a recording under 0.3 s is dropped');

  await press();
  rec.audio.currentTime += 1;
  button.pointerup();
  button.pointerdown({preventDefault() {}});  // before the first recording is encoded
  await settle();
  rec.audio.currentTime += 1;
  button.pointerup();
  await settle();
  check(rec.requests.length === 2, 'a recording still being encoded when the next one starts is dropped');

  await rec.elements.handsfree.onclick();
  const frame = level => { rec.worklet.port.onmessage({data: new Float32Array(4800).fill(level)}); rec.audio.currentTime += 0.1; };
  for (let i = 0; i < 2; i++) frame(0.1);
  const heardFree = rec.recorders.at(-1);
  check(heardFree.stream === rec.destination.stream && heardFree.state === 'recording', 'hands-free records the delayed copy once it hears speech');
  for (let i = 0; i < 4; i++) frame(0.1);
  for (let i = 0; i < 9; i++) frame(0);
  await settle();
  check(heardFree.state === 'inactive' && rec.requests.length === 3, 'and sends it after a pause');

  const safari = load('supported', ['audio/mp4']);
  await settle();
  safari.elements.talk.listeners.pointerdown({preventDefault() {}});
  await settle();
  safari.elements.talk.listeners.pointerdown({preventDefault() {}});
  await settle();
  check(safari.recorders[0].options.mimeType === 'audio/mp4', 'where Opus is not recorded, MP4 is');

  // The newest line stays just above the controls, unless the reader has scrolled up.
  const view = load('supported');
  await settle();
  const end = () => view.scroll.scrollTop === view.scroll.scrollHeight - view.scroll.clientHeight;
  view.scroll.scrollTop = 0;
  await view.say([{type: 'user', content: 'Hi'}, {type: 'text', delta: 'One.'}], {hang: true});
  check(view.scrolls.length > 0 && end(), 'your own message scrolls to the end, even from further up');
  const scrolled = view.scrolls.length;
  view.push({type: 'text', delta: ' Two.'});
  await settle();
  check(view.scrolls.length > scrolled && end(), 'and the reply keeps the end in view as it grows');
  view.scroll.scrollTop = 0;
  view.push({type: 'text', delta: ' Three.'});
  await settle();
  check(view.scroll.scrollTop === 0 && view.elements.log.children.at(-1).children[0].textContent === 'One. Two. Three.',
    'but leaves a reader who scrolled up where they are');

  for (const opus of ['unsupported', 'absent']) {
    const other = load(opus);
    await settle();
    await other.say(turns.pcm);
    check(other.requests[0].codec === 'pcm' && other.decoders.length === 0, `Auto falls back to PCM when Opus is ${opus}`);
  }
  process.exit(failed ? 1 : 0);
})().catch(err => { console.error(err); process.exit(1); });
