// Runs chat.html's script against fake browser APIs (DOM, Web Audio, WebCodecs, fetch): typed turns played as Opus
// and as PCM, the codec choice, and an interrupted Opus turn.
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

// A page in its own context; `opus` is 'supported', 'unsupported' (isConfigSupported says no) or 'absent'.
function load(opus) {
  const elements = {};
  const element = id => elements[id] ??= {
    id, textContent: '', className: '', value: '', children: [], style: {},
    classList: {set: new Set(), add(c) { this.set.add(c); }, remove(c) { this.set.delete(c); }, toggle(c, on) { on ? this.add(c) : this.remove(c); }},
    append(...c) { this.children.push(...c); }, replaceChildren() { this.children = []; }, scrollIntoView() {}, addEventListener() {},
    get firstChild() { return this.children[0]; },
  };
  let made = 0;
  const page = {elements, requests: [], decoders: [], sources: [], copies: [], chat: null, hang: false};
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
    console, setTimeout, atob, btoa, TextDecoder, AbortController,
    document: {
      getElementById: element, createElement: () => element(`_${made++}`), createTextNode: text => ({textContent: text}),
      addEventListener() {}, activeElement: null, visibilityState: 'visible',
    },
    localStorage: {items: {}, getItem(k) { return this.items[k] ?? null; }, setItem(k, v) { this.items[k] = v; }},
    navigator: {},
    Option: class { constructor(text, value, _, selected) { Object.assign(this, {text, value, selected}); } },
    URL: {createObjectURL: () => 'blob:worklet'},
    Blob: class {},
    AudioContext: class {
      currentTime = 0; sampleRate = 48000;
      async resume() {}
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
    fetch: async (url, init) => {
      if (url === 'api/voices') return {ok: true, json: async () => ({voices: ['alice', 'bob'], default: 'bob'})};
      page.requests.push(JSON.parse(init.body));
      const chunks = page.chat.map(event => new TextEncoder().encode(JSON.stringify(event) + '\n'));
      const hang = page.hang;
      return {ok: true, body: {getReader: () => ({
        read: () => chunks.length ? Promise.resolve({value: chunks.shift(), done: false})
          : hang ? new Promise((_, reject) => init.signal.addEventListener('abort', () => reject(abortError())))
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

  for (const opus of ['unsupported', 'absent']) {
    const other = load(opus);
    await settle();
    await other.say(turns.pcm);
    check(other.requests[0].codec === 'pcm' && other.decoders.length === 0, `Auto falls back to PCM when Opus is ${opus}`);
  }
  process.exit(failed ? 1 : 0);
})().catch(err => { console.error(err); process.exit(1); });
