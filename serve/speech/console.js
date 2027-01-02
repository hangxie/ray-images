// Shared by the TTS and STT consoles. Their forms come from the engine's own OpenAPI schema, so every request parameter
// it accepts appears with its type, default and description; only the fields that are set are sent.
const $ = id => document.getElementById(id);

async function errorText(response) {
  const text = await response.text();
  try {
    const body = JSON.parse(text), error = body.error?.message ?? body.error ?? body.detail ?? text;
    return typeof error === 'string' ? error : JSON.stringify(error);
  } catch { return text || `HTTP ${response.status}`; }
}

async function getJSON(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${await errorText(response)}`);
  return response.json();
}

// The engine's vLLM release and what it serves (`models`, its v1/models answer, as a promise), e.g.
// "vLLM 0.34.0 · whisper: openai/whisper-large-v3-turbo, max_model_len 448".
async function engineLine(models) {
  const [version] = await Promise.all([getJSON('version'), models]);
  models = await models;
  const served = models.data.map(m => `${m.id}: ${m.root.split('/').slice(-2).join('/')}, max_model_len ${m.max_model_len}`);
  return [`vLLM ${version.version}`, ...served].join(' · ');
}

function requestSchema(spec, path) {
  const resolve = s => s?.$ref ? spec.components.schemas[s.$ref.split('/').pop()] : s;
  const [, media] = Object.entries(spec.paths[path].post.requestBody.content)[0];
  const body = resolve(media.schema);
  return {properties: body.properties, required: new Set(body.required ?? [])};
}

// How a property is entered: a choice, a tri-state boolean, a number, text, checkboxes for a list of choices, or JSON.
function inputKind(prop) {
  const flat = p => (p.anyOf ?? p.oneOf ?? [p]).flatMap(a => a.anyOf || a.oneOf ? flat(a) : [a]);
  const options = flat(prop).filter(a => a.type !== 'null');
  const types = new Set(options.map(a => a.type));
  const choices = options.flatMap(a => a.enum ?? ('const' in a ? [a.const] : []));
  const open = options.some(a => a.type === 'string' && !a.enum && !('const' in a));
  if (choices.length && !open) return {kind: 'choice', choices};
  if (types.size === 1) {
    const [only] = types;
    if (['boolean', 'integer', 'number'].includes(only)) return {kind: only};
    if (only === 'array' && options[0].items?.enum) return {kind: 'multi', choices: options[0].items.enum};
  }
  return types.has('string') ? {kind: 'text', choices} : {kind: 'json'};
}

// [value, label] pairs from a list of values, or from an object of value -> name (labelled "name (value)").
function pairs(choices) {
  return Array.isArray(choices) ? choices.map(v => [String(v), String(v)]) : Object.entries(choices).map(([v, name]) => [v, `${name} (${v})`]);
}

function base64Bytes(b64) { return Uint8Array.from(atob(b64), c => c.charCodeAt(0)); }

function bytesBase64(bytes) {
  let text = '';
  for (let i = 0; i < bytes.length; i += 0x8000) text += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(text);
}

// A labelled input for one property; `read()` is its request value, or undefined when left empty. `extra.choices`
// (a list, or value -> name) makes it a dropdown of those values, for lists the schema can't hold, such as voices.
function makeField(name, prop, required, extra = {}) {
  const {kind, choices = []} = extra.choices ? {kind: 'choice', choices: extra.choices} : inputKind(prop);
  const row = document.createElement('div'), label = document.createElement('label'), help = document.createElement('small');
  const fallback = prop.default === undefined || prop.default === null ? 'unset' : JSON.stringify(prop.default);
  row.className = 'field';
  label.textContent = name + (required ? ' *' : '');
  label.htmlFor = `f-${name}`;
  help.textContent = [prop.description, `default: ${fallback}`].filter(Boolean).join(' · ');
  let input, read;
  if (kind === 'choice' || kind === 'boolean') {
    input = document.createElement('select');
    input.append(new Option(required ? '' : `(default: ${fallback})`, ''));
    for (const [value, text] of pairs(kind === 'boolean' ? ['true', 'false'] : choices)) input.append(new Option(text, value));
    read = () => input.value === '' ? undefined : kind === 'boolean' ? input.value === 'true' : input.value;
  } else if (kind === 'multi') {
    input = document.createElement('span');
    const boxes = choices.map(choice => {
      const box = document.createElement('input'), text = document.createElement('label');
      Object.assign(box, {type: 'checkbox', value: choice, id: `f-${name}-${choice}`});
      text.append(box, ` ${choice}`);
      input.append(text);
      return box;
    });
    read = () => {
      const picked = boxes.filter(box => box.checked).map(box => box.value);
      return picked.length ? picked : undefined;
    };
  } else {
    input = document.createElement(kind === 'json' || extra.long ? 'textarea' : 'input');
    if (input.tagName !== 'TEXTAREA') input.type = kind === 'integer' || kind === 'number' ? 'number' : 'text';
    if (kind === 'integer' || kind === 'number') input.step = kind === 'integer' ? '1' : 'any';
    input.placeholder = kind === 'json' ? 'JSON' : fallback === 'unset' ? '' : fallback;
    if (choices.length) {  // values the schema names, though it takes others too
      const list = document.createElement('datalist');
      list.id = `l-${name}`;
      for (const [value, text] of pairs(choices)) list.append(new Option(text, value));
      input.setAttribute('list', list.id);
      row.append(list);
    }
    read = () => {
      const text = input.value.trim();
      if (!text) return undefined;
      if (kind === 'integer' || kind === 'number') {
        const number = Number(text);
        if (!Number.isFinite(number) || (kind === 'integer' && !Number.isInteger(number))) {
          throw new Error(`${name} must be ${kind === 'integer' ? 'an integer' : 'a number'}`);
        }
        return number;
      }
      if (kind === 'json') {
        try { return JSON.parse(text); } catch { throw new Error(`${name} must be JSON`); }
      }
      return input.value;
    };
  }
  if (!input.id) input.id = `f-${name}`;
  if (extra.value !== undefined) input.value = extra.value;
  row.append(label, input);
  if (extra.file) {  // a local file, sent inline as a data: URI
    const picker = document.createElement('input');
    Object.assign(picker, {type: 'file', accept: 'audio/*', id: `p-${name}`});
    picker.onchange = async () => {
      const file = picker.files[0];
      if (file) input.value = `data:${file.type || 'audio/wav'};base64,${bytesBase64(new Uint8Array(await file.arrayBuffer()))}`;
    };
    row.append(picker);
  }
  row.append(help);
  return {name, kind, row, read() {
    const value = read();
    if (value === undefined && required) throw new Error(`${name} is required`);
    return value;
  }};
}

// Fields for every property: `main` ones first, in that order, and the rest in the schema's order under `more`.
function buildForm(schema, main, mainEl, moreEl, extras = {}) {
  const names = Object.keys(schema.properties).filter(name => !extras[name]?.skip);
  const ordered = [...main.filter(name => names.includes(name)), ...names.filter(name => !main.includes(name))];
  const fields = ordered.map(name => makeField(name, schema.properties[name], schema.required.has(name), extras[name]));
  mainEl.replaceChildren(...fields.filter(f => main.includes(f.name)).map(f => f.row));
  moreEl.replaceChildren(...fields.filter(f => !main.includes(f.name)).map(f => f.row));
  return fields;
}

function collect(fields) {
  const values = {};
  for (const field of fields) {
    const value = field.read();
    if (value !== undefined) values[field.name] = value;
  }
  return values;
}

// Long strings, such as a data: URI, are shortened for display.
function shown(values) {
  return JSON.stringify(values, (key, value) => typeof value === 'string' && value.length > 200 ? `${value.slice(0, 200)}… (${value.length} chars)` : value, 2);
}

function showHeaders(element, response) {
  element.textContent = [`HTTP ${response.status}`, ...[...response.headers].map(([name, value]) => `${name}: ${value}`)].join('\n');
}

// Each `data:` line of a server-sent event stream as JSON, until the stream ends; OpenAI's `[DONE]` is skipped.
async function readEvents(response, onEvent) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let pending = '';
  for (;;) {
    const {value, done} = await reader.read();
    pending += value ?? '';
    let end;
    while ((end = pending.indexOf('\n')) !== -1) {
      const line = pending.slice(0, end).trim();
      pending = pending.slice(end + 1);
      if (line.startsWith('data:') && line.slice(5).trim() !== '[DONE]') onEvent(JSON.parse(line.slice(5)));
    }
    if (done) return;
  }
}

// 16-bit PCM out of streamed audio bytes: a stream that is a WAV file loses its header, and an odd byte waits for the next.
function pcmReader() {
  let head = new Uint8Array(0), started = false, carry = null;
  return {feed(bytes) {
    if (!started) {
      head = new Uint8Array([...head, ...bytes]);
      if (head.length < 12) return new Uint8Array(0);
      if (String.fromCharCode(...head.subarray(0, 4)) !== 'RIFF') { started = true; bytes = head; }
      else {
        let at = 12;
        while (at + 8 <= head.length && String.fromCharCode(...head.subarray(at, at + 4)) !== 'data') {
          at += 8 + new DataView(head.buffer, head.byteOffset + at + 4, 4).getUint32(0, true);
        }
        if (at + 8 > head.length) return new Uint8Array(0);
        started = true;
        bytes = head.subarray(at + 8);
      }
    }
    if (carry !== null) { bytes = new Uint8Array([carry, ...bytes]); carry = null; }
    if (bytes.length % 2) { carry = bytes[bytes.length - 1]; bytes = bytes.subarray(0, bytes.length - 1); }
    return bytes;
  }};
}

function pcmBuffer(context, bytes, rate) {
  const samples = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const audio = context.createBuffer(1, bytes.byteLength / 2, rate), channel = audio.getChannelData(0);
  for (let i = 0; i < channel.length; i++) channel[i] = samples.getInt16(i * 2, true) / 32768;
  return audio;
}

function wavBlob(parts, rate) {
  const length = parts.reduce((n, part) => n + part.length, 0), view = new DataView(new ArrayBuffer(44));
  const text = (at, s) => [...s].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)));
  text(0, 'RIFF'); view.setUint32(4, 36 + length, true); text(8, 'WAVEfmt ');
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, rate, true); view.setUint32(28, rate * 2, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  text(36, 'data'); view.setUint32(40, length, true);
  return new Blob([view.buffer, ...parts], {type: 'audio/wav'});
}
