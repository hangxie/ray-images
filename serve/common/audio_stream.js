// Opus frame durations from RFC 6716 section 3.1, in microseconds.
const OPUS_FRAME_US = [10, 20, 40, 60, 10, 20, 40, 60, 10, 20, 40, 60, 10, 20, 10, 20, 2.5, 5, 10, 20, 2.5, 5, 10, 20,
  2.5, 5, 10, 20, 2.5, 5, 10, 20].map(ms => ms * 1000);

function opusDuration(packet) {
  return [1, 2, 2, packet[1] & 0x3f][packet[0] & 3] * OPUS_FRAME_US[packet[0] >> 3];
}

function oggPackets(bytes, carry) {
  const packets = [];
  let at = 0;
  while (at < bytes.length) {
    if (String.fromCharCode(...bytes.subarray(at, at + 4)) !== 'OggS' || at + 27 > bytes.length) throw new Error('Opus audio is not whole Ogg pages');
    const count = bytes[at + 26], lacing = bytes.subarray(at + 27, at + 27 + count);
    let body = at + 27 + count;
    if (lacing.length !== count || body + lacing.reduce((n, size) => n + size, 0) > bytes.length) throw new Error('Truncated Ogg page');
    for (const size of lacing) {
      carry.push(bytes.subarray(body, body + size));
      body += size;
      if (size < 255) {
        const packet = new Uint8Array(carry.reduce((n, part) => n + part.length, 0));
        carry.reduce((offset, part) => { packet.set(part, offset); return offset + part.length; }, 0);
        packets.push(packet);
        carry.length = 0;
      }
    }
    at = body;
  }
  return packets;
}

function createOpusPlayer(context, schedule, cancelled, onError = () => {}) {
  const carry = [];
  let decoder = null, timestamp = 0, failure;
  const output = data => {
    try {
      if (cancelled()) return;
      const audio = context.createBuffer(1, data.numberOfFrames, data.sampleRate);
      data.copyTo(audio.getChannelData(0), {planeIndex: 0, format: 'f32-planar'});
      schedule(audio);
    } finally { data.close(); }
  };
  return {
    feed(bytes) {
      if (cancelled()) return;
      if (failure) throw failure;
      for (const packet of oggPackets(bytes, carry)) {
        const magic = String.fromCharCode(...packet.subarray(0, 8));
        if (magic === 'OpusTags') continue;
        if (magic === 'OpusHead') {
          if (!decoder) {
            decoder = new AudioDecoder({output, error: err => { failure = err; if (!cancelled()) onError(err); }});
            decoder.configure({codec: 'opus', sampleRate: 48000, numberOfChannels: 1, description: packet});
          }
          continue;
        }
        if (!decoder) throw new Error('Opus audio before its header');
        const duration = opusDuration(packet);
        decoder.decode(new EncodedAudioChunk({type: 'key', timestamp, duration, data: packet}));
        timestamp += duration;
      }
    },
    async finish() {
      try {
        if (failure) throw failure;
        if (decoder?.state === 'configured') await decoder.flush();
        if (failure) throw failure;
        if (carry.length) throw new Error('Truncated Opus packet');
      } finally { this.close(); }
    },
    close() { if (decoder && decoder.state !== 'closed') decoder.close(); },
  };
}
