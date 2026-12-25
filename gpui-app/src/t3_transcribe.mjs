import fs from "node:fs";
import { pathToFileURL } from "node:url";

const [modulePath, modelPath, wavPath] = process.argv.slice(2);
if (!modulePath || !modelPath || !wavPath) {
  throw new Error("usage: t3_transcribe.mjs <module> <model> <wav>");
}

const { TranscribeModel } = await import(pathToFileURL(modulePath));
const wav = fs.readFileSync(wavPath);
if (wav.toString("ascii", 0, 4) !== "RIFF" || wav.toString("ascii", 8, 12) !== "WAVE") {
  throw new Error("input is not a RIFF/WAVE recording");
}

const sampleRate = wav.readUInt32LE(24);
const channels = wav.readUInt16LE(22);
const bitsPerSample = wav.readUInt16LE(34);
const dataLength = wav.readUInt32LE(40);
if (sampleRate !== 16_000 || channels !== 1 || bitsPerSample !== 16) {
  throw new Error("recording must be 16 kHz mono signed 16-bit PCM");
}

const sampleCount = Math.floor(dataLength / 2);
const pcm = new Float32Array(sampleCount);
for (let index = 0; index < sampleCount; index += 1) {
  pcm[index] = wav.readInt16LE(44 + index * 2) / 32_768;
}

const model = await TranscribeModel.load(modelPath, { backend: "auto" });
try {
  const result = await model.transcribe(pcm, {
    language: "en",
    timestamps: "none",
  });
  process.stdout.write(JSON.stringify({ text: result.text, timings: result.timings }) + "\n");
} finally {
  model.dispose();
}
