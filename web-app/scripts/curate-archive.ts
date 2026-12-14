/**
 * Curation scan (offline utility, not part of the web app or test suite):
 * read every photo in a specimen image archive with the CAMID pipeline and
 * append resumable JSONL readings per shard.
 *
 * Usage:
 *   npx tsx scripts/curate-archive.ts --images <dir> --out <dir> \
 *     [--models <dir>] [--known <camids.json>] [--shard 0/1] [--threads 4]
 *
 * Environment fallbacks: IMAGES_DIR, OUT_DIR, MODELS_DIR, KNOWN_CAMIDS, SHARD, THREADS.
 */
import { appendFileSync, mkdirSync, readdirSync, readFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import jpeg from 'jpeg-js'
import * as ort from 'onnxruntime-node'
import { chooseCamid, readPhoto, type Backend, type ModelName } from '../src/lib/ocr/pipeline'

function parseArgs(argv: string[]): Record<string, string> {
  const opts: Record<string, string> = {}
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i]
    if (!arg.startsWith('--')) continue
    const eq = arg.indexOf('=')
    if (eq > 0) {
      opts[arg.slice(2, eq)] = arg.slice(eq + 1)
    } else if (i + 1 < argv.length) {
      opts[arg.slice(2)] = argv[++i]
    }
  }
  return opts
}

async function main(): Promise<void> {
  const opts = parseArgs(process.argv.slice(2))
  const imagesDir = opts.images ?? process.env.IMAGES_DIR
  const outDir = opts.out ?? process.env.OUT_DIR

  if (!imagesDir || !outDir) {
    console.error(
      'Usage: curate-archive --images <dir> --out <dir> [--models <dir>] [--known <camids.json>] [--shard 0/1] [--threads 4]'
    )
    process.exit(2)
  }

  const scriptDir = dirname(fileURLToPath(import.meta.url))
  const modelsDir = resolve(opts.models ?? process.env.MODELS_DIR ?? resolve(scriptDir, '../public/models'))
  const knownPath = resolve(opts.known ?? process.env.KNOWN_CAMIDS ?? resolve(scriptDir, '../public/db/camids.json'))
  const shardSpec = opts.shard ?? process.env.SHARD ?? '0/1'
  const [shardIndex, shardTotal] = shardSpec.split('/').map(Number)
  if (!Number.isInteger(shardIndex) || !Number.isInteger(shardTotal) || shardTotal < 1 || shardIndex < 0 || shardIndex >= shardTotal) {
    console.error(`Invalid --shard value "${shardSpec}" (expected i/n with 0 <= i < n)`)
    process.exit(2)
  }

  const threads = Number(opts.threads ?? process.env.THREADS ?? 4)
  const resolvedImages = resolve(imagesDir)
  const resolvedOut = resolve(outDir)
  mkdirSync(resolvedOut, { recursive: true })
  const outFile = join(resolvedOut, `readings-${shardIndex}.jsonl`)

  const sessionOpts = { intraOpNumThreads: threads }
  const sessions: Record<ModelName, ort.InferenceSession> = {
    envelope: await ort.InferenceSession.create(join(modelsDir, 'envelope_det.onnx'), sessionOpts),
    line: await ort.InferenceSession.create(join(modelsDir, 'line_det.onnx'), sessionOpts),
    rec: await ort.InferenceSession.create(join(modelsDir, 'envelope_reader_rec.onnx'), sessionOpts),
  }

  const backend: Backend = {
    async run(model, data, dims) {
      const session = sessions[model]
      const output = await session.run({ [session.inputNames[0]]: new ort.Tensor('float32', data, dims) })
      const tensor = output[session.outputNames[0]]
      return { data: tensor.data as Float32Array, dims: tensor.dims as number[] }
    },
  }

  const chars: string[] = JSON.parse(readFileSync(join(modelsDir, 'envelope_reader_rec_chars.json'), 'utf8'))
  const known = new Set<string>(JSON.parse(readFileSync(knownPath, 'utf8')))

  const done = new Set<string>(
    readdirSync(resolvedOut)
      .filter((f) => /^readings.*\.jsonl$/.test(f))
      .flatMap((f) =>
        readFileSync(join(resolvedOut, f), 'utf8')
          .split('\n')
          .filter(Boolean)
          .flatMap((line) => {
            try {
              return [JSON.parse(line).file as string]
            } catch {
              return []
            }
          })
      )
  )

  const files = readdirSync(resolvedImages, { withFileTypes: true })
    .filter((d) => d.isDirectory())
    .flatMap((d) =>
      readdirSync(join(resolvedImages, d.name))
        .filter((f) => f.endsWith('.jpg'))
        .map((f) => `${d.name}/${f}`)
    )
    .sort()
    .filter((_, i) => i % shardTotal === shardIndex)

  for (const file of files) {
    if (done.has(file)) continue
    try {
      const raw = jpeg.decode(readFileSync(join(resolvedImages, file)), {
        useTArray: true,
        maxMemoryUsageInMB: 1024,
      })
      const r = await readPhoto(
        backend,
        { width: raw.width, height: raw.height, data: new Uint8ClampedArray(raw.data.buffer) },
        chars
      )
      appendFileSync(
        outFile,
        JSON.stringify({
          file,
          folder: file.split('/')[0],
          name: file.split('/')[1].split('__')[0],
          camid: chooseCamid(r, known)?.id ?? null,
          conf: chooseCamid(r, known)?.conf ?? 0,
          candidates: r.candidates,
          source: r.source,
          envelope: r.envelope,
          turned: r.turned,
          size: r.size,
          lines: r.lines.map((l) => ({
            t: l.text,
            c: Math.round(l.conf * 1000) / 1000,
            b: l.box.map(([x, y]) => [Math.round(x), Math.round(y)]),
            ...(l.turn ? { turn: l.turn } : {}),
            ...(l.joined ? { joined: true } : {}),
          })),
        }) + '\n'
      )
    } catch (e) {
      appendFileSync(outFile, JSON.stringify({ file, error: String(e) }) + '\n')
    }
  }
}

void main()
