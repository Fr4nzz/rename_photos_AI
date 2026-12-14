import { afterEach, describe, expect, it, vi } from 'vitest'
import {
  ROTATION_BACKUP_DIR,
  buildFileMapFromDir,
  copyFileIntoDir,
  getBackupDir,
  getReadWriteDirHandle,
  listFileNamesInDir,
  renameFileInDir,
} from '../fileAccess'
import {
  applyRenamedRows,
  applyRestoredRows,
  buildRenameOps,
  executeRenamePlan,
  restoreRenamedFiles,
  rotateFilesInDir,
  undoRotationLogEntries,
} from '../fileOperations'
import { readOrientation } from '../orientation'
import { indexByStem, planRenames } from '../renamePlan'
import type { PhotoRow, RotationLogEntry } from '@/types'

/** Build a minimal valid JPEG containing an EXIF APP1 block with the given Orientation value (1-8). */
function makeExifJpeg(orientation: number, markerByte = 0x42): Uint8Array {
  // TIFF block (26 bytes): II (2) + 42 (2) + IFD0 offset=8 (4) + count=1 (2) + entry (12) + next=0 (4)
  const tiff = new Uint8Array(26)
  const tv = new DataView(tiff.buffer)
  tv.setUint16(0, 0x4949, false) // 'II' little-endian
  tv.setUint16(2, 42, true)
  tv.setUint32(4, 8, true)
  tv.setUint16(8, 1, true)
  tv.setUint16(10, 0x0112, true) // Orientation tag
  tv.setUint16(12, 3, true) // SHORT
  tv.setUint32(14, 1, true) // count
  tv.setUint16(18, orientation, true)
  tv.setUint32(22, 0, true)

  // JPEG: SOI (2) + APP1 marker (2) + APP1 len (2) + 'Exif\0\0' (6) + TIFF (26) + markerByte (1) + EOI (2)
  const out = new Uint8Array(2 + 2 + 2 + 6 + tiff.length + 1 + 2)
  const dv = new DataView(out.buffer)
  dv.setUint16(0, 0xffd8, false)
  dv.setUint16(2, 0xffe1, false)
  dv.setUint16(4, 2 + 6 + tiff.length, false)
  dv.setUint32(6, 0x45786966, false) // 'Exif'
  dv.setUint16(10, 0x0000, false)
  out.set(tiff, 12)
  out[12 + tiff.length] = markerByte
  dv.setUint16(out.length - 2, 0xffd9, false)
  return out
}

/** Build a minimal TIFF-based RAW file (e.g. CR2) with an IFD0 Orientation tag. */
function makeExifTiff(orientation: number): Uint8Array {
  const tiff = new Uint8Array(26)
  const tv = new DataView(tiff.buffer)
  tv.setUint16(0, 0x4949, false)
  tv.setUint16(2, 42, true)
  tv.setUint32(4, 8, true)
  tv.setUint16(8, 1, true)
  tv.setUint16(10, 0x0112, true)
  tv.setUint16(12, 3, true)
  tv.setUint32(14, 1, true)
  tv.setUint16(18, orientation, true)
  return tiff
}

interface MockDirOptions {
  moveMode?: 'native' | 'throw' | 'absent'
  failRemoveFor?: Set<string>
  failGetFor?: Set<string>
  failRenameTo?: Set<string>
}

class MockFileHandle {
  readonly kind = 'file' as const
  name: string
  private readonly dir: MockDirectoryHandle
  private readonly opts: MockDirOptions

  constructor(dir: MockDirectoryHandle, name: string, opts: MockDirOptions) {
    this.dir = dir
    this.name = name
    this.opts = opts
    if (opts.moveMode === 'absent') {
      this.move = undefined
    }
  }

  move?: (newName: string) => Promise<void> = async (newName: string) => {
    if (this.opts.moveMode === 'throw') {
      throw new Error('move() unsupported on local filesystem')
    }
    if (this.opts.failRenameTo?.has(newName)) {
      throw new Error(`Simulated rename failure to ${newName}`)
    }
    const bytes = this.dir.files.get(this.name)
    if (!bytes) throw new Error(`Missing file ${this.name}`)
    this.dir.files.delete(this.name)
    this.dir.files.set(newName, bytes)
    this.name = newName
  }

  async getFile(): Promise<File> {
    const bytes = this.dir.files.get(this.name)
    if (!bytes) throw new Error(`File not found: ${this.name}`)
    return new File([new Uint8Array(bytes)], this.name)
  }

  async createWritable(options?: { keepExistingData?: boolean }) {
    const existing = options?.keepExistingData ? this.dir.files.get(this.name) : undefined
    let buffer = existing ? new Uint8Array(existing) : new Uint8Array(0)
    let cursor = 0
    const dir = this.dir
    const fileName = this.name

    return {
      async seek(position: number) {
        cursor = position
      },
      async write(data: Blob | Uint8Array | ArrayBuffer | string) {
        let chunk: Uint8Array
        if (data instanceof Uint8Array) {
          chunk = data
        } else if (data instanceof ArrayBuffer) {
          chunk = new Uint8Array(data)
        } else if (typeof data === 'string') {
          chunk = new TextEncoder().encode(data)
        } else {
          chunk = new Uint8Array(await data.arrayBuffer())
        }
        const end = cursor + chunk.length
        if (end > buffer.length) {
          const grown = new Uint8Array(end)
          grown.set(buffer)
          buffer = grown
        }
        buffer.set(chunk, cursor)
        cursor = end
      },
      async close() {
        dir.files.set(fileName, buffer)
      },
    }
  }
}

class MockDirectoryHandle {
  readonly kind = 'directory' as const
  readonly name: string
  readonly files = new Map<string, Uint8Array>()
  readonly dirs = new Map<string, MockDirectoryHandle>()
  private readonly opts: MockDirOptions
  queryPermission?: (d?: { mode?: 'read' | 'readwrite' }) => Promise<PermissionState>
  requestPermission?: (d?: { mode?: 'read' | 'readwrite' }) => Promise<PermissionState>

  constructor(name: string, initialFiles: Record<string, Uint8Array | string> = {}, opts: MockDirOptions = {}) {
    this.name = name
    this.opts = opts
    for (const [fileName, content] of Object.entries(initialFiles)) {
      this.files.set(
        fileName,
        typeof content === 'string' ? new TextEncoder().encode(content) : new Uint8Array(content)
      )
    }
  }

  async *entries(): AsyncIterableIterator<[string, FileSystemHandle]> {
    for (const name of this.files.keys()) {
      yield [name, new MockFileHandle(this, name, this.opts) as unknown as FileSystemHandle]
    }
    for (const [name, sub] of this.dirs.entries()) {
      yield [name, sub as unknown as FileSystemHandle]
    }
  }

  async getFileHandle(name: string, options?: { create?: boolean }): Promise<FileSystemFileHandle> {
    if (this.opts.failGetFor?.has(name)) {
      throw new Error(`Simulated read error for ${name}`)
    }
    if (options?.create && this.opts.failRenameTo?.has(name)) {
      throw new Error(`Simulated write error for ${name}`)
    }
    if (!this.files.has(name)) {
      if (options?.create) {
        this.files.set(name, new Uint8Array(0))
      } else {
        throw new Error(`NotFoundError: ${name}`)
      }
    }
    return new MockFileHandle(this, name, this.opts) as unknown as FileSystemFileHandle
  }

  async getDirectoryHandle(name: string, options?: { create?: boolean }): Promise<FileSystemDirectoryHandle> {
    let sub = this.dirs.get(name)
    if (!sub) {
      if (options?.create) {
        sub = new MockDirectoryHandle(name, {}, this.opts)
        this.dirs.set(name, sub)
      } else {
        throw new Error(`NotFoundError: directory ${name}`)
      }
    }
    return sub as unknown as FileSystemDirectoryHandle
  }

  async removeEntry(name: string): Promise<void> {
    if (this.opts.failRemoveFor?.has(name)) {
      throw new Error(`Simulated remove failure for ${name}`)
    }
    if (!this.files.delete(name) && !this.dirs.delete(name)) {
      throw new Error(`NotFoundError: ${name}`)
    }
  }

  asHandle(): FileSystemDirectoryHandle {
    return this as unknown as FileSystemDirectoryHandle
  }

  readText(name: string): string {
    const bytes = this.files.get(name)
    if (!bytes) throw new Error(`Missing ${name}`)
    return new TextDecoder().decode(bytes)
  }
}

function makeRow(overrides: Partial<PhotoRow>): PhotoRow {
  return {
    from: 'IMG_0001.jpg',
    currentPath: 'IMG_0001.jpg',
    photoId: 1,
    mainValue: 'CAM000001',
    co: '',
    n: '1',
    skip: '',
    to: 'CAM000001_d.jpg',
    suffix: 'd',
    batchNumber: 1,
    captureDate: null,
    status: 'Original',
    review: '',
    suggest: '',
    rotSuggested: '',
    rotChosen: '',
    rotSource: '',
    rotApplied: '',
    ...overrides,
  }
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('fileAccess directory handle primitives', () => {
  it('reuses a stored directory handle when readwrite permission is already granted', async () => {
    const dir = new MockDirectoryHandle('photos')
    const query = vi.fn(async () => 'granted' as PermissionState)
    const request = vi.fn(async () => 'granted' as PermissionState)
    dir.queryPermission = query
    dir.requestPermission = request

    const picked = await getReadWriteDirHandle(dir.asHandle())
    expect(picked).toBe(dir.asHandle())
    expect(query).toHaveBeenCalledWith({ mode: 'readwrite' })
    expect(request).not.toHaveBeenCalled()
  })

  it('requests readwrite permission when stored handle only has prompt state', async () => {
    const dir = new MockDirectoryHandle('photos')
    dir.queryPermission = vi.fn(async () => 'prompt' as PermissionState)
    dir.requestPermission = vi.fn(async () => 'granted' as PermissionState)

    const picked = await getReadWriteDirHandle(dir.asHandle())
    expect(picked).toBe(dir.asHandle())
    expect(dir.requestPermission).toHaveBeenCalledWith({ mode: 'readwrite' })
  })

  it('falls back to showDirectoryPicker when stored permission is denied, and throws help text if unsupported', async () => {
    const denied = new MockDirectoryHandle('old')
    denied.queryPermission = vi.fn(async () => 'denied' as PermissionState)
    denied.requestPermission = vi.fn(async () => 'denied' as PermissionState)
    const fresh = new MockDirectoryHandle('fresh')
    const showDirectoryPicker = vi.fn(async () => fresh.asHandle())

    vi.stubGlobal('window', { showDirectoryPicker })
    const picked = await getReadWriteDirHandle(denied.asHandle())
    expect(picked).toBe(fresh.asHandle())
    expect(showDirectoryPicker).toHaveBeenCalledWith({ id: 'photo-rename', mode: 'readwrite' })

    vi.stubGlobal('window', {})
    vi.stubGlobal('navigator', {})
    await expect(getReadWriteDirHandle(null)).rejects.toThrow(/Chrome or Edge/)
  })

  it('renames files via native move() and falls back to copy-and-delete when move() throws or is absent', async () => {
    const nativeDir = new MockDirectoryHandle('native', { 'a.jpg': 'alpha' }, { moveMode: 'native' })
    await renameFileInDir(nativeDir.asHandle(), 'a.jpg', 'b.jpg')
    expect(nativeDir.files.has('a.jpg')).toBe(false)
    expect(nativeDir.readText('b.jpg')).toBe('alpha')

    const throwMoveDir = new MockDirectoryHandle('throw', { 'a.jpg': 'beta' }, { moveMode: 'throw' })
    await renameFileInDir(throwMoveDir.asHandle(), 'a.jpg', 'b.jpg')
    expect(throwMoveDir.files.has('a.jpg')).toBe(false)
    expect(throwMoveDir.readText('b.jpg')).toBe('beta')

    const noMoveDir = new MockDirectoryHandle('nomove', { 'a.jpg': 'gamma' }, { moveMode: 'absent' })
    await renameFileInDir(noMoveDir.asHandle(), 'a.jpg', 'a.jpg')
    expect(noMoveDir.readText('a.jpg')).toBe('gamma')
    await renameFileInDir(noMoveDir.asHandle(), 'a.jpg', 'b.jpg')
    expect(noMoveDir.files.has('a.jpg')).toBe(false)
    expect(noMoveDir.readText('b.jpg')).toBe('gamma')
  })

  it('rejects renaming a missing source file', async () => {
    const dir = new MockDirectoryHandle('empty')
    await expect(renameFileInDir(dir.asHandle(), 'missing.jpg', 'dst.jpg')).rejects.toThrow(/NotFoundError/)
  })

  it('creates rotation_backups directory, copies bytes cleanly, and rebuilds fileMap by currentPath', async () => {
    const dir = new MockDirectoryHandle('photos', { 'CAM000001_d.jpg': 'img-bytes', 'notes.txt': 'ignore' })
    const backup = await getBackupDir(dir.asHandle())
    await copyFileIntoDir(backup, 'backup.jpg', new Blob(['original-bytes']))

    expect(dir.dirs.has(ROTATION_BACKUP_DIR)).toBe(true)
    expect(dir.dirs.get(ROTATION_BACKUP_DIR)!.readText('backup.jpg')).toBe('original-bytes')

    const names = await listFileNamesInDir(dir.asHandle())
    expect(names.sort()).toEqual(['CAM000001_d.jpg', 'notes.txt'])

    const fileMap = await buildFileMapFromDir(dir.asHandle(), [
      makeRow({ from: 'IMG_0001.jpg', currentPath: 'CAM000001_d.jpg' }),
      makeRow({ from: 'IMG_0002.jpg', currentPath: 'missing.jpg' }),
    ])
    expect(fileMap.size).toBe(1)
    expect(await fileMap.get('IMG_0001.jpg')!.text()).toBe('img-bytes')
  })
})

describe('fileOperations rename, collision/error handling, and restore', () => {
  it('executes a swap rename plan cleanly and restores both files without data loss', async () => {
    const dir = new MockDirectoryHandle('swap', {
      'A.jpg': 'contents-of-A',
      'B.jpg': 'contents-of-B',
    })
    const plan = planRenames(
      [
        { src: 'A.jpg', dst: 'B.jpg' },
        { src: 'B.jpg', dst: 'A.jpg' },
      ],
      await listFileNamesInDir(dir.asHandle())
    )

    const progress: [number, number][] = []
    const { log, failedError } = await executeRenamePlan(dir.asHandle(), plan.steps, {
      onProgress: (done, total) => progress.push([done, total]),
      now: () => '2026-12-13T00:00:00.000Z',
    })

    expect(failedError).toBeUndefined()
    expect(log).toHaveLength(2)
    expect(progress[progress.length - 1]).toEqual([plan.steps.length, plan.steps.length])
    expect(dir.readText('B.jpg')).toBe('contents-of-A')
    expect(dir.readText('A.jpg')).toBe('contents-of-B')

    const restored = await restoreRenamedFiles(dir.asHandle(), log)
    expect(restored).toEqual({ restored: 2, refusedCount: 0 })
    expect(dir.readText('A.jpg')).toBe('contents-of-A')
    expect(dir.readText('B.jpg')).toBe('contents-of-B')
  })

  it('preserves partial rename log when a step fails midway and refuses colliding restores', async () => {
    const dir = new MockDirectoryHandle(
      'partial',
      { 'IMG_1.jpg': 'one', 'IMG_2.jpg': 'two' },
      { moveMode: 'native', failRenameTo: new Set(['CAM000002_d.jpg']) }
    )
    const plan = planRenames(
      [
        { src: 'IMG_1.jpg', dst: 'CAM000001_d.jpg' },
        { src: 'IMG_2.jpg', dst: 'CAM000002_d.jpg' },
      ],
      await listFileNamesInDir(dir.asHandle())
    )

    const result = await executeRenamePlan(dir.asHandle(), plan.steps, {
      now: () => '2026-12-13T00:00:00.000Z',
    })
    expect(result.failedError).toBeInstanceOf(Error)
    expect(result.log).toEqual([
      { original: 'IMG_1.jpg', renamed: 'CAM000001_d.jpg', timestamp: '2026-12-13T00:00:00.000Z' },
    ])
    expect(dir.readText('CAM000001_d.jpg')).toBe('one')
    expect(dir.readText('IMG_2.jpg')).toBe('two')

    // Put an unrelated file at IMG_1.jpg so restore must refuse rather than overwrite it
    dir.files.set('IMG_1.jpg', new TextEncoder().encode('unrelated-new-file'))
    const restoreResult = await restoreRenamedFiles(dir.asHandle(), result.log)
    expect(restoreResult).toEqual({ restored: 0, refusedCount: 1 })
    expect(dir.readText('IMG_1.jpg')).toBe('unrelated-new-file')
    expect(dir.readText('CAM000001_d.jpg')).toBe('one')
  })

  it('builds companion RAW ops and updates row statuses on rename and restore', () => {
    const stems = indexByStem(['IMG_0001.jpg', 'IMG_0001.CR2', 'IMG_0002.jpg'])
    const rows = [
      makeRow({ from: 'IMG_0001.jpg', currentPath: 'IMG_0001.jpg', to: 'CAM000001_d.jpg' }),
      makeRow({ from: 'IMG_0002.jpg', currentPath: 'IMG_0002.jpg', to: 'CAM000002_v.jpg', photoId: 2 }),
    ]

    expect(buildRenameOps(rows, stems, true)).toEqual([
      { src: 'IMG_0001.jpg', dst: 'CAM000001_d.jpg' },
      { src: 'IMG_0001.CR2', dst: 'CAM000001_d.CR2' },
      { src: 'IMG_0002.jpg', dst: 'CAM000002_v.jpg' },
    ])
    expect(buildRenameOps(rows, stems, false)).toHaveLength(2)

    const log = [{ original: 'IMG_0001.jpg', renamed: 'CAM000001_d.jpg', timestamp: 't' }]
    const renamed = applyRenamedRows(rows, log)
    expect(renamed[0].status).toBe('Renamed')
    expect(renamed[0].currentPath).toBe('CAM000001_d.jpg')
    expect(renamed[1].status).toBe('Original')

    const restored = applyRestoredRows(
      renamed.map((r) => ({ ...r, rotApplied: '90' })),
      log
    )
    expect(restored[0].status).toBe('Original')
    expect(restored[0].currentPath).toBe('IMG_0001.jpg')
    expect(restored[0].rotApplied).toBe('')
    expect(restored[1].rotApplied).toBe('')
  })
})

describe('fileOperations rotation write, backup copy, and undo', () => {
  it('rotates EXIF JPEGs losslessly, syncs companion RAWs, and undoes both back to original tags', async () => {
    const dir = new MockDirectoryHandle('rot', {
      'IMG_0001.jpg': makeExifJpeg(1, 0x77),
      'IMG_0001.CR2': makeExifTiff(1),
    })

    const res = await rotateFilesInDir(
      dir.asHandle(),
      [{ name: 'IMG_0001.jpg', extension: '.jpg' }],
      {
        rotationAngle: 90,
        selectedNames: new Set(['IMG_0001.jpg']),
        useExif: true,
        now: () => '2026-12-13T12:00:00.000Z',
      }
    )

    expect(res.lossless).toBe(1)
    expect(res.reencoded).toBe(0)
    expect(res.failed).toEqual([])
    expect(res.entries).toHaveLength(2)
    expect(res.entries[0]).toMatchObject({ original: 'IMG_0001.jpg', method: 'tag', before: 1, after: 6, angle: 90 })
    expect(res.entries[1]).toMatchObject({ original: 'IMG_0001.CR2', method: 'tag', before: 1, after: 6, angle: 90 })

    // Verify actual bytes in the mock files were updated in place without corrupting payload bytes
    const jpgSlot = await readOrientation(await (await dir.getFileHandle('IMG_0001.jpg')).getFile())
    const cr2Slot = await readOrientation(await (await dir.getFileHandle('IMG_0001.CR2')).getFile())
    expect(jpgSlot?.value).toBe(6)
    expect(cr2Slot?.value).toBe(6)
    expect(dir.files.get('IMG_0001.jpg')![dir.files.get('IMG_0001.jpg')!.length - 3]).toBe(0x77)

    // Undo restores both orientation tags back to 1
    const undone = await undoRotationLogEntries(dir.asHandle(), res.entries, { includeBackups: true })
    expect(undone).toBe(2)
    expect((await readOrientation(await (await dir.getFileHandle('IMG_0001.jpg')).getFile()))?.value).toBe(1)
    expect((await readOrientation(await (await dir.getFileHandle('IMG_0001.CR2')).getFile()))?.value).toBe(1)
  })

  it('backs up and re-encodes files without an EXIF orientation tag, skips non-rotatable formats, and restores from backup', async () => {
    const pngBytes = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 1, 2, 3, 4, 5, 6, 7, 8])
    const heicBytes = new Uint8Array([0, 0, 0, 12, 0x66, 0x74, 0x79, 0x70, 0x68, 0x65, 0x69, 0x63])
    const dir = new MockDirectoryHandle('reencode', {
      'flat.png': pngBytes,
      'phone.heic': heicBytes,
    })

    const rotatedPayload = new Uint8Array([9, 9, 9, 9])
    const rotateFallback = vi.fn(async () => new Blob([rotatedPayload], { type: 'image/png' }))

    const res = await rotateFilesInDir(
      dir.asHandle(),
      [
        { name: 'flat.png', extension: '.png' },
        { name: 'phone.heic', extension: '.heic' },
      ],
      {
        rotationAngle: 180,
        selectedNames: new Set(['flat.png', 'phone.heic']),
        useExif: false,
        rotateFallback,
        now: () => '2026-12-13T12:00:00.000Z',
      }
    )

    expect(res.lossless).toBe(0)
    expect(res.reencoded).toBe(1)
    expect(res.failed).toEqual(['phone.heic'])
    expect(rotateFallback).toHaveBeenCalledTimes(1)
    expect(Array.from(dir.files.get('flat.png')!)).toEqual([9, 9, 9, 9])

    const backupEntry = res.entries[0]
    expect(backupEntry.method).toBe('re-encode')
    expect(backupEntry.backup).toBe('2026-12-13T12-00-00-000Z__flat.png')
    const backupDir = dir.dirs.get(ROTATION_BACKUP_DIR)!
    expect(Array.from(backupDir.files.get(backupEntry.backup!)!)).toEqual(Array.from(pngBytes))

    // Restore from backup puts exact original PNG bytes back
    const undone = await undoRotationLogEntries(dir.asHandle(), res.entries, { includeBackups: true })
    expect(undone).toBe(1)
    expect(Array.from(dir.files.get('flat.png')!)).toEqual(Array.from(pngBytes))
  })

  it('undoes tag rotations using fallback original names after files have been restored', async () => {
    const dir = new MockDirectoryHandle('fallback', {
      'IMG_0001.jpg': makeExifJpeg(6),
    })
    const log: RotationLogEntry[] = [
      { original: 'CAM000001_d.jpg', method: 'tag', before: 1, after: 6, angle: 90, timestamp: 't' },
      { original: 'flat.png', method: 're-encode', backup: 'b__flat.png', angle: 90, timestamp: 't' },
    ]
    const fallbackNames = new Map([['CAM000001_d.jpg', 'IMG_0001.jpg']])

    // includeBackups: false mirrors ReviewActionBar's Restore (tag rotations only)
    const undone = await undoRotationLogEntries(dir.asHandle(), log, {
      includeBackups: false,
      fallbackNames,
    })
    expect(undone).toBe(1)
    expect((await readOrientation(await (await dir.getFileHandle('IMG_0001.jpg')).getFile()))?.value).toBe(1)
  })
})
