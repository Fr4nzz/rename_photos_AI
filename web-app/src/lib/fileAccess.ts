import type { FileEntry, PhotoRow } from '@/types'
import { ALL_SUPPORTED_EXTENSIONS, SUPPORTED_COMPRESSED_EXTENSIONS, SUPPORTED_RAW_EXTENSIONS } from './constants'

export const ROTATION_BACKUP_DIR = 'rotation_backups'

export function supportsDirectoryPicker(): boolean {
  return typeof window !== 'undefined' && 'showDirectoryPicker' in window
}

/** How to get a writable folder in this browser (Brave hides the folder API behind a flag). */
export function folderAccessHelp(): string {
  const brave = typeof navigator !== 'undefined' && 'brave' in navigator
  return brave
    ? 'Brave keeps folders read-only by default. To rotate and rename files in place, open brave://flags/#file-system-access-api, enable it and restart Brave (or use Chrome or Edge).'
    : 'This browser can only read folders. To rotate and rename files in place, use Chrome or Edge.'
}

export function supportsSaveFilePicker(): boolean {
  return typeof window !== 'undefined' && 'showSaveFilePicker' in window
}

const extensionSets = {
  all: ALL_SUPPORTED_EXTENSIONS,
  compressed: SUPPORTED_COMPRESSED_EXTENSIONS,
  raw: SUPPORTED_RAW_EXTENSIONS,
} as const

function getExtension(name: string): string {
  const dot = name.lastIndexOf('.')
  return dot >= 0 ? name.slice(dot).toLowerCase() : ''
}

export async function openDirectoryPicker(): Promise<FileSystemDirectoryHandle> {
  if (!window.showDirectoryPicker) {
    throw new Error('Directory picker is not supported in this browser.')
  }
  return await window.showDirectoryPicker({ mode: 'readwrite' })
}

/**
 * Get a readwrite directory handle, reusing `stored` when permission is granted or can be requested.
 * Falls back to showing a directory picker when no writable stored handle is available.
 */
export async function getReadWriteDirHandle(
  stored?: FileSystemDirectoryHandle | null
): Promise<FileSystemDirectoryHandle> {
  if (stored) {
    const perm = await stored.queryPermission?.({ mode: 'readwrite' })
    if (perm === 'granted') return stored
    const req = await stored.requestPermission?.({ mode: 'readwrite' })
    if (req === 'granted') return stored
  }
  if (!window.showDirectoryPicker) {
    throw new Error(folderAccessHelp())
  }
  return await window.showDirectoryPicker({
    id: 'photo-rename',
    mode: 'readwrite',
  })
}

export async function listFileNamesInDir(dirHandle: FileSystemDirectoryHandle): Promise<string[]> {
  const names: string[] = []
  for await (const [name, entry] of dirHandle.entries()) {
    if (entry.kind === 'file') names.push(name)
  }
  return names
}

export async function getBackupDir(
  dirHandle: FileSystemDirectoryHandle
): Promise<FileSystemDirectoryHandle> {
  return await dirHandle.getDirectoryHandle(ROTATION_BACKUP_DIR, { create: true })
}

export async function copyFileIntoDir(
  dirHandle: FileSystemDirectoryHandle,
  fileName: string,
  file: File | Blob
): Promise<void> {
  const handle = await dirHandle.getFileHandle(fileName, { create: true })
  const writable = await handle.createWritable()
  await writable.write(file)
  await writable.close()
}

/**
 * Rename a file in-place within a directory.
 * Tries native move() first (O(1) rename), then falls back to copy-and-delete.
 */
export async function renameFileInDir(
  dirHandle: FileSystemDirectoryHandle,
  oldName: string,
  newName: string
): Promise<void> {
  if (oldName === newName) return

  const sourceHandle = await dirHandle.getFileHandle(oldName)

  if (sourceHandle.move) {
    try {
      await sourceHandle.move(newName)
      return
    } catch {
      // move() not supported for local files — fall through to copy-and-delete
    }
  }

  const file = await sourceHandle.getFile()
  await copyFileIntoDir(dirHandle, newName, file)
  await dirHandle.removeEntry(oldName)
}

export async function getImageFilesFromHandle(
  handle: FileSystemDirectoryHandle,
  type: 'all' | 'compressed' | 'raw' = 'all'
): Promise<FileEntry[]> {
  const allowed = extensionSets[type]
  const entries: FileEntry[] = []

  for await (const [name, entryHandle] of handle.entries()) {
    if (entryHandle.kind !== 'file') continue
    const fileHandle = entryHandle as FileSystemFileHandle
    const ext = getExtension(name)
    if (!allowed.has(ext)) continue
    const file = await fileHandle.getFile()
    entries.push({ name, path: name, file, extension: ext })
  }

  return entries.sort((a, b) => a.name.localeCompare(b.name))
}

/**
 * Re-read a directory and build a fresh row.from -> File lookup map keyed by each row's currentPath.
 */
export async function buildFileMapFromDir(
  dirHandle: FileSystemDirectoryHandle,
  rows: Pick<PhotoRow, 'from' | 'currentPath'>[]
): Promise<Map<string, File>> {
  const entries = await getImageFilesFromHandle(dirHandle, 'all')
  const filesByName = new Map<string, File>()
  for (const e of entries) filesByName.set(e.name, e.file)
  const newFileMap = new Map<string, File>()
  for (const row of rows) {
    const file = filesByName.get(row.currentPath)
    if (file) newFileMap.set(row.from, file)
  }
  return newFileMap
}

export function getImageFilesFromInput(
  fileList: FileList,
  type: 'all' | 'compressed' | 'raw' = 'all'
): FileEntry[] {
  const allowed = extensionSets[type]
  const entries: FileEntry[] = []

  for (let i = 0; i < fileList.length; i++) {
    const file = fileList[i]
    const ext = getExtension(file.name)
    if (!allowed.has(ext)) continue
    entries.push({
      name: file.name,
      path: (file as FileWithRelativePath).webkitRelativePath || file.name,
      file,
      extension: ext,
    })
  }

  return entries.sort((a, b) => a.name.localeCompare(b.name))
}
