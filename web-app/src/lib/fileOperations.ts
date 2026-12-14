/**
 * Higher-level folder file operations (rename, restore, rotation, and undo transactions)
 * built on top of File System Access API primitives in ./fileAccess.
 */
import { BROWSER_ROTATABLE_EXTENSIONS, SUPPORTED_RAW_EXTENSIONS } from './constants'
import type { RenameLogEntry } from './csvHandler'
import { getErrorMessage } from './errors'
import {
  buildFileMapFromDir,
  copyFileIntoDir,
  getBackupDir,
  listFileNamesInDir,
  renameFileInDir,
} from './fileAccess'
import { rotateBrowserImageFile } from './imageProcessing'
import { logger } from './logger'
import { rotateLossless, writeOrientation } from './orientation'
import { companionsOf, indexByStem, planRenames, type PlannedStep, type RenameOp } from './renamePlan'
import { syncCompanions } from './rotationWrite'
import { useProcessingStore } from '@/stores/processingStore'
import type { FileEntry, PhotoRow, RotationLogEntry } from '@/types'

/**
 * Re-read directory and rebuild store fileMap so Review tab thumbnails
 * use fresh File objects after rename/restore.
 */
export async function refreshFileMapFromDir(
  dirHandle: FileSystemDirectoryHandle,
  rows: PhotoRow[]
): Promise<Map<string, File>> {
  const newFileMap = await buildFileMapFromDir(dirHandle, rows)
  useProcessingStore.getState().setFileMap(newFileMap)
  logger.info(`Refreshed fileMap: ${newFileMap.size} entries`)
  return newFileMap
}

/**
 * Expand selected rows into concrete file rename operations, optionally including RAW companions.
 */
export function buildRenameOps(
  rowsToRename: Pick<PhotoRow, 'currentPath' | 'to'>[],
  stems: Map<string, string[]>,
  renameCompanions: boolean
): RenameOp[] {
  const ops: RenameOp[] = []
  for (const row of rowsToRename) {
    ops.push({ src: row.currentPath, dst: row.to })
    if (renameCompanions) {
      const newStem = row.to.replace(/\.[^.]+$/, '')
      for (const rawName of companionsOf(row.currentPath, stems, SUPPORTED_RAW_EXTENSIONS)) {
        ops.push({ src: rawName, dst: newStem + rawName.slice(rawName.lastIndexOf('.')) })
      }
    }
  }
  return ops
}

export interface ExecuteRenameOptions {
  onProgress?: (completedSteps: number, totalSteps: number) => void
  now?: () => string
}

export interface ExecuteRenameResult {
  log: RenameLogEntry[]
  failedError?: unknown
}

/**
 * Execute planned rename steps in order. Every completed non-temporary step is recorded in `log`,
 * even if a later step throws so callers can persist a partial undo log.
 */
export async function executeRenamePlan(
  dirHandle: FileSystemDirectoryHandle,
  steps: PlannedStep[],
  options: ExecuteRenameOptions = {}
): Promise<ExecuteRenameResult> {
  const { onProgress, now = () => new Date().toISOString() } = options
  const log: RenameLogEntry[] = []
  let done = 0
  try {
    for (const step of steps) {
      await renameFileInDir(dirHandle, step.from, step.to)
      if (!step.temp) {
        log.push({ original: step.original, renamed: step.to, timestamp: now() })
      }
      done++
      onProgress?.(done, steps.length)
    }
    return { log }
  } catch (err: unknown) {
    return { log, failedError: err }
  }
}

export function applyRenamedRows(rows: PhotoRow[], renameLog: RenameLogEntry[]): PhotoRow[] {
  const renamedSet = new Set(renameLog.map((e) => e.original))
  return rows.map((r) => {
    if (renamedSet.has(r.currentPath)) {
      const entry = renameLog.find((e) => e.original === r.currentPath)
      return { ...r, status: 'Renamed' as const, currentPath: entry?.renamed ?? r.currentPath }
    }
    return r
  })
}

export interface RestoreNamesResult {
  restored: number
  refusedCount: number
}

/**
 * Restore renamed files back to their original names through the safe rename planner.
 */
export async function restoreRenamedFiles(
  dirHandle: FileSystemDirectoryHandle,
  renameLog: RenameLogEntry[],
  onProgress?: (restored: number, total: number) => void
): Promise<RestoreNamesResult> {
  const folderNames = await listFileNamesInDir(dirHandle)
  const current = new Map<string, string>() // original -> latest name
  for (const e of renameLog) current.set(e.original, e.renamed)

  const plan = planRenames(
    [...current].map(([original, renamed]) => ({ src: renamed, dst: original })),
    folderNames
  )
  let restored = 0
  for (const step of plan.steps) {
    try {
      await renameFileInDir(dirHandle, step.from, step.to)
      if (!step.temp) restored++
    } catch (err: unknown) {
      logger.warn(`Could not restore ${step.from}: ${getErrorMessage(err)}`)
    }
    onProgress?.(restored, Math.max(1, current.size))
  }
  return { restored, refusedCount: plan.refused.length }
}

export function applyRestoredRows(rows: PhotoRow[], renameLog: RenameLogEntry[]): PhotoRow[] {
  const restoredNames = new Set(renameLog.map((e) => e.renamed))
  return rows
    .map((r) => {
      if (restoredNames.has(r.currentPath)) {
        const entry = renameLog.find((e) => e.renamed === r.currentPath)
        return { ...r, status: 'Original' as const, currentPath: entry?.original ?? r.currentPath }
      }
      return r
    })
    .map((r) => ({ ...r, rotApplied: '' }))
}

export interface RotateFilesOptions {
  rotationAngle: number
  selectedNames: ReadonlySet<string>
  useExif: boolean
  rotateFallback?: (file: File, angle: number, applyExif: boolean) => Promise<Blob | null>
  now?: () => string
  onWarning?: (fileName: string, error: unknown) => void
}

export interface RotateFilesResult {
  entries: RotationLogEntry[]
  lossless: number
  reencoded: number
  failed: string[]
}

/**
 * Rotate selected files in a folder: lossless EXIF orientation tag first (syncing companion RAWs),
 * falling back to pixel re-encoding with an untouched backup copy in `rotation_backups/`.
 */
export async function rotateFilesInDir(
  dirHandle: FileSystemDirectoryHandle,
  selected: Pick<FileEntry, 'name' | 'extension'>[],
  options: RotateFilesOptions
): Promise<RotateFilesResult> {
  const {
    rotationAngle,
    selectedNames,
    useExif,
    rotateFallback = rotateBrowserImageFile,
    now = () => new Date().toISOString(),
    onWarning,
  } = options

  const stems = indexByStem(await listFileNamesInDir(dirHandle))
  const entries: RotationLogEntry[] = []
  let lossless = 0
  let reencoded = 0
  const failed: string[] = []
  let backupDir: FileSystemDirectoryHandle | null = null

  for (const entry of selected) {
    try {
      const fileHandle = await dirHandle.getFileHandle(entry.name)
      // Lossless first: change only the EXIF Orientation tag (JPEG and camera RAW files).
      // The UI angle is clockwise; orientation angles are counter-clockwise.
      const tag = await rotateLossless(fileHandle, -rotationAngle)
      if (tag) {
        entries.push({
          original: entry.name,
          method: 'tag',
          before: tag.before,
          after: tag.after,
          angle: rotationAngle,
          timestamp: now(),
        })
        lossless++
        // Its RAW files (hidden unless RAW is shown) take the same orientation.
        if (!SUPPORTED_RAW_EXTENSIONS.has(entry.extension)) {
          const others = companionsOf(entry.name, stems, SUPPORTED_RAW_EXTENSIONS).filter(
            (n) => !selectedNames.has(n)
          )
          const synced = await syncCompanions(dirHandle, entry.name, others, rotationAngle)
          entries.push(...synced.entries)
        }
        continue
      }

      // Files without an Orientation tag (PNG, some JPEGs): rewrite pixels, keep a backup.
      if (!BROWSER_ROTATABLE_EXTENSIONS.has(entry.extension)) {
        failed.push(entry.name)
        continue
      }
      const file = await fileHandle.getFile()
      backupDir ??= await getBackupDir(dirHandle)
      const backupName = `${now().replace(/[:.]/g, '-')}__${entry.name}`
      await copyFileIntoDir(backupDir, backupName, file)
      const rotatedBlob = await rotateFallback(file, rotationAngle, useExif)
      if (!rotatedBlob) continue
      const writable = await fileHandle.createWritable()
      await writable.write(rotatedBlob)
      await writable.close()
      entries.push({
        original: entry.name,
        method: 're-encode',
        backup: backupName,
        angle: rotationAngle,
        timestamp: now(),
      })
      reencoded++
    } catch (error: unknown) {
      failed.push(entry.name)
      onWarning?.(entry.name, error)
    }
  }

  return { entries, lossless, reencoded, failed }
}

export interface UndoRotationOptions {
  includeBackups?: boolean
  fallbackNames?: ReadonlyMap<string, string>
  onWarning?: (fileName: string, error: unknown) => void
}

/**
 * Undo rotation log entries in reverse order (latest first).
 * - Tag rotations write `entry.before` back in place (optionally trying fallback names after restore).
 * - When `includeBackups` is true, re-encoded files are restored from `rotation_backups/`.
 */
export async function undoRotationLogEntries(
  dirHandle: FileSystemDirectoryHandle,
  entries: RotationLogEntry[],
  options: UndoRotationOptions = {}
): Promise<number> {
  const { includeBackups = true, fallbackNames, onWarning } = options
  let restored = 0
  let backupDir: FileSystemDirectoryHandle | null = null

  for (const entry of [...entries].reverse()) {
    if (entry.method === 'tag' && entry.before !== undefined) {
      const fallback = fallbackNames?.get(entry.original)
      const candidates = fallback && fallback !== entry.original
        ? [entry.original, fallback]
        : [entry.original]
      let lastErr: unknown = null
      let undone = false
      for (const name of candidates) {
        try {
          await writeOrientation(await dirHandle.getFileHandle(name), entry.before)
          restored++
          undone = true
          break
        } catch (err: unknown) {
          lastErr = err
        }
      }
      if (!undone && lastErr !== null) {
        onWarning?.(entry.original, lastErr)
      }
    } else if (includeBackups && entry.backup) {
      try {
        backupDir ??= await getBackupDir(dirHandle)
        const backupFile = await (await backupDir.getFileHandle(entry.backup)).getFile()
        await copyFileIntoDir(dirHandle, entry.original, backupFile)
        restored++
      } catch (err: unknown) {
        onWarning?.(entry.original, err)
      }
    }
  }

  return restored
}
