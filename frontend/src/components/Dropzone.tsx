import { useCallback, useRef, useState, type DragEvent } from 'react'

const ACCEPT = 'image/jpeg,image/png,image/webp,image/bmp,image/tiff,image/gif'

export function Dropzone({ onFiles, disabled, multiple = true }: { onFiles: (files: File[]) => void; disabled?: boolean; multiple?: boolean }) {
  const [drag, setDrag] = useState(false)
  const input = useRef<HTMLInputElement>(null)

  const handle = useCallback((list: FileList | null) => {
    if (!list) return
    const files = Array.from(list)
    if (files.length) onFiles(multiple ? files : files.slice(0, 1))
  }, [onFiles, multiple])

  const onDrop = (e: DragEvent) => {
    e.preventDefault()
    setDrag(false)
    if (disabled) return
    handle(e.dataTransfer.files)
  }

  return (
    <div
      className={`dropzone${drag ? ' active' : ''}${disabled ? ' disabled' : ''}`}
      role="button"
      tabIndex={disabled ? -1 : 0}
      aria-disabled={disabled}
      onClick={() => !disabled && input.current?.click()}
      onKeyDown={(e) => { if (!disabled && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); input.current?.click() } }}
      onDragOver={(e) => { e.preventDefault(); if (!disabled) setDrag(true) }}
      onDragLeave={() => setDrag(false)}
      onDrop={onDrop}
      data-testid="dropzone"
    >
      <strong>Drop {multiple ? 'images' : 'an image'} here or click to select</strong>
      <span>JPEG, PNG, WebP, BMP, TIFF, GIF · max 20 MB per file{multiple ? ' · up to 12 files per batch' : ''}</span>
      <input ref={input} type="file" accept={ACCEPT} multiple={multiple} hidden onChange={(e) => { handle(e.target.files); e.target.value = '' }} />
    </div>
  )
}
